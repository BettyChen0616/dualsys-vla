"""Resume a fixed Target50 evaluation; retry infrastructure failures only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from ..configuration import ROOT, environment, load
from ..collect import stamp, write
from ..services import stop_owned


def result_for(folder):
    p = folder / 'result.json'
    if not p.exists():
        return None
    try:
        return load(p)
    except (ValueError, OSError):
        return None


def attempt_folders(folder):
    # Sibling .log and .process.json files are not episode attempts.
    return sorted(p for p in folder.glob('attempt-*') if p.is_dir())


def summarize(cells, results, active=0, stage='evaluating'):
    groups = defaultdict(list)
    for cell in cells:
        groups[cell['split']].append(cell)
    details = {}
    for name, group in groups.items():
        valid = [results[c['key']] for c in group if c['key'] in results]
        strict = sum(bool(r.get('success_at_stop')) and r.get('reason') == 'stop' for r in valid)
        details[name] = dict(planned=len(group), completed=len(valid), successes=strict,
                             success_rate=strict/len(group),
                             ever_success=sum(bool(r.get('ever_success')) for r in valid))
    return dict(time_beijing=stamp(), pid=os.getpid(), stage=stage, planned=len(cells),
                valid=len(results), active=active, successes=sum(d['successes'] for d in details.values()),
                success_rate=sum(d['successes'] for d in details.values())/len(cells),
                ever_success=sum(bool(r.get('ever_success')) for r in results.values()),
                reasons=dict(Counter(r.get('reason') for r in results.values())), datasets=details)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--settings', type=Path, required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--label', required=True)
    args = p.parse_args()
    run = load(args.settings)
    ev = dict(run['evaluation'])
    baseline_label = ev.get('baseline_label', 'base')
    if args.label == baseline_label:
        ev['parallel'] = ev.get('baseline_parallel', ev['parallel'])
    out = Path(run['out']) / 'evaluations' / args.label
    out.mkdir(parents=True, exist_ok=True)
    cells = load(run['validation'])
    assert len(cells) == len({c['key'] for c in cells}) == 340
    assert hashlib.sha256(Path(run['validation']).read_bytes()).hexdigest() == ev['manifest_sha256']
    host = dict(ev['host'], planner_model=str(Path(args.checkpoint).resolve()), report=str(out))
    write(out/'host.json', host)
    env = environment(host)
    results, stopped = {}, False

    def stop(*_):
        nonlocal stopped
        stopped = True

    def is_stopped():
        return stopped or any(Path(f).exists() for f in run['stop_files'])

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    baseline = {}
    baseline_file = Path(run['out'])/'evaluations'/baseline_label/'cells.jsonl'
    if args.label != baseline_label:
        baseline = {d['cell']['key']: d['result']['initial_state_sha256']
                    for d in map(json.loads, baseline_file.read_text().splitlines())}
        assert len(baseline) == 340
    frozen = {}
    if ev.get('reset_manifest'):
        reset_path = Path(ev['reset_manifest'])
        if hashlib.sha256(reset_path.read_bytes()).hexdigest() != ev['reset_manifest_sha256']:
            raise ValueError('Frozen reset manifest changed')
        reset = load(reset_path)
        source = ROOT/'third_party/robocasa/robocasa/models/fixtures/counter.py'
        if hashlib.sha256(source.read_bytes()).hexdigest() != reset['counter_sha256']:
            raise ValueError('Counter reset implementation changed after audit')
        frozen = {r['cell']['key']: r['new_hash'] for r in reset['records']}
        if len(frozen) != 340 or set(frozen) != {c['key'] for c in cells}:
            raise ValueError('Reset manifest does not cover the evaluation')
        if baseline and baseline != frozen:
            raise ValueError('Baseline initial states differ from frozen reset manifest')

    def validate(cell, result):
        if (result.get('task_name'), result.get('split'), result.get('seed')) != (
                cell['task_name'], cell['split'], cell['seed']):
            raise ValueError(f'Evaluation identity mismatch: {cell}')
        if not result.get('initial_state_sha256'):
            raise ValueError(f'Missing reset state hash: {cell}')
        expected = frozen or baseline
        if expected and result['initial_state_sha256'] != expected[cell['key']]:
            raise ValueError(f'Reset state differs from base evaluation: {cell}')

    def completed(cell):
        folder = out/'episodes'/cell['key']
        for attempt in attempt_folders(folder):
            result = result_for(attempt)
            if result and result.get('valid'):
                validate(cell, result)
                return dict(result, episode_dir=result.get('episode_dir', str(attempt)))
        return None

    def publish(stage, active=0):
        state = summarize(cells, results, active, stage)
        state.update(label=args.label, checkpoint=host['planner_model'], parallel=ev['parallel'], gpus=ev['render_gpus'],
                     baseline_label=baseline_label, reset_manifest=ev.get('reset_manifest'),
                     reset_manifest_sha256=ev.get('reset_manifest_sha256'))
        write(out/'status.json', state)
        return state

    def execute(cell, slot):
        root = out/'episodes'/cell['key']
        root.mkdir(parents=True, exist_ok=True)
        seconds = ev['episode_seconds_atomic' if cell['split'] == 'atomic' else 'episode_seconds_composite']
        existing = attempt_folders(root)
        # A failed policy outcome is final. Only invalid/incomplete worker attempts retry.
        for attempt in range(len(existing)+1, ev['max_infra_attempts']+1):
            if is_stopped():
                return None
            folder = root/f'attempt-{attempt:02d}'
            command = [host['python'], '-m', 'simplevla.robocasa.episode',
                       '--task-name', cell['task_name'], '--split', cell['split'], '--seed', str(cell['seed']),
                       '--render-gpu', str(ev['render_gpus'][slot % len(ev['render_gpus'])]),
                       '--out', str(folder), '--max-turns', str(ev['max_turns']),
                       '--max-steps', str(ev['max_steps']), '--episode-seconds', str(seconds),
                       '--planner-timeout', str(ev['planner_timeout']), '--model', host['served_model_name'],
                       '--planner-url', f"http://127.0.0.1:{host['planner_port']}/v1",
                       '--sam-url', f"http://127.0.0.1:{host['sam_port']}",
                       '--vla-url', f"http://127.0.0.1:{host['vla_port']}"]
            expected = frozen or baseline
            if expected:
                command += ['--expected-initial-state-sha256', expected[cell['key']]]
            with folder.with_suffix('.log').open('a') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                write(folder.with_suffix('.process.json'), dict(pid=child.pid, command=command))
                deadline = time.monotonic()+seconds+240
                while child.poll() is None:
                    if is_stopped() or time.monotonic() > deadline:
                        stop_owned(child)
                        break
                    time.sleep(1)
            if is_stopped():
                return None
            result = result_for(folder)
            if result and result.get('valid'):
                validate(cell, result)
                return dict(result, episode_dir=str(folder))
        raise RuntimeError(f'Infrastructure retries exhausted for {cell["key"]}: {root}')

    with ExitStack() as resources:
        lock = resources.enter_context((out/'.evaluation.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cell in cells:
            value = completed(cell)
            if value is not None:
                results[cell['key']] = value
        if len(results) != len(cells):
            publish('starting_services')
            stream = resources.enter_context((out/'services.log').open('a'))
            service = subprocess.Popen([host['python'], '-m', 'simplevla.robocasa.services',
                                        '--host', str(out/'host.json')], cwd=ROOT, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            resources.callback(stop_owned, service)
            write(out/'service-process.json', dict(pid=service.pid))
            deadline = time.monotonic()+1250
            while True:
                if is_stopped():
                    publish('paused')
                    return
                if service.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(f'Evaluation services failed: {out}')
                path = out/'services-status.json'
                state = load(path) if path.exists() else {}
                if state.get('pid') == service.pid and state.get('stage') == 'ready':
                    break
                time.sleep(2)
            pending = iter(c for c in cells if c['key'] not in results)
            active = {}
            with ThreadPoolExecutor(max_workers=ev['parallel']) as pool:
                for slot in range(ev['parallel']):
                    cell = next(pending, None)
                    if cell is not None:
                        active[pool.submit(execute, cell, slot)] = (cell, slot)
                last_report = 0.
                try:
                    while active:
                        if service.poll() is not None:
                            raise RuntimeError('Evaluation model service exited')
                        ready, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                        for future in ready:
                            cell, slot = active.pop(future)
                            result = future.result()
                            if result is not None:
                                results[cell['key']] = result
                            cell = next(pending, None) if not is_stopped() else None
                            if cell is not None:
                                active[pool.submit(execute, cell, slot)] = (cell, slot)
                        if time.monotonic()-last_report > 10:
                            publish('evaluating', len(active))
                            last_report = time.monotonic()
                except BaseException:
                    stopped = True
                    publish('failed', len(active))
                    raise
        if is_stopped():
            publish('paused')
            return
        assert len(results) == 340
        temporary = out/'cells.jsonl.tmp'
        temporary.write_text(''.join(json.dumps(dict(cell=c, result=results[c['key']]), ensure_ascii=False)+'\n' for c in cells))
        temporary.replace(out/'cells.jsonl')
        publish('completed')


if __name__ == '__main__':
    main()
