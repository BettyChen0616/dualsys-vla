"""Resume-safe pass@k collection, with a hard four-suite -> LIBERO-90 boundary."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

from simplevla.eval.contract import ROOT, Cell, read_cells, read_result, write_json
from simplevla.eval.prepare_eval_data import manifest_bytes
from simplevla.rl.reward import group_statistics
from simplevla.rl.services import serving


def make_jobs(cells, config):
    jobs = []
    # Sorting by init then task covers all tasks early, while keeping suite priority.
    suites = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10', 'libero_90')
    def suite_order(name):
        if name in suites:
            return suites.index(name), 0
        for index, base in enumerate(suites[:4]):
            for variant_index, variant in enumerate(('swap', 'object', 'lan', 'task'), 1):
                if name == f'{base}_{variant}':
                    return index, variant_index
        raise ValueError(f'unsupported screening suite: {name}')
    cells = sorted(cells, key=lambda c: (c.suite == 'libero_90', c.init_id,
                                       suite_order(c.suite), c.task_id))
    for group, cell in enumerate(cells):
        for sample in range(config['samples_per_group']):
            jobs.append(dict(group_id=cell.key, cell=asdict(cell), sample_index=sample,
                             sample_seed=config['sampling_seed'] + group * config['samples_per_group'] + sample,
                             phase='libero90' if cell.suite == 'libero_90' else 'four_suites'))
    return jobs


def sample_root(out, job):
    return out / 'rollouts' / job['group_id'] / f"sample-{job['sample_index']:02d}"


def completed_sample(out, job, config):
    for path in reversed(sorted(sample_root(out, job).glob('attempt-*'))):
        result = read_result(path / 'result.json')
        if result.get('valid') is True:
            expected = dict(group_id=job['group_id'], sample_index=job['sample_index'],
                            sample_seed=job['sample_seed'], environment_seed=job['cell']['seed'],
                            policy_version=config['policy_version'], init_state_sha256=job['cell']['init_sha256'])
            if any(result.get(k) != v for k, v in expected.items()):
                raise ValueError(f"resume identity mismatch: {path}")
            return dict(result=result, path=str(path.resolve()))
    return None


def summarize(out, jobs, records, config, state):
    grouped = {}
    for job in jobs:
        grouped.setdefault(job['group_id'], []).append(job)
    validation_hashes = set(config.get('validation_hashes', []))
    rows, selected, train = [], [], []
    categories = dict(mixed=0, all_success=0, all_failure=0, incomplete=0)
    phases = {p: dict(valid_episodes=0, successes=0, complete_groups=0, mixed=0) for p in ('four_suites', 'libero90')}
    successes = total = passed = 0
    for group_id, group in grouped.items():
        episodes = [records[(group_id, j['sample_index'])] for j in group if (group_id, j['sample_index']) in records]
        results = [e['result'] for e in episodes]
        stats = group_statistics(results, config['samples_per_group'])
        cell = group[0]['cell']
        eligible = (cell['benchmark'] != 'libero' or cell['init_id'] not in (40, 41, 42, 43)) and cell['init_sha256'] not in validation_hashes
        row = dict(group_id=group_id, cell=cell, phase=group[0]['phase'], rl_eligible=eligible,
                   **stats, episodes=[dict(path=e['path'], sample_index=e['result']['sample_index'],
                                          sample_seed=e['result']['sample_seed'],
                                          reward=int(e['result']['success_at_stop'])) for e in episodes])
        rows.append(row)
        categories[stats['category']] += 1
        success = sum(r['success_at_stop'] is True for r in results)
        successes += success
        total += len(results)
        phase = phases[group[0]['phase']]
        phase['valid_episodes'] += len(results)
        phase['successes'] += success
        if stats['category'] != 'incomplete':
            phase['complete_groups'] += 1
            passed += stats['pass_at_k']
        if stats['category'] == 'mixed':
            phase['mixed'] += 1
            selected.append(Cell(**cell))
            if eligible:
                train.append(Cell(**cell))
    temporary = out / '.groups.jsonl.tmp'
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    temporary.replace(out / 'groups.jsonl')
    for name, cells in [('selected_mixed.tsv', selected), ('rl_train.tsv', train)]:
        temp = out / ('.' + name + '.tmp')
        temp.write_bytes(manifest_bytes(cells))
        temp.replace(out / name)
    completed = len(grouped) - categories['incomplete']
    status = dict(state=state, updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  expected_episodes=len(jobs), expected_groups=len(grouped), valid_episodes=total,
                  successes=successes, episode_success_rate=successes / total if total else None,
                  complete_groups=completed, pass_at_k=passed / completed if completed else None,
                  categories=categories, rl_train_groups=len(train), phases=phases)
    write_json(out / 'status.json', status)
    return status


def queued_results(jobs, worker, parallel, cancelled):
    """Free workers take queued episodes immediately, independent of reporting."""
    if parallel < 1:
        raise ValueError('parallel must be positive')
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = {}
        try:
            for job in jobs:
                futures[pool.submit(worker, job)] = job
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            if any(not future.done() for future in futures):
                cancelled.set()
                for future in futures:
                    future.cancel()


def collect(config, cells, out, *, manage_services=True, phase_barrier=True):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'config.json'
    if config['parallel'] < 1 or config['samples_per_group'] < 2:
        raise ValueError('positive parallelism and samples_per_group >= 2 required')
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('resume requires identical configuration')
    write_json(config_path, config)
    jobs = make_jobs(cells, config)
    manifest = manifest_bytes([Cell(**j['cell']) for j in jobs if j['sample_index'] == 0])
    if (out / 'cells.tsv').exists() and (out / 'cells.tsv').read_bytes() != manifest:
        raise ValueError('resume requires identical manifest')
    (out / 'cells.tsv').write_bytes(manifest)
    records = {}
    for job in jobs:
        if record := completed_sample(out, job, config):
            records[(job['group_id'], job['sample_index'])] = record
    slots = queue.Queue()
    for i in range(config['parallel']):
        slots.put(config['render_gpus'].split(',')[i % len(config['render_gpus'].split(','))])
    cancelled = threading.Event()

    def run_one(job):
        gpu = slots.get()
        try:
            for _ in range(config.get('infra_attempts', 3)):
                if cancelled.is_set():
                    raise RuntimeError('collection cancelled')
                if shutil.disk_usage(out).free < config.get('min_free_gib', 20) * 2**30:
                    raise RuntimeError('free disk space below configured guard')
                root = sample_root(out, job)
                root.mkdir(parents=True, exist_ok=True)
                previous = sorted(root.glob('attempt-*'))
                number = int(previous[-1].name.split('-')[-1]) + 1 if previous else 1
                path = root / f'attempt-{number:06d}'
                job_path = root / f'job-{number:06d}.json'
                write_json(job_path, job)
                env = {**os.environ, 'MUJOCO_EGL_DEVICE_ID': gpu, 'OMP_NUM_THREADS': '1',
                       'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                       'PYTHONPATH': os.pathsep.join((str(ROOT), str(ROOT / 'rpent'), os.environ.get('PYTHONPATH', '')))}
                with (root / f'worker-{number:06d}.log').open('x') as log:
                    process = subprocess.Popen([sys.executable, '-u', '-m', 'simplevla.rl.rollout',
                        '--job', str(job_path), '--config', str(config_path), '--out', str(path)],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    deadline = time.monotonic() + config['episode_seconds'] + 240
                    while process.poll() is None:
                        if cancelled.is_set() or time.monotonic() > deadline:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                            break
                        time.sleep(.5)
                if record := completed_sample(out, job, config):
                    return record
            raise RuntimeError(f"infrastructure retries exhausted: {root}")
        finally:
            slots.put(gpu)

    def execute():
        summarize(out, jobs, records, config, 'collecting')
        last_report = time.monotonic()
        phases = ('four_suites', 'libero90') if phase_barrier else ('training_batch',)
        for phase in phases:
            pending = (j for j in jobs if (not phase_barrier or j['phase'] == phase)
                       and (j['group_id'], j['sample_index']) not in records)
            results = queued_results(pending, run_one, config['parallel'], cancelled)
            try:
                for job, record in results:
                    records[(job['group_id'], job['sample_index'])] = record
                    if time.monotonic() - last_report >= 15:
                        status = summarize(out, jobs, records, config, phase)
                        print(json.dumps(status, ensure_ascii=False), flush=True)
                        last_report = time.monotonic()
            finally:
                results.close()
            summarize(out, jobs, records, config, phase)
        return summarize(out, jobs, records, config, 'complete')

    with (out / '.collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if manage_services:
                path = out / f'serving-{time.time_ns()}'
                with serving(config, path):
                    return execute()
            return execute()
        except BaseException as exc:
            summarize(out, jobs, records, config, f'interrupted: {type(exc).__name__}: {exc}')
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--existing-services', action='store_true')
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    collect(json.loads(a.config.read_text()), read_cells(a.manifest), a.out,
            manage_services=not a.existing_services)


if __name__ == '__main__':
    main()
