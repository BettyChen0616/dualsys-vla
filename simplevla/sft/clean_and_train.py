"""Run the approved visual cleaning, freeze, then ten alternating SFT/eval epochs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from simplevla.eval.contract import ROOT, read_result, write_json
from simplevla.eval.serve import stop_owned
from simplevla.storage import checkpoint_root
from simplevla.sft.clean_teacher import DATA_ROOT, file_hash, start_teacher
from simplevla.sft.clean_v4 import (export_dataset, freeze_candidates, now, pilot_candidates,
                                  pipeline_hash, run_batch, STOP_REQUESTED)


TRAIN_PYTHON = Path('/mnt/disk1/cs25-chenjy/.cache/simplevla-sft-qwen35/bin/python')


def state(root, phase, **extra):
    write_json(root / 'status.json', {'phase': phase, 'pid': os.getpid(),
                                    'updated_beijing': now(), **extra})
    print(f'{now()} phase={phase} {extra}', flush=True)


def run_logged(command, path, *, env=None):
    with path.open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait()
        if code:
            raise RuntimeError(f'command exited {code}; see {path}')
    finally:
        if process.poll() is None:
            stop_owned(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATA_ROOT / '004_sft_v4_clean_staging')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    weights_root = checkpoint_root()
    weights_root.mkdir(parents=True, exist_ok=True)
    def interrupted(signum, frame):
        STOP_REQUESTED.set()
        raise KeyboardInterrupt(f'received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    with (root / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            config = {'pipeline_hash': pipeline_hash(), 'workers': args.workers,
                      'teacher_thinking': False, 'teacher_tensor_parallel': 4,
                      'validation': 'original501_init40_43', 'epochs': 10,
                      'base_model': 'Qwen3.5-4B', 'harness_version': 3,
                      'eval_parallel': 16, 'eval_max_turns': 20, 'eval_short_steps': 400,
                      'eval_long_steps': 600, 'eval_seconds': 600, 'external_limits': True}
            previous = read_result(root / 'pipeline_config.json')
            if previous and previous != config:
                raise ValueError('pipeline configuration changed: create a new run or explicitly invalidate prior outputs')
            write_json(root / 'pipeline_config.json', config)
            snapshot = root / 'source_snapshot'
            snapshot.mkdir(exist_ok=True)
            for name in ('clean_v4.py', 'clean_teacher.py', 'clean_preflight.py', 'clean_backward.py',
                         'clean_and_train.py', 'run.py', 'train_epoch.py', 'data.py'):
                source = Path(__file__).with_name(name)
                destination = snapshot / name
                if not destination.exists():
                    shutil.copy2(source, destination)
            previous_launch = read_result(root / 'training_launch.json')
            if previous_launch:
                frozen = Path(previous_launch['dataset'])
                freeze = read_result(frozen / 'freeze.json')
                if not freeze or any(file_hash(frozen / name) != sha for name, sha in freeze['files'].items()):
                    raise ValueError('frozen training dataset changed; refusing resume')
                checkpoint_markers = list((frozen / 'qwen35-4b-10ep').glob('epoch-???.json'))
                needed_gib = 60 * (10 - len(checkpoint_markers)) + 50
                if shutil.disk_usage(weights_root).free < needed_gib * 1024**3:
                    raise RuntimeError(f'insufficient space for remaining epochs: need {needed_gib} GiB')
                state(root, 'sft_eval', dataset=str(frozen), resumed=True, epochs=10)
                run_logged(previous_launch['command'], root / 'sft-eval.log',
                           env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
                state(root, 'completed', dataset=str(frozen))
                return
            if shutil.disk_usage(weights_root).free < 650 * 1024**3:
                raise RuntimeError('less than 650 GiB available for ten full resumable checkpoints and evaluation')
            state(root, 'freezing_candidates')
            candidates = freeze_candidates(root)
            (root / 'derived_trajectories').mkdir(exist_ok=True)
            state(root, 'loading_teacher', candidates=len(candidates))
            teacher_process = start_teacher(root)
            try:
                pilot = pilot_candidates(candidates)
                write_json(root / 'pilot_manifest.json', pilot)
                state(root, 'pilot_cleaning', planned=40, workers=4)
                summaries = run_batch(pilot, root, 4, 'pilot')
                errors = [s for s in summaries if 'error' in s]
                if errors:
                    raise RuntimeError(f'pilot has {len(errors)} technical/schema failures; no training allowed')
                if not any(s['accepted'] for s in summaries):
                    raise RuntimeError('pilot accepted no verified stop; inspect teacher before continuing')
                # This gate checks process integrity, not a desired success rate or quota.
                write_json(root / 'pilot_gate.json', {'status': 'passed', 'time_beijing': now(),
                    'episodes': len(summaries), 'technical_errors': 0,
                    'accepted': sum(s['accepted'] for s in summaries), 'pipeline_hash': pipeline_hash()})
                if args.pilot_only:
                    state(root, 'pilot_complete')
                    return
                state(root, 'full_cleaning', planned=len(candidates), workers=args.workers)
                summaries = run_batch(candidates, root, args.workers, 'full')
                errors = [s for s in summaries if 'error' in s]
                if errors:
                    # Retry only failed episodes; requests already completed remain cached.
                    ids = {s['id'] for s in errors}
                    retry = run_batch([c for c in candidates if c['id'] in ids], root, 4, 'retry')
                    if any('error' in s for s in retry):
                        raise RuntimeError('unresolved technical review errors; training blocked')
            finally:
                stop_owned(teacher_process)
            state(root, 'exporting')
            summary = export_dataset(root, candidates)
            state(root, 'preflight', episodes=summary['accepted_episodes'], supervised_turns=summary['supervised_turns'])
            run_logged([str(TRAIN_PYTHON), '-m', 'simplevla.sft.clean_preflight', '--root', str(root), '--tokens-only'],
                       root / 'preflight.log', env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0',
                       'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
            run_logged([str(TRAIN_PYTHON), '-m', 'torch.distributed.run', '--standalone',
                        '--nproc-per-node', '6', '--module', 'simplevla.sft.clean_backward', '--root', str(root)],
                       root / 'preflight-backward.log', env={**os.environ,
                       'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5', 'PYTHONUNBUFFERED': '1',
                       'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
            if read_result(root / 'preflight.json').get('status') != 'passed':
                raise RuntimeError('preflight did not pass')
            final = root.parent / f'004_sft_v4_{summary["accepted_episodes"]}'
            final.mkdir(exist_ok=True)
            # Keep immutable derivatives/cache in staging, so stored absolute paths never break.
            names = ('train.jsonl', 'episodes.jsonl', 'manifest.tsv', 'libero160.tsv',
                     'candidate_manifest.jsonl', 'turn_review.jsonl', 'rewrite_audit.jsonl',
                     'dataset_summary.json', 'preflight.json', 'quarantine.jsonl', 'pipeline_config.json')
            for name in names:
                destination = final / name
                if destination.exists() and file_hash(destination) != file_hash(root / name):
                    raise ValueError(f'refusing to overwrite frozen dataset {destination}')
                if not destination.exists():
                    shutil.copy2(root / name, destination)
            if not (final / 'derived_trajectories').exists():
                (final / 'derived_trajectories').symlink_to(root / 'derived_trajectories', target_is_directory=True)
            write_json(final / 'freeze.json', {'time_beijing': now(), 'status': 'frozen',
                'source_run': str(root), 'files': {name: file_hash(final / name) for name in names}})
            out = final / 'qwen35-4b-10ep'
            command = [sys.executable, '-m', 'simplevla.sft.run', '--data', str(final / 'train.jsonl'),
                       '--out', str(out), '--train-python', str(TRAIN_PYTHON), '--epochs', '10',
                       '--validation', str(final / 'libero160.tsv'), '--harness-version', '3',
                       '--eval-parallel', '16', '--eval-max-turns', '20', '--eval-max-steps', '400',
                       '--eval-long-max-steps', '600', '--eval-episode-seconds', '600', '--eval-external-limits']
            write_json(root / 'training_launch.json', {'dataset': str(final), 'command': command,
                                                      'time_beijing': now()})
            state(root, 'sft_eval', dataset=str(final), experiment=str(out), epochs=10)
            run_logged(command, root / 'sft-eval.log', env={**os.environ, 'PYTHONUNBUFFERED': '1',
                                                         'PYTHONDONTWRITEBYTECODE': '1'})
            state(root, 'completed', dataset=str(final), experiment=str(out))
        except BaseException as exc:
            state(root, 'stopped_on_error', error=f'{type(exc).__name__}: {exc}',
                  auto_training_blocked=True)
            raise


if __name__ == '__main__':
    main()
