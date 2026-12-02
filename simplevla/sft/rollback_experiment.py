"""Gate the minimal-cleaning experiment on full token and six-GPU backward checks."""

import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from simplevla.eval.contract import ROOT, read_result, write_json
from simplevla.sft.clean_teacher import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / 'qwen35-4b-10ep'
    out.mkdir(exist_ok=True)
    status = {'pid': os.getpid(), 'dataset': str(root), 'output': str(out)}

    def update(stage, **extra):
        status.update(stage=stage, time_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **extra)
        write_json(root / 'pipeline_status.json', status)
        print(status, flush=True)

    with (root / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            summary = read_result(root / 'dataset_summary.json')
            if summary.get('policy') != 'minimal_217_original_sources':
                raise ValueError('this runner requires the minimally filtered original dataset')
            if file_hash(root / 'train.jsonl') != summary['train_sha256']:
                raise ValueError('dataset changed after export')
            preflight = [sys.executable, '-u', '-m', 'simplevla.sft.clean_preflight', '--root', str(root)]
            train = [sys.executable, '-u', '-m', 'simplevla.sft.run',
                     '--data', str(root / 'train.jsonl'), '--out', str(out),
                     '--validation', str(root / 'libero160.tsv'), '--train-python', sys.executable,
                     '--epochs', '10', '--harness-version', '3', '--eval-parallel', '16',
                     '--eval-max-turns', '20', '--eval-max-steps', '400',
                     '--eval-long-max-steps', '600', '--eval-episode-seconds', '600',
                     '--eval-external-limits', '--optimizer-state-retention', 'latest']
            write_json(root / 'experiment_commands.json', {'preflight': preflight, 'sft_eval': train})
            update('preflight')
            with (root / 'preflight.log').open('a') as log:
                subprocess.run(preflight, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            report = read_result(root / 'preflight.json')
            if (report.get('status') != 'passed' or report['train_sha256'] != summary['train_sha256']
                    or report.get('distributed_backward', {}).get('world_size') != 6):
                raise ValueError('full six-GPU training preflight did not pass')
            update('sft_eval_running')
            with (out / 'runner.log').open('a') as log:
                subprocess.run(train, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            update('completed')
        except Exception as exc:
            update('failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
