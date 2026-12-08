"""One SwanLab run and one scalar point per committed RL optimizer update.

Runs alongside training, including an already-running frozen experiment. Reads
only committed checkpoints; local micro-step logs remain the source of detail.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from zoneinfo import ZoneInfo

from simplevla.eval.contract import read_result, write_json


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def update_metrics(run_dir, index):
    """Aggregate final token-weighted statistics, never average running losses."""
    run_dir = Path(run_dir)
    config = read_result(run_dir / 'config.json')
    checkpoint = Path(config['checkpoint_dir']) / f'checkpoint-{index:06d}'
    summary = read_result(checkpoint / 'update.json')
    if (summary.get('update_index') != index or summary.get('next_update') != index + 1
            or summary.get('optimizer_steps') != 1):
        raise ValueError(f'update {index} has no successful optimizer update')
    folder = run_dir / f'update-{index:06d}'
    rollout = read_result(folder / 'rollout_summary.json')
    if (not rollout.get('episodes') or rollout.get('categories', {}).get('incomplete')
            or rollout['episodes'] != rollout['fixed_episode_budget']):
        raise ValueError(f'update {index} has an incomplete rollout batch')
    history = [json.loads(line) for line in (checkpoint / 'metrics.jsonl').read_text().splitlines()
               if line.strip()]
    row = {}
    for record in history:
        row.update({key: value for key, value in record.items()
                    if key.startswith(('train/', 'rollout/', 'system/'))
                    and isinstance(value, (int, float))})
    for field in ('loss', 'clip_fraction', 'mean_abs_log_ratio', 'gradient_norm',
                  'response_tokens', 'micro_batch_per_gpu', 'zero_stage', 'parameter_probe_max_delta'):
        if field in summary:
            row['train/' + field] = summary[field]
    row.update({
        'rl_step': index, 'train/update': index,
        'train/optimizer_steps': index,
        'train/optimizer_steps_this_update': summary['optimizer_steps'],
        'train/accumulation': summary['accumulation'],
        'reward/mean': rollout['successes'] / rollout['episodes'],
        'reward/filtered_mean': row['rollout/success_rate'],
        'rollout/collected_success_rate': rollout['successes'] / rollout['episodes'],
        'rollout/collected_episodes': rollout['episodes'],
        'rollout/collected_groups': rollout['groups'],
        'rollout/mixed_groups': rollout['kept_groups'],
        'rollout/kept_group_fraction': rollout['kept_groups'] / rollout['groups'],
        'system/update_elapsed_seconds': summary['elapsed_seconds'],
    })
    for field in ('training_seconds', 'decisions_per_second'):
        if field in summary:
            row['system/' + field] = summary[field]
    # The update marker is written after weights and optimizer state are saved.
    serving = sorted(folder.glob('serving-*'))
    logs = sorted(folder.glob('train-*.log'))
    cells = folder / 'collect-0000/cells.tsv'
    status = read_result(folder / 'collect-0000/status.json')
    saved = checkpoint.joinpath('update.json').stat().st_mtime
    if serving and cells.exists() and status.get('state') == 'complete':
        start = min(int(p.name.split('-')[1]) / 1e9 for p in serving)
        collected = datetime.fromisoformat(status['updated_at']).timestamp()
        row.update({'system/serving_seconds': cells.stat().st_mtime - start,
                    'system/rollout_seconds': collected - cells.stat().st_mtime,
                    'system/rl_step_seconds': saved - start})
    if logs:
        row['system/update_seconds'] = saved - min(int(p.stem.split('-')[1]) / 1e9 for p in logs)
    completed = [r for r in history if r.get('micro_step') == summary['accumulation']
                 and 'train/loss' in r]
    if completed:
        row['system/checkpoint_seconds'] = summary['elapsed_seconds'] - completed[-1]['system/elapsed_seconds']
    # A micro-step duration is not the duration of an RL step.
    row.pop('system/last_micro_step_seconds', None)
    row.pop('system/elapsed_seconds', None)
    if not all(math.isfinite(value) for value in row.values()):
        raise ValueError(f'nonfinite metrics in update {index}')
    return row


def emit_committed(run_dir, tracker, output, last_step):
    """Only state.json commits are eligible, even if a newer update.json exists."""
    completed = read_result(Path(run_dir) / 'state.json').get('completed_update', 0)
    for index in range(last_step + 1, completed + 1):
        row = update_metrics(run_dir, index)
        tracker.log(row, step=index)
        write_json(Path(output) / f'step-{index:06d}.json', row)
        print(json.dumps({'time_beijing': now(), 'rl_step': index, 'metrics': row}), flush=True)
        last_step = index
    return last_step


def follow(run_dir, *, poll_seconds=15, once=False):
    import swanlab
    from simplevla.rl.metrics import has_credentials

    run_dir = Path(run_dir).resolve()
    config = read_result(run_dir / 'config.json')
    tracking = config.get('swanlab', {})
    if not tracking.get('enabled', False):
        raise ValueError('SwanLab tracking is disabled in this experiment')
    output = run_dir / 'swanlab_curve'
    output.mkdir(exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mode = tracking.get('mode', 'auto')
        if mode == 'auto':
            mode = 'online' if has_credentials() else 'offline'
        run_id = hashlib.sha256(('rl-step-curve:' + str(run_dir)).encode()).hexdigest()[:20]
        tracker = swanlab.init(project=tracking.get('project', 'simplevla-rl'), public=False,
            workspace=tracking.get('workspace'), group=tracking.get('group', run_dir.name),
            name=f'{run_dir.name}-rl-steps', id=run_id,
            resume='allow' if mode == 'online' else None, mode=mode,
            log_dir=str(output / 'swanlog'),
            config={'training': config['training'], 'samples_per_group': config['samples_per_group'],
                    'parallel': config['parallel'], 'train_gpus': config['train_gpus'],
                    'manifest_sha256': config['manifest_sha256'],
                    'metric_granularity': 'one point per committed RL optimizer update',
                    'reward_mean': 'mean binary success_at_stop over the full rollout batch'},
            settings=swanlab.Settings(interactive=False,
                probe={'git': False, 'runtime': False, 'hardware': False, 'monitor': False}))
        metadata = dict(mode=tracker.mode, run_id=tracker.id,
            url=tracker.url if tracker.mode == 'online' else None,
            project=tracking.get('project', 'simplevla-rl'), workspace=tracking.get('workspace'),
            run_dir=str(run_dir), directory=str(tracker.dir), granularity='rl_update')
        write_json(output / 'swanlab_run.json', metadata)
        # New update workers keep local metrics but delegate cloud writes.
        if not once:
            write_json(Path(config['checkpoint_dir']) / 'swanlab_curve.json', metadata)
        (output / 'reporter.pid').write_text(str(os.getpid()) + '\n')
        last_step = 0
        finish_state = 'success'
        try:
            while True:
                # SwanLab resume skips previously recorded steps per metric.
                last_step = emit_committed(run_dir, tracker, output, last_step)
                launch = read_result(run_dir / 'launch_status.json')
                failed = launch.get('state') in ('failed', 'cancelled')
                done = last_step >= config['training']['updates']
                write_json(output / 'status.json', dict(updated_at_beijing=now(), pid=os.getpid(),
                    state='complete' if done else 'training_stopped' if failed else 'following',
                    last_logged_step=last_step, planned_steps=config['training']['updates'],
                    url=metadata['url']))
                if done or failed or once:
                    if failed:
                        finish_state = 'aborted'
                    break
                time.sleep(poll_seconds)
        except BaseException:
            finish_state = 'aborted'
            raise
        finally:
            tracker.finish(state=finish_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--once', action='store_true', help='backfill committed updates and exit')
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    follow(args.run_dir, poll_seconds=args.poll_seconds, once=args.once)


if __name__ == '__main__':
    main()
