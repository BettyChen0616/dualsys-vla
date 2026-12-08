"""Two-GPU staged GRPO: fresh rollouts -> release serving -> update -> reload.

Difficulty collection supplies cells, never reusable policy trajectories.
Run explicitly after reviewing the screening results; collection does not start training.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.rl.collect import collect
from simplevla.rl.data import flatten_groups
from simplevla.rl.services import serving
from simplevla.eval.serve import stop_owned
from simplevla.storage import checkpoint_directory


def rollout_config(base, override):
    """Overlay a rollout profile on host paths without changing a screening run."""
    config = {**base, **override}
    for key in ('training', 'swanlab'):
        config[key] = {**base.get(key, {}), **override.get(key, {})}
    if 'rollout_groups_per_batch' in config['training']:
        for key in ('mixed_groups_per_update', 'max_candidate_groups', 'train_batch_size',
                    'gen_batch_size', 'max_num_gen_batches'):
            config['training'].pop(key, None)
    return config


def collect_training_groups(config, cells, folder):
    """One fixed rollout batch; filter equal-reward groups without replacement."""
    settings = config['training']
    if settings.get('dynamic_sampling', False):
        raise ValueError('dynamic sampling is disabled for this training protocol')
    batch_groups = settings.get('rollout_groups_per_batch', settings.get('mixed_groups_per_update'))
    if not isinstance(batch_groups, int) or batch_groups < 1:
        raise ValueError('rollout_groups_per_batch must be positive')
    ordered = list(cells)
    if len({cell.key for cell in ordered}) != len(ordered):
        raise ValueError('training manifest contains duplicate task/initial-state cells')
    if len(ordered) < batch_groups:
        raise ValueError('not enough distinct cells for the fixed rollout batch')
    random.Random(settings['seed'] + config['update_index']).shuffle(ordered)
    candidates = ordered[:batch_groups]
    collection = folder / 'collect-0000'
    with serving(config, folder / f'serving-{time.time_ns()}'):
        report = collect(config, candidates, collection, manage_services=False, phase_barrier=False)
    groups = [json.loads(line) for line in (collection / 'groups.jsonl').read_text().splitlines()]
    selected = [g for g in groups if g['category'] == 'mixed' and g['rl_eligible']]
    expected = batch_groups * config['samples_per_group']
    summary = dict(groups=report['expected_groups'], episodes=report['valid_episodes'],
                   successes=report['successes'], samples_per_group=config['samples_per_group'],
                   parallel=config['parallel'], kept_groups=len(selected),
                   kept_episodes=len(selected) * config['samples_per_group'],
                   fixed_episode_budget=expected, dynamic_sampling=False,
                   categories=report['categories'])
    write_json(folder / 'rollout_summary.json', summary)
    if summary['groups'] != batch_groups or summary['episodes'] != expected or report['categories']['incomplete']:
        raise RuntimeError('fixed rollout batch is incomplete; no optimizer update performed')
    if not selected:
        raise RuntimeError('no mixed groups in the fixed batch; no optimizer update performed')
    return selected


def prune_previous_checkpoint(previous, exported, checkpoint_dir, settings):
    """Prune only this run's old weights, after the caller commits the new state."""
    if not previous or settings['optimizer_retention'] != 'latest':
        return
    old = Path(previous)
    if (old.resolve() != old or old.parent != checkpoint_dir.resolve()
            or not re.fullmatch(r'checkpoint-\d{6}', old.name) or old == exported.resolve()):
        return
    resume = old / 'resume'
    if resume.is_symlink():
        raise ValueError(f'cannot prune symlinked optimizer state: {resume}')
    if resume.exists():
        shutil.rmtree(resume)
    if settings['model_retention'] == 'latest':
        (old / 'pytorch_model.bin').unlink(missing_ok=True)


def train(config, manifest, out):
    config.pop('wandb', None)
    config.setdefault('swanlab', {'enabled': True, 'mode': 'auto', 'project': 'simplevla-rl'})
    cells = read_cells(manifest)
    if any(c.init_id in (40, 41, 42, 43) or c.init_sha256 in config['validation_hashes'] for c in cells):
        raise ValueError('RL manifest contains validation initial states')
    if not all(c.init_sha256 for c in cells):
        raise ValueError('RL manifest needs initial-state hashes')
    gpus = config['train_gpus'].split(',')
    if (len(gpus) != 2 or len(set(gpus)) != 2
            or (config['plan_gpu'], config['sam_gpu'], config['pi_gpu']) != (gpus[0], gpus[1], gpus[1])
            or not set(config['render_gpus'].split(',')).issubset(gpus)):
        raise ValueError('staged two-A800 services and rendering must stay on the two training GPUs')
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = checkpoint_directory(out, 'rl')
    config['checkpoint_dir'] = str(checkpoint_dir)
    frozen = {**config, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    previous_config = read_result(out / 'config.json')
    if previous_config and previous_config != frozen:
        raise ValueError('training configuration/manifest changed on resume')
    write_json(out / 'config.json', frozen)
    settings = config['training']
    with (out / '.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        state = read_result(out / 'state.json')
        start = state.get('next_update', 1)
        checkpoint = state.get('checkpoint', config['checkpoint'])
        version = state.get('policy_version', config['policy_version'])
        resume = state.get('checkpoint')
        for update in range(start, settings['updates'] + 1):
            folder = out / f'update-{update:06d}'
            folder.mkdir(exist_ok=True)
            current = {**config, 'checkpoint': checkpoint, 'policy_version': version,
                       'update_index': update, 'sampling_seed': config['sampling_seed'] + update * 100_000}
            current['swanlab'] = {**config['swanlab'], 'group': config['swanlab'].get('group', out.name),
                               'name': f'{out.name}-update-{update:06d}',
                               'id': f'{out.name}-u{update}'}
            profile = folder / 'settings.json'
            if profile.exists() and read_result(profile) != current:
                raise ValueError('in-flight update configuration changed')
            write_json(profile, current)
            exported = checkpoint_dir / f'checkpoint-{update:06d}'
            batch_path = folder / 'batch.jsonl'
            if not (exported / 'update.json').exists():
                # Measured Qwen3.5-4B Adam state plus standalone weights: 59.2 GiB.
                # Preserve the previous resume point until the replacement is durable.
                if shutil.disk_usage(checkpoint_dir).free < 85 * 2**30:
                    raise RuntimeError(f'need >=85 GiB free on {checkpoint_dir} before an update; previous checkpoint is retained')
                if not batch_path.exists():
                    selected = collect_training_groups(current, cells, folder)
                    rows = flatten_groups(selected, version, config['samples_per_group'])
                    write_json(folder / 'selected_groups.json', selected)
                    temp = folder / '.batch.jsonl.tmp'
                    temp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
                    temp.replace(batch_path)
                # Exiting serving above stops its owned vLLM, SAM and OpenPI processes.
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': config['train_gpus'],
                       'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
                       'PYTHONPATH': os.pathsep.join((str(ROOT), str(ROOT / 'rpent'), os.environ.get('PYTHONPATH', '')))}
                command = [config['train_python'], '-m', 'torch.distributed.run', '--standalone',
                           '--nproc_per_node=2', '-m', 'simplevla.rl.update', '--config', str(profile),
                           '--batch', str(batch_path), '--out', str(exported)]
                if resume:
                    command += ['--resume', resume]
                with (folder / f'train-{time.time_ns()}.log').open('x') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = process.wait()
                        if code:
                            raise subprocess.CalledProcessError(code, command)
                    finally:
                        stop_owned(process)
            marker = read_result(exported / 'update.json')
            if not marker or marker['next_update'] != update + 1 or not (exported / 'pytorch_model.bin').is_file():
                raise RuntimeError('updated actor is not durably exported')
            old_checkpoint = resume
            checkpoint = resume = str(exported.resolve())
            version = marker['policy_version']
            write_json(out / 'state.json', dict(next_update=update + 1, checkpoint=checkpoint,
                                               policy_version=version, completed_update=update))
            # Delete only checkpoints owned by this RL run, after durable replacement.
            prune_previous_checkpoint(old_checkpoint, exported, checkpoint_dir, settings)
            print(json.dumps(marker), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--rollout-config', type=Path, help='optional training profile overlaid on host settings')
    p.add_argument('--micro-batch-per-gpu', type=int, help='decisions per GPU forward/backward; overrides training profile')
    p.add_argument('--zero-stage', type=int, choices=(2, 3), help='DeepSpeed ZeRO stage; no offload')
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    config = json.loads(a.config.read_text())
    if a.rollout_config:
        config = rollout_config(config, json.loads(a.rollout_config.read_text()))
    if a.micro_batch_per_gpu is not None:
        if a.micro_batch_per_gpu < 1:
            p.error('--micro-batch-per-gpu must be positive')
        config['training']['micro_batch_per_gpu'] = a.micro_batch_per_gpu
    if a.zero_stage is not None:
        config['training']['zero_stage'] = a.zero_stage
    train(config, a.manifest, a.out.resolve())


if __name__ == '__main__':
    main()
