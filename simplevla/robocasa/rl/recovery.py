"""Opt-in restore of one complete, uncommitted policy-0 rollout from this run."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

from simplevla.rl_verl.contracts import digest, p13_dispatch_order, p13_minibatches, seed_for, write_json


def model_hashes(model):
    files = sorted(p for p in Path(model).iterdir() if p.suffix in ('.safetensors', '.json', '.jinja'))
    if not any(p.suffix == '.safetensors' for p in files):
        raise ValueError('Missing starting model')
    return {p.name: digest(p) for p in files}


def bundle_hash(source, count):
    h = hashlib.sha256()
    for name in ('progress.json', 'summary.json'):
        h.update(digest(source / name).encode())
    for i in range(count):
        episode = source / f'episode-{i:04d}'
        for p in (episode.with_suffix('.job.json'), episode / 'result.json', episode / 'generations.jsonl.gz'):
            h.update(digest(p).encode())
    return h.hexdigest()


def read_episode(path, cell, uid, trial, services, images):
    job = json.loads(path.with_suffix('.job.json').read_text())
    expected = dict(cell=cell, group_uid=uid, trial_index=trial, trajectory_uid=f'{uid}-trial-{trial}',
                    policy_version=0, out=str(path), config=services)
    if job != expected:
        raise ValueError(f'Job differs from live sampler: {path}')
    result = json.loads((path / 'result.json').read_text())
    if (result.get('valid') is not True or result.get('scoring') != 'success_at_stop'
            or not isinstance(result['success_at_stop'], bool)
            or result['reward'] != float(result['success_at_stop'])
            or result['init_state_sha256'] != cell['init_sha256']
            or any(result[k] != cell[k] for k in ('benchmark', 'split', 'task_name', 'task_language', 'seed'))):
        raise ValueError(f'Invalid strict reward or initial state: {path}')
    with gzip.open(path / 'generations.jsonl.gz', 'rt') as stream:
        decisions = [json.loads(line) for line in stream]
    if not decisions or len(decisions) != result['vlm_calls']:
        raise ValueError(f'Incomplete generations: {path}')
    for turn, d in enumerate(decisions):
        sampling = dict(temperature=.6, top_p=1., top_k=-1, max_tokens=768, logprobs=True,
                        seed=seed_for(42, 0, uid, trial, turn))
        if d['turn_id'] != turn or d['policy_version'] != 0 or d['sampling'] != sampling:
            raise ValueError(f'Generation identity changed: {path}/{turn}')
        if len(d['images']) not in (2, 4, 6) or len(d['images']) != len(d['image_grid_thw']):
            raise ValueError(f'Invalid image count: {path}/{turn}')
        for image in d['images']:
            p = Path(image['path'])
            if not p.resolve().is_relative_to(path.resolve()):
                raise ValueError(f'Unexpected image path: {p}')
            if p not in images:
                images[p] = digest(p)
            if images[p] != image['sha256']:
                raise ValueError(f'Image contents changed: {p}')
    return dict(**job, result=result, reward=float(result['success_at_stop']), decisions=decisions)


def check_layout(output, mini, original):
    mb = p13_minibatches(len(output), mini)
    layout = dict(dispatch_order=p13_dispatch_order(len(output), 4, mini),
                  minibatches=[[str(output.non_tensor_batch['row_id'][i]) for i in ids] for ids in mb],
                  response_token_denominators=[int(output.batch['response_mask'][ids].sum()) for ids in mb])
    if layout != original:
        raise ValueError('Original update layout or token denominators changed')
    return sum(layout['response_token_denominators'])


def recover_first_rollout(config, prompts, pad_token):
    s = config.simplevla
    run = Path(s.run_dir)
    gates = json.loads((run / 'acceptance/gates.json').read_text())
    plan = gates.get('first_rollout_recovery')
    if not plan:
        return None
    started = time.monotonic()
    groups, n = config.data.train_batch_size, config.actor_rollout_ref.rollout.n
    checkpoint = Path(config.trainer.default_local_dir) / 'latest_checkpointed_iteration.txt'
    if (s.benchmark != 'robocasa365' or int(prompts.meta_info['global_steps']) != 1 or checkpoint.exists()
            or plan['run_id'] != s.run_id or (groups, n, len(prompts)) != (32, 8, 256)
            or not re.fullmatch(r'attempt-[0-9]{3}', plan['source'])
            or digest(run / 'resolved_config.json') != plan['config_sha256']
            or model_hashes(config.actor_rollout_ref.model.path) != plan['model_sha256']):
        raise ValueError('Not the approved uncommitted initial rollout')
    source = run / 'rollouts/step-000001' / plan['source']
    progress = json.loads((source / 'progress.json').read_text())
    if (progress != dict(completed=256, total=256, active=0, peak=32)
            or bundle_hash(source, len(prompts)) != plan['bundle_sha256']):
        raise ValueError('Incomplete or modified rollout')
    services = dict(sam_url=s.sam_url, pi_port=s.pi_port, vla_url=s.vla_url)
    fields = prompts.non_tensor_batch
    images = {}
    rows = [read_episode(source / f'episode-{i:04d}', fields['extra_info'][i]['cell'],
                         str(fields['uid'][i]), i % n, services, images) for i in range(len(prompts))]
    from simplevla.rl_verl.batch import flatten
    mini = config.actor_rollout_ref.actor.ppo_mini_batch_size * n
    output = flatten(rows, groups, n, 0, pad_token, dict(prompts.meta_info), mini=mini)
    metrics = output.meta_info['vln_metrics']
    metrics['rollout/peak_active_envs'] = progress['peak']
    if metrics != json.loads((source / 'summary.json').read_text()):
        raise ValueError('Reconstructed rollout statistics changed')
    original = run / 'updates/step-000001-layout.json'
    if digest(original) != plan['layout_sha256']:
        raise ValueError('Missing or modified reference layout')
    tokens = check_layout(output, mini, json.loads(original.read_text()))
    elapsed = time.monotonic() - started
    output.meta_info['timing'] = {'h1_recovery': elapsed}
    metrics['rollout/reused_episodes'] = len(rows)
    record = dict(source=str(source), policy_version=0, images=len(images), tokens=tokens,
                  verified_seconds=elapsed, metrics=metrics, layout_sha256=plan['layout_sha256'])
    write_json(source.parent / 'recovery.json', record)
    print(f'[RoboCasa recovery] {record}', flush=True)
    return output
