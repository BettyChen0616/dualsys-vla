"""Regression tests for TP wake order and rejecting stale first-step data."""
import asyncio
import gzip
import json
from types import SimpleNamespace

import pytest

from simplevla.rl_verl.contracts import digest, seed_for, write_json
from .recovery import read_episode, recover_first_rollout


def test_all_ranks_release_before_wake(monkeypatch):
    from . import worker
    calls = []

    def move(device, **kwargs):
        assert device == 'cpu' and kwargs == dict(model=False, optimizer=True, grad=False)
        calls.append('adam')

    async def wake(self, global_steps, mode):
        calls.append('wake')
        return global_steps, mode

    w = object.__new__(worker.RoboCasaWorker)
    w.actor = SimpleNamespace(engine=SimpleNamespace(to=move))
    monkeypatch.setattr(worker.ContinuationWorker, 'update_weights', wake)
    monkeypatch.setattr(worker.torch.cuda, 'synchronize', lambda: calls.append('sync'))
    monkeypatch.setattr(worker.torch.cuda, 'empty_cache', lambda: calls.append('empty'))
    monkeypatch.setattr(worker.torch.cuda, 'memory_reserved', lambda: 100)
    monkeypatch.setattr(worker.torch.cuda, 'mem_get_info', lambda: (100, 200))
    monkeypatch.setattr(worker.torch.distributed, 'barrier', lambda: calls.append('barrier'))
    monkeypatch.setattr(worker.torch.distributed, 'get_rank', lambda: 0)
    assert asyncio.run(w.update_weights(global_steps=1, mode='auto')) == (1, 'auto')
    assert calls == ['adam', 'sync', 'empty', 'barrier', 'wake']


@pytest.mark.parametrize('change', ['none', 'trial', 'reward', 'init', 'policy', 'seed', 'image', 'partial'])
def test_episode_identity(tmp_path, change):
    path = tmp_path / 'episode-0000'
    path.mkdir()
    cell = dict(benchmark='robocasa365', task_name='OpenDrawer', task_language='Open the drawer.',
                split='atomic', seed=23, init_sha256='a'*64)
    job = dict(cell=cell, group_uid='u', trial_index=0, trajectory_uid='u-trial-0', policy_version=0,
               out=str(path), config={})
    result = dict(**cell, valid=True, scoring='success_at_stop', success_at_stop=False, reward=0.,
                  vlm_calls=1, init_state_sha256=cell['init_sha256'])
    image = path / 'frame'
    image.write_bytes(b'frame')
    d = dict(turn_id=0, policy_version=0, images=[dict(path=str(image), sha256=digest(image))]*2,
             image_grid_thw=[[1, 2, 2]]*2, sampling=dict(temperature=.6, top_p=1., top_k=-1,
             max_tokens=768, logprobs=True, seed=seed_for(42, 0, 'u', 0, 0)))
    if change == 'trial':
        job['trial_index'] = 1
    elif change == 'reward':
        result['reward'] = 1.
    elif change == 'init':
        result['init_state_sha256'] = 'b'*64
    elif change == 'policy':
        d['policy_version'] = 1
    elif change == 'seed':
        d['sampling']['seed'] += 1
    elif change == 'image':
        image.write_bytes(b'other')
    elif change == 'partial':
        result['vlm_calls'] += 1
    write_json(path.with_suffix('.job.json'), job)
    write_json(path/'result.json', result)
    with gzip.open(path/'generations.jsonl.gz', 'wt') as f:
        f.write(json.dumps(d))
    if change == 'none':
        assert read_episode(path, cell, 'u', 0, {}, {})['reward'] == 0.
    else:
        with pytest.raises(ValueError):
            read_episode(path, cell, 'u', 0, {}, {})


def test_only_uncommitted_policy_zero(tmp_path):
    c = SimpleNamespace(simplevla=SimpleNamespace(run_dir=str(tmp_path), benchmark='robocasa365'),
                        data=SimpleNamespace(train_batch_size=32),
                        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8)),
                        trainer=SimpleNamespace(default_local_dir=str(tmp_path)))
    gates = tmp_path / 'acceptance/gates.json'
    write_json(gates, {})
    batch = SimpleNamespace(meta_info={'global_steps': 1})
    assert recover_first_rollout(c, batch, 0) is None
    write_json(gates, {'first_rollout_recovery': {'source': 'attempt-002'}})
    (tmp_path/'latest_checkpointed_iteration.txt').write_text('1')
    with pytest.raises(ValueError):
        recover_first_rollout(c, batch, 0)
    batch.meta_info['global_steps'] = 2
    with pytest.raises(ValueError):
        recover_first_rollout(c, batch, 0)
