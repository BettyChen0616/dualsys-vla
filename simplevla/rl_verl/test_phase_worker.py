"""Weight sync must not overlap resident Adam state with vLLM wake-up."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from .worker import PhaseWorker, ActorRolloutRefWorker


@pytest.mark.parametrize('fails', [False, True])
def test_host_offloads_adam_before_native_sync(fails):
    events = []
    engine = SimpleNamespace(to=lambda *a, **kw: events.append(('move', a, kw)))
    worker = object.__new__(PhaseWorker)
    worker.actor = SimpleNamespace(engine=engine)

    async def native(self, global_steps=None, mode='auto'):
        events.append(('sync', global_steps, mode))
        if fails:
            raise RuntimeError('sync failed')
        return 'synced'

    with patch('simplevla.rl_verl.worker.HOST', {'host': '3090'}), \
         patch.object(ActorRolloutRefWorker, 'update_weights', native), \
         patch('torch.cuda.synchronize', side_effect=lambda: events.append('synchronize')), \
         patch('torch.cuda.empty_cache', side_effect=lambda: events.append('empty_cache')):
        if fails:
            with pytest.raises(RuntimeError, match='sync failed'):
                asyncio.run(worker.update_weights(7, 'naive'))
        else:
            assert asyncio.run(worker.update_weights(7, 'naive')) == 'synced'
    assert events == [('move', ('cpu',), dict(model=False, optimizer=True, grad=False)),
                      'synchronize', 'empty_cache', ('sync', 7, 'naive')]


def test_a800_sync_keeps_native_behavior():
    worker = object.__new__(PhaseWorker)
    async def native(self, global_steps=None, mode='auto'):
        return global_steps, mode
    with patch('simplevla.rl_verl.worker.HOST', {}), \
         patch.object(ActorRolloutRefWorker, 'update_weights', native):
        assert asyncio.run(worker.update_weights(3)) == (3, 'auto')


@pytest.mark.parametrize('export', [False, True])
def test_async_native_snapshots_start_before_export(tmp_path, export):
    from .async_checkpoint import wait_for_snapshots
    import torch
    manager = SimpleNamespace()
    worker = object.__new__(PhaseWorker)
    def save(*args, **kwargs):
        for kind in ('model', 'optim', 'extra_state'):
            manager._simplevla_snapshot_sink(dict(version=5), tmp_path / f'{kind}.pt')
        assert worker._snapshot_writer.future is not None
    worker.actor = SimpleNamespace(engine=SimpleNamespace(checkpoint_manager=manager),save_checkpoint=save)
    worker.save_final_checkpoint = save
    with patch('torch.distributed.get_rank', return_value=0):
        result = worker.stage_native_checkpoint(str(tmp_path), 5, with_export=export)
    worker._snapshot_writer.close()
    wait_for_snapshots(tmp_path, 5, world_size=1, timeout=1)
    assert not hasattr(manager, '_simplevla_snapshot_sink')
    assert result['step'] == 5
    assert torch.load(tmp_path / 'extra_state.pt')['version'] == 5
