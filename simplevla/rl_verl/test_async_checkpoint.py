import json
from pathlib import Path
import threading
from unittest.mock import patch

import pytest
import torch

from .async_checkpoint import NativeSnapshotWriter, wait_for_snapshots
from .metrics import CommittedLogger


def test_background_snapshot_is_immutable_and_native(tmp_path):
    writer = NativeSnapshotWriter()
    gate = threading.Event()
    writer.executor.submit(gate.wait)
    tensor = torch.tensor([1., 2.])
    value = {'tensor':tensor, 'metadata':{'step':7}}
    writer.begin()
    for kind in ('model','optim','extra_state'):
        writer.stage(value, tmp_path/f'{kind}.pt')
    writer.submit(tmp_path, rank=0, step=7)
    tensor.add_(10)
    value['metadata']['step'] = 99
    assert not (tmp_path/'model.pt').exists()
    gate.set()
    writer.close()
    wait_for_snapshots(tmp_path, 7, world_size=1, timeout=1)
    for kind in ('model','optim','extra_state'):
        saved = torch.load(tmp_path/f'{kind}.pt', weights_only=False)
        assert saved['tensor'].tolist() == [1., 2.]
        assert saved['metadata']['step'] == 7
        assert (tmp_path/f'{kind}.pt').read_bytes()[:2] != b'\x1f\x8b'


def test_failed_write_is_not_a_complete_checkpoint(tmp_path):
    writer = NativeSnapshotWriter()
    writer.begin()
    for kind in ('model','optim','extra_state'):
        writer.stage({'value':torch.ones(2)},tmp_path/f'{kind}.pt')
    (tmp_path/'model.pt').write_bytes(b'existing')
    writer.submit(tmp_path,0,3)
    with pytest.raises(FileExistsError):writer.close()
    with pytest.raises(RuntimeError, match='failed'):
        wait_for_snapshots(tmp_path,3,world_size=1,timeout=1)
    assert (tmp_path/'model.pt').read_bytes() == b'existing'


def test_incomplete_rank_set_cannot_commit(tmp_path):
    (tmp_path/'async-save-rank-0.json').write_text(json.dumps({'rank':0,'step':1,'status':'complete'}))
    with pytest.raises(TimeoutError):wait_for_snapshots(tmp_path,1,timeout=0)


def test_metrics_visible_before_async_commit_and_archived_on_rollback(tmp_path):
    config={'simplevla':{'run_dir':str(tmp_path/'run')},
            'trainer':{'default_local_dir':str(tmp_path/'ckpt'),'total_training_steps':30}}
    logger=CommittedLogger('project','test',['console'],config)
    logger.log({'reward':.5},1)
    original=logger.identity['id']
    assert logger.identity['published_step']==1
    assert logger.latest()==0
    restarted=CommittedLogger('project','test',['console'],config)
    assert restarted.identity['id']!=original
    assert not (tmp_path/'run/metrics/step-000001.json').exists()
    assert len(list((tmp_path/'run/metrics-abandoned').glob('*/step-000001.json')))==1
