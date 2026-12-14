"""Checkpoint retention must preserve recoverability and stay within its run."""
import json
from pathlib import Path

import pytest

from simplevla.sft.night_pipeline import prune


def setup_run(tmp_path, *, zero=False, keep=20, epochs=3):
    out, root = tmp_path/'logs', tmp_path/'weights'
    out.mkdir(); root.mkdir()
    run = dict(out=str(out), checkpoint_dir=str(root), epochs=20, keep_models=keep,
               train_gpus=[0,1,2,3] if zero else [4], deepspeed_config='config' if zero else None)
    paths = []
    for epoch in range(1,epochs+1):
        p=root/f'checkpoint-{epoch*10}';p.mkdir();paths.append(p)
        for name in ('config.json','trainer_state.json'):
            (p/name).write_text('{}')
        (p/'model.safetensors').write_bytes(b'weights')
        if zero:
            tag=f'global_step{epoch*10}';(p/'latest').write_text(tag);s=p/tag;s.mkdir()
            # ZeRO-2 has one model-state file, unlike historical ZeRO-3 tests.
            (s/'mp_rank_00_model_states.pt').write_bytes(b'master')
            for rank in range(4):(s/f'zero_pp_rank_{rank}_mp_rank_00_optim_states.pt').write_bytes(b'adam')
        else:
            (p/'optimizer.pt').write_bytes(b'adam')
        (out/f'epoch-{epoch:03d}.json').write_text(json.dumps(dict(
            requested_epoch=epoch,epoch=epoch,step=epoch*10,checkpoint=str(p))))
    return run, paths


def test_zero2_keeps_all_models_and_newest_recovery(tmp_path):
    run, paths=setup_run(tmp_path,zero=True)
    prune(run)
    assert all((p/'model.safetensors').read_bytes()==b'weights' for p in paths)
    assert not (paths[0]/'global_step10').exists()
    assert len(list((paths[-1]/'global_step30').glob('*optim_states.pt')))==4
    prune(run)


def test_archived_followup_markers_are_safe_on_repeat(tmp_path):
    run, paths=setup_run(tmp_path,keep=2)
    prune(run);prune(run)
    assert not paths[0].exists()
    assert (Path(run['out'])/'epoch-001.archived.json').exists()
    assert (paths[-1]/'optimizer.pt').is_file()
    assert not (paths[-2]/'optimizer.pt').exists()


def test_incomplete_latest_cannot_prune_old_optimizer(tmp_path):
    run, paths=setup_run(tmp_path)
    (paths[-1]/'optimizer.pt').unlink()
    with pytest.raises(ValueError,match='newest optimizer'):prune(run)
    assert (paths[0]/'optimizer.pt').exists()


def test_foreign_checkpoint_is_rejected_before_deletion(tmp_path):
    run, paths=setup_run(tmp_path)
    p=Path(run['out'])/'epoch-001.json';s=json.loads(p.read_text());s['checkpoint']=str(tmp_path/'other');p.write_text(json.dumps(s))
    with pytest.raises(ValueError,match='unowned'):prune(run)
    assert (paths[1]/'optimizer.pt').exists()
