"""Exercise benchmark identity, held-out state rejection and actual RPC launch contracts."""
import json
from pathlib import Path
import pytest
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.deployment import LOCATIONS
from simplevla.rl_verl.contracts import digest
from simplevla.robocasa.rl.dataset import RoboCasaDataset,read_cells


def test_formal_recipe():
    c=build('contract-test')
    assert (c.data.train_batch_size,c.actor_rollout_ref.rollout.n,c.simplevla.envs)==(32,8,32)
    assert c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu==4
    assert c.trainer.total_epochs==3 and c.trainer.total_training_steps==30
    assert c.actor_rollout_ref.actor.strategy=='fsdp'
    assert c.actor_rollout_ref.rollout.tensor_model_parallel_size==4
    assert list(c.simplevla.evaluation_datasets)==['robocasa340']
    assert c.simplevla.env_module=='simplevla.robocasa.rl.env_server'
    assert Path(c.actor_rollout_ref.model.path).name=='checkpoint-2268'


def test_complete_groups_and_seed_identity():
    c=build('contract-test')
    data=RoboCasaDataset(c.data.train_files,config=c.data)
    assert len(data)==446 and len({r['task_name'] for r in data.cells})==39
    for i in range(len(data)):
        item=data[i]
        assert item['extra_info']['cell']['init_sha256']==data.cells[i]['initial_state_sha256']
        assert item['data_source']=='robocasa365'


@pytest.mark.parametrize('change',['duplicate','seed','all_failed','all_passed','hash','eval_overlap'])
def test_reject_corrupt_manifest(tmp_path,change):
    rows=[json.loads(x) for x in Path(LOCATIONS['manifest']).read_text().splitlines()]
    contract=dict(LOCATIONS)
    if change=='duplicate':rows[1]=dict(rows[0])
    elif change=='seed':rows[0]['seed']=1
    elif change=='all_failed':rows[0]['successes']=0
    elif change=='all_passed':rows[0]['successes']=4
    elif change=='hash':rows[0]['initial_state_sha256']='bad'
    else:
        e=json.loads(Path(LOCATIONS['evaluation_manifests'][0]['path']).read_text())
        match=next(r for r in e if r['task_name']==rows[0]['task_name'])
        rows[0]['initial_state_sha256']=match['initial_state_sha256']
    p=tmp_path/'train.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    contract['manifest_sha256']=digest(p)
    with pytest.raises(ValueError):read_cells(p,contract)


def test_manifest_hash_is_not_optional(tmp_path):
    p=tmp_path/'train.jsonl';p.write_text(Path(LOCATIONS['manifest']).read_text()+'\n')
    with pytest.raises(ValueError):read_cells(p,LOCATIONS)


def test_fixture_prompts_match_current_h1():
    from simplevla.robocasa.prompts import system_prompt
    from simplevla.robocasa.planner import tool_schemas
    rows=[json.loads(r) for r in Path(LOCATIONS['fixture_source']).read_text().splitlines()]
    assert sorted(len(r['images']) for r in rows)==[2,2,4,4,6,6]
    for r in rows:
        episode=Path(r['fixture_source'])
        config=json.loads((episode/'config.json').read_text())
        assert r['system']==system_prompt(config['task_name'],20,1800 if config['split']=='atomic' else 3600)
        assert r['tools']==tool_schemas()
        assert all(Path(i['path']).is_file() for i in r['images'])


def test_ten_step_boundary_repairs_interrupted_result_publication(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    from omegaconf import OmegaConf
    from simplevla.rl_verl.host_trainer import HostTrainer
    called=[]
    settings=dict(benchmark='robocasa365',run_dir=str(tmp_path),inference_save_freq=10,
                  evaluation_steps=[10,20,30],evaluation_expected=340)
    obj=SimpleNamespace(global_steps=5,total_training_steps=30,latest_only=False,
        config=OmegaConf.create({'simplevla':settings}),_evaluate_boundary=called.append)
    with patch('simplevla.rl_verl.host_trainer.archive_export',return_value=tmp_path) as archive:
        HostTrainer._finish_boundary(obj,tmp_path)
        archive.assert_not_called()
        obj.global_steps=10
        p=tmp_path/'evaluations/step-000010/status.json';p.parent.mkdir(parents=True)
        p.write_text(json.dumps(dict(stage='completed',valid=340,datasets={'atomic':{}})))
        HostTrainer._finish_boundary(obj,tmp_path)
        assert called==[tmp_path]
        p.write_text(json.dumps(dict(stage='completed',valid=340,checkpoint_update=10,
                                     datasets={'robocasa340':{}})))
        HostTrainer._finish_boundary(obj,tmp_path)
        assert called==[tmp_path]
