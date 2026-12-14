"""Account validation and evaluation logging without remote mutations or CUDA."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from simplevla.rl_verl import swanlab_tracking as tracking
from simplevla.rl_verl.metrics import CommittedLogger


def account_api(username=tracking.ACCOUNT, accessible=True):
    project = NS(wrapper=lambda:NS(ok=accessible, data=NS(name=tracking.PROJECT)))
    return NS(username=username, project=Mock(return_value=project))


def test_check_authenticates_original_user_and_reads_existing_project(monkeypatch):
    api = account_api()
    sdk = NS(Api=Mock(return_value=api))
    monkeypatch.setitem(__import__('sys').modules,'swanlab',sdk)
    assert tracking.require_account()['url'] == tracking.PROJECT_URL
    api.project.assert_called_once_with('janechen525/simplevla-rl-verl')
    sdk.Api.assert_called_once_with(host=tracking.API_HOST)


@pytest.mark.parametrize('case', ['missing','wrong_user','inaccessible','wrong_project'])
def test_wrong_login_or_project_stops_before_run_creation(monkeypatch, case):
    api = account_api(username='another-user' if case=='wrong_user' else tracking.ACCOUNT,
                      accessible=case!='inaccessible')
    sdk = NS(Api=Mock(side_effect=ValueError('private credential error') if case=='missing' else None,
                     return_value=api), init=Mock())
    monkeypatch.setitem(__import__('sys').modules,'swanlab',sdk)
    with pytest.raises(RuntimeError) as error:
        tracking.require_account('wrong' if case=='wrong_project' else tracking.PROJECT)
    assert 'private credential error' not in str(error.value)
    sdk.init.assert_not_called()


def config(root):
    return dict(simplevla=dict(run_dir=str(root/'run'), evaluation_datasets=['libero160'],
                               final_evaluation_datasets=['libero160','pro800']),
                trainer=dict(default_local_dir=str(root/'ckpt'),total_training_steps=30))


def status(root, step, complete=True):
    d = dict(stage='completed' if complete else 'evaluating',checkpoint_update=step, datasets={})
    for name,n,k in [('libero160',160,85)]+([('pro800',800,133)] if step==30 else []):
        d['datasets'][name] = dict(planned=n, valid=n, successes=k, success_rate=k/n)
    d['valid'] = sum(v['valid'] for v in d['datasets'].values())
    path = root/f'run/evaluations/step-{step:06d}/status.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d))
    return path


def fake_sdk(monkeypatch):
    sdk=NS(init=Mock(), log=Mock(), Settings=lambda **kw:kw, finish=Mock())
    monkeypatch.setitem(__import__('sys').modules,'swanlab',sdk)
    monkeypatch.setattr(tracking,'require_account', lambda project:dict(passed=True))
    return sdk


def test_partial_eval_excluded_and_malformed_completed_rejected(tmp_path):
    path=status(tmp_path,30,complete=False)
    assert tracking.completed_evaluations(tmp_path/'run',config(tmp_path)) == {}
    path=status(tmp_path,30)
    row=json.loads(path.read_text())
    row['datasets']['pro800']['valid']=799
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='Incomplete'):
        tracking.completed_evaluations(tmp_path/'run',config(tmp_path))


def test_eval_columns_and_restart_use_same_cloud_run(tmp_path,monkeypatch):
    sdk=fake_sdk(monkeypatch)
    c=config(tmp_path)
    ckpt=Path(c['trainer']['default_local_dir'])
    ckpt.mkdir()
    (ckpt/'latest_checkpointed_iteration.txt').write_text('30')
    logger=CommittedLogger(tracking.PROJECT,'experiment',['swanlab'],c)
    run_id=logger.identity['id']
    logger.log({'rollout/reward_mean':.4,'actor/entropy':.2},30)
    status(tmp_path,5)
    status(tmp_path,30)
    sdk.log.reset_mock()
    logger.replay()
    calls=sdk.log.call_args_list
    assert [call.kwargs['step'] for call in calls] == [5,30]
    assert calls[-1].args[0]['eval/pro800/successes'] == 133
    assert calls[-1].args[0]['eval/libero160/success_rate'] == 85/160
    resumed=CommittedLogger(tracking.PROJECT,'experiment',['swanlab'],c)
    assert resumed.identity['id'] == run_id
    assert sdk.log.call_count == 2
    assert all(call.kwargs['workspace']=='janechen525' and call.kwargs['resume']=='allow'
               for call in sdk.init.call_args_list)
    rows=list(csv.DictReader((tmp_path/'run/results.csv').open()))
    assert len(rows)==2 and rows[-1]['pro800_successes']=='133'
    assert rows[-1]['reward']=='0.4' and rows[-1]['entropy']=='0.2'


def test_final_resume_publishes_completed_evaluation_without_training(tmp_path,monkeypatch):
    from omegaconf import OmegaConf
    from simplevla.rl_verl.host_trainer import HostTrainer
    sdk=fake_sdk(monkeypatch)
    c=config(tmp_path)
    c['trainer'].update(project_name=tracking.PROJECT,experiment_name='resume-test',logger=['swanlab'])
    ckpt=Path(c['trainer']['default_local_dir'])
    ckpt.mkdir()
    (ckpt/'latest_checkpointed_iteration.txt').write_text('30')
    tr=HostTrainer.__new__(HostTrainer)
    tr.config=OmegaConf.create(c)
    tr.total_training_steps=30
    tr._load_checkpoint=Mock(side_effect=lambda:status(tmp_path,30))
    tr._shutdown_dump_executor=Mock()
    tr.fit()
    tr._load_checkpoint.assert_called_once()
    sdk.log.assert_called_once()
    assert sdk.log.call_args.kwargs['step']==30
    sdk.finish.assert_called_once_with(state='success',error=None)
