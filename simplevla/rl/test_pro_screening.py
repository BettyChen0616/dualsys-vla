"""PRO screening preserves the requested cell grid, RNG separation and held-out split."""
from dataclasses import asdict
import json
import pytest
from simplevla.eval.contract import Cell
from simplevla.rl.collect import make_jobs,summarize
from simplevla.rl.prepare_pro import candidate_cells
from simplevla.sft.pro_data import SUITES


def settings():
    return dict(samples_per_group=4,sampling_seed=525000,policy_version='first-rl30',validation_hashes=[])


def test_full_pro_grid_has_6240_groups_and_distinct_policy_seeds():
    entries={}
    for suite in SUITES:
        for task in range(10):
            for seed in range(11,50):
                c=Cell('libero-pro',suite,task,seed,seed,'a'*64)
                entries[c.key]={'state_sha256':c.init_sha256}
    cells=candidate_cells({'cells':entries});jobs=make_jobs(cells,settings())
    assert len(cells)==6240 and len(jobs)==24960
    assert len({j['sample_seed'] for j in jobs})==24960
    assert len({(c.suite,c.task_id) for c in cells})==160
    assert {c.seed for c in cells}==set(range(11,50))
    for start in range(0,len(jobs),4):
        group=jobs[start:start+4]
        assert len({j['group_id'] for j in group})==1
        assert len({j['cell']['init_sha256'] for j in group})==1
        assert {j['sample_index'] for j in group}==set(range(4))


def test_pro_seed40_is_training_eligible_unless_state_overlaps(tmp_path):
    c=Cell('libero-pro','libero_10_task',0,40,40,'a'*64);cfg=settings()
    jobs=make_jobs([c],cfg)
    records={(j['group_id'],j['sample_index']):dict(path=str(tmp_path),result=dict(
        valid=True,success_at_stop=j['sample_index']==0,sample_index=j['sample_index'],sample_seed=j['sample_seed'])) for j in jobs}
    assert summarize(tmp_path,jobs,records,cfg,'test')['rl_train_groups']==1
    cfg['validation_hashes']=[c.init_sha256]
    status=summarize(tmp_path,jobs,records,cfg,'test')
    assert status['categories']['mixed']==1 and status['rl_train_groups']==0


@pytest.mark.parametrize('variant',['swap','object','lan','task'])
def test_pro_long_suite_keeps_600_steps(variant):
    from simplevla.rl.rollout import control_step_limit
    c={'max_steps':400,'long_max_steps':600}
    assert control_step_limit('libero_10_'+variant,c)==600
    assert control_step_limit('libero_spatial_'+variant,c)==400


def test_missing_candidate_is_not_silently_dropped():
    with pytest.raises(KeyError):candidate_cells({'cells':{}})
