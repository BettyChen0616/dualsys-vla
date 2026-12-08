"""Fixed-budget rollout, eight-sample groups, and continuous environment slots."""
from contextlib import nullcontext
from copy import deepcopy
import gzip
import json
import threading

import pytest

from simplevla.rl.collect import make_jobs, queued_results, summarize
from simplevla.rl.data import flatten_groups
from simplevla.rl.test_contract import cell, config
import simplevla.rl.train as training


def test_queue_refills_32_slots_while_slow_episode_and_reporting_wait():
    started = threading.Event()
    release_fast, release_slow, release_report = (threading.Event() for _ in range(3))
    all_fast_finished = threading.Event()
    lock = threading.Lock()
    state = dict(active=0, peak=0, fast_finished=0)
    outputs, errors = [], []

    def worker(job):
        with lock:
            state['active'] += 1
            state['peak'] = max(state['peak'], state['active'])
            if state['active'] == 32:
                started.set()
        try:
            if job == 0:
                assert release_slow.wait(10)
            elif job < 32:
                assert release_fast.wait(10)
            return job
        finally:
            with lock:
                state['active'] -= 1
                if job != 0:
                    state['fast_finished'] += 1
                    if state['fast_finished'] == 255:
                        all_fast_finished.set()

    def consume():
        results = queued_results(range(256), worker, 32, threading.Event())
        try:
            outputs.append(next(results))
            assert release_report.wait(10)  # simulate slow result/status reporting
            outputs.extend(results)
        except BaseException as exc:
            errors.append(exc)
        finally:
            results.close()

    consumer = threading.Thread(target=consume)
    consumer.start()
    try:
        assert started.wait(5)
        release_fast.set()
        # All 255 other episodes finish while episode 0 AND the reporter wait.
        assert all_fast_finished.wait(5)
    finally:
        release_fast.set(); release_slow.set(); release_report.set()
        consumer.join(10)
    assert not consumer.is_alive() and not errors
    assert state['peak'] == 32
    assert sorted(outputs) == [(i, i) for i in range(256)]


@pytest.mark.parametrize('all_equal', [False, True])
def test_fixed_32_by_8_batch_never_resamples(tmp_path, monkeypatch, all_equal):
    settings = dict(seed=42, rollout_groups_per_batch=32, dynamic_sampling=False)
    cfg = {**config(), 'samples_per_group': 8, 'parallel': 32, 'update_index': 1, 'training': settings}
    calls = []

    def fake_collect(current, cells, out, **kwargs):
        calls.append((current, cells, kwargs))
        out.mkdir()
        jobs = make_jobs(cells, current)
        records = {}
        for index, job in enumerate(jobs):
            group = index // 8
            success = False if all_equal or group == 0 else True if group == 1 else job['sample_index'] == 0
            records[job['group_id'], job['sample_index']] = dict(path=str(out), result=dict(
                valid=True, success_at_stop=success, sample_index=job['sample_index'], sample_seed=job['sample_seed']))
        return summarize(out, jobs, records, current, 'complete')

    monkeypatch.setattr(training, 'serving', lambda *_: nullcontext())
    monkeypatch.setattr(training, 'collect', fake_collect)
    if all_equal:
        with pytest.raises(RuntimeError, match='no mixed groups'):
            training.collect_training_groups(cfg, [cell(init=i) for i in range(32)], tmp_path)
    else:
        selected = training.collect_training_groups(cfg, [cell(init=i) for i in range(32)], tmp_path)
        assert len(selected) == 30
    assert len(calls) == 1
    assert calls[0][2] == dict(manage_services=False, phase_barrier=False)
    summary = json.loads((tmp_path / 'rollout_summary.json').read_text())
    assert summary['episodes'] == summary['fixed_episode_budget'] == 256
    assert summary['kept_episodes'] == (0 if all_equal else 240)
    assert summary['dynamic_sampling'] is False


@pytest.mark.parametrize('n', [4, 8])
def test_full_group_flattening_supports_n_and_rejects_bad_identity(tmp_path, n):
    cfg = {**config(), 'samples_per_group': n}
    jobs = make_jobs([cell()], cfg)
    group = dict(category='mixed', rl_eligible=True, group_id=jobs[0]['group_id'], cell=jobs[0]['cell'], episodes=[])
    for job in jobs:
        path = tmp_path / str(job['sample_index'])
        path.mkdir()
        reward = int(job['sample_index'] == 0)
        result = dict(valid=True, policy_version='test', init_state_sha256=job['cell']['init_sha256'],
                      group_id=job['group_id'], sample_index=job['sample_index'], sample_seed=job['sample_seed'],
                      environment_seed=0, success_at_stop=bool(reward))
        (path / 'result.json').write_text(json.dumps(result))
        generation = dict(policy_version='test', temperature=1., sample_seed=job['sample_seed'],
                          top_p=1., top_k=-1, response_ids=[1, 2], response_logprobs=[-.2, -.5], response_mask=[1, 1])
        with gzip.open(path / 'generations.jsonl.gz', 'wt') as stream:
            stream.write(json.dumps(generation) + '\n')
        group['episodes'].append(dict(path=str(path), sample_index=job['sample_index'], sample_seed=job['sample_seed'], reward=reward))
    rows = flatten_groups([group], 'test', n)
    assert len(rows) == n and sum(row['advantage'] for row in rows) == pytest.approx(0.)
    assert rows[0]['advantage'] > 0 > rows[-1]['advantage']
    for key in ('sample_index', 'sample_seed'):
        broken = deepcopy(group)
        broken['episodes'][-1][key] = broken['episodes'][0][key]
        with pytest.raises(ValueError, match='distinct trajectories'):
            flatten_groups([broken], 'test', n)


def test_training_profile_does_not_change_screening_config():
    original = {**config(), 'parallel': 16, 'checkpoint': '/original-sft',
                'training': {'mixed_groups_per_update': 4, 'max_candidate_groups': 32}}
    before = deepcopy(original)
    profile = {'samples_per_group': 8, 'parallel': 32,
               'training': {'rollout_groups_per_batch': 32, 'dynamic_sampling': False}}
    merged = training.rollout_config(original, profile)
    assert original == before
    assert merged['samples_per_group'] == 8 and merged['parallel'] == 32
    assert merged['checkpoint'] == '/original-sft'
    assert 'mixed_groups_per_update' not in merged['training']
    assert merged['training']['dynamic_sampling'] is False
