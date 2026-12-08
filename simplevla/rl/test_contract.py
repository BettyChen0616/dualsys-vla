import json
from pathlib import Path
import pytest

from simplevla.eval.contract import Cell
from simplevla.rl.collect import make_jobs, completed_sample, summarize, sample_root
from simplevla.rl.reward import group_statistics, group_advantages, trajectory_reward


def config():
    return dict(samples_per_group=4, sampling_seed=50, policy_version='test', validation_hashes=[])


def cell(suite='libero_spatial', init=0):
    return Cell('libero', suite, 0, init, 0, 'a' * 64)


def test_groups_require_four_valid_episodes():
    good = dict(valid=True, success_at_stop=True)
    bad = dict(valid=True, success_at_stop=False)
    assert group_statistics([good] * 4)['category'] == 'all_success'
    assert group_statistics([bad] * 4)['category'] == 'all_failure'
    assert group_statistics([good, bad, bad, bad])['successes'] == 1
    assert group_statistics([good, bad, bad, bad])['category'] == 'mixed'
    assert group_statistics([good] * 3)['category'] == 'incomplete'
    assert group_statistics([good] * 3 + [dict(valid=False, success_at_stop=True)])['category'] == 'incomplete'
    with pytest.raises(ValueError):
        trajectory_reward(dict(valid=False, success_at_stop=False))


def test_advantage_and_priority():
    a = group_advantages([0, 0, 0, 1])
    assert sum(a) == pytest.approx(0)
    assert a[3] > 0 > a[0]
    assert group_advantages([1, 1, 1, 1]) == [0] * 4
    jobs = make_jobs([cell('libero_90'), cell('libero_10'), cell()], config())
    assert [j['phase'] for j in jobs] == ['four_suites'] * 8 + ['libero90'] * 4
    assert len({j['sample_seed'] for j in jobs}) == 12
    assert len({j['cell']['seed'] for j in jobs}) == 1


def test_resume_rejects_identity_mismatch(tmp_path):
    job = make_jobs([cell()], config())[0]
    path = sample_root(tmp_path, job) / 'attempt-000001'
    path.mkdir(parents=True)
    (path / 'result.json').write_text(json.dumps(dict(valid=True, policy_version='stale')))
    with pytest.raises(ValueError, match='identity'):
        completed_sample(tmp_path, job, config())


def test_validation_is_screened_but_excluded_from_rl(tmp_path):
    jobs = make_jobs([cell(init=40)], config())
    records = {(j['group_id'], j['sample_index']): dict(path=str(tmp_path), result=dict(
        valid=True, success_at_stop=j['sample_index'] == 0, sample_index=j['sample_index'],
        sample_seed=j['sample_seed'])) for j in jobs}
    status = summarize(tmp_path, jobs, records, config(), 'test')
    assert status['categories']['mixed'] == 1
    assert status['pass_at_k'] == 1
    assert status['rl_train_groups'] == 0
    assert len((tmp_path / 'selected_mixed.tsv').read_text().splitlines()) == 2
    assert len((tmp_path / 'rl_train.tsv').read_text().splitlines()) == 1


def test_clipped_loss_masks_and_gradients():
    torch = pytest.importorskip('torch')
    from simplevla.rl.loss import clipped_surrogate
    new = torch.tensor([0., 0., 0.], requires_grad=True)
    loss, stats = clipped_surrogate(new, torch.zeros(3), 1., torch.tensor([1., 0., 1.]))
    loss.backward()
    assert new.grad.tolist() == [-1., 0., -1.]
    assert stats['tokens'] == 2
    new = torch.tensor([1.], requires_grad=True)
    loss, _ = clipped_surrogate(new, torch.zeros(1), 1., torch.ones(1))
    loss.backward()
    assert new.grad.item() == 0  # positive advantage is clipped above upper bound


def test_two_gpu_batch_scaling():
    from simplevla.rl.update import ds_config
    c = ds_config(dict(max_grad_norm=1), 17)
    assert c['train_batch_size'] == 34
    assert c['zero_optimization']['stage'] == 3


def test_global_token_scaling_with_uneven_decisions():
    torch = pytest.importorskip('torch')
    from simplevla.rl.loss import clipped_surrogate
    # Three rows on two ranks need a zero-masked fourth microbatch. Simulate
    # DeepSpeed GAS division and distributed gradient averaging exactly.
    sizes, advantages = [2, 5, 1], [1., -1., 1.]
    parameter = torch.tensor(.01, requires_grad=True)
    loss = sum(clipped_surrogate(parameter.expand(n), torch.zeros(n), a, torch.ones(n))[0]
               for n, a in zip(sizes, advantages)) / sum(sizes)
    expected = torch.autograd.grad(loss, parameter)[0]
    grads = []
    for rank in range(2):
        p = torch.tensor(.01, requires_grad=True)
        for step in range(2):
            index = step * 2 + rank
            if index >= len(sizes):
                continue
            n = sizes[index]
            part, _ = clipped_surrogate(p.expand(n), torch.zeros(n), advantages[index], torch.ones(n))
            (part * (2 * 2 / sum(sizes)) / 2).backward()
        grads.append(p.grad)
    assert (sum(grads) / 2).item() == pytest.approx(expected.item())


def test_optimizer_resume_matches_continuous_grpo(tmp_path):
    torch = pytest.importorskip('torch')
    from simplevla.rl.loss import clipped_surrogate
    torch.manual_seed(7)
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    features = torch.tensor([[1., 2.], [-1., 1.]])
    def update(net, opt):
        logprobs = net(features).log_softmax(-1)[:, 0]
        loss, _ = clipped_surrogate(logprobs, logprobs.detach(), torch.tensor([1., -1.]), torch.ones(2))
        opt.zero_grad(); loss.backward(); opt.step()
    update(model, optimizer)
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, tmp_path / 'resume.pt')
    update(model, optimizer)
    restored = torch.nn.Linear(2, 3)
    other = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    checkpoint = torch.load(tmp_path / 'resume.pt', weights_only=True)
    restored.load_state_dict(checkpoint['model']); other.load_state_dict(checkpoint['optimizer'])
    update(restored, other)
    for actual, expected in zip(restored.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('stage', [2, 3])
def test_exact_resume_check_detects_changed_master_weight(tmp_path, stage):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from simplevla.rl.acceptance import verify_optimizer
    state = {'optimizer_state_dict': {'state': {0: {'step': torch.tensor(1.),
             'exp_avg': torch.tensor([.1, .2]), 'exp_avg_sq': torch.tensor([.01, .04])}},
             'param_groups': [{'lr': 1e-6, 'params': [0]}]},
             'fp32_flat_groups': [torch.tensor([1., 2.])]}
    master_key = 'fp32_flat_groups'
    if stage == 2:
        state['base_optimizer_state'] = state.pop('optimizer_state_dict')
        master_key = 'single_partition_of_fp32_groups'
        state[master_key] = state.pop('fp32_flat_groups')
    root = tmp_path / 'resume' / 'update-000001'
    root.mkdir(parents=True)
    (root.parent / 'latest').write_text(root.name)
    torch.save({'optimizer_state_dict': state}, root / 'bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt')
    engine = SimpleNamespace(optimizer=SimpleNamespace(state_dict=lambda: state))
    assert verify_optimizer(engine, tmp_path, 0)['exactly_equal']
    state[master_key][0][1] += 1
    with pytest.raises(ValueError, match='fp32_master_weights'):
        verify_optimizer(engine, tmp_path, 0)


@pytest.mark.parametrize('stage', [2, 3])
def test_zero_stage_without_offload(stage):
    from simplevla.rl.update import ds_config, parameter_storage
    import torch
    config = ds_config(dict(max_grad_norm=1, zero_stage=stage, micro_batch_per_gpu=4), 8)
    zero = config['zero_optimization']
    assert zero['stage'] == stage
    assert 'offload_optimizer' not in zero and 'offload_param' not in zero
    assert ('stage3_gather_16bit_weights_on_model_save' in zero) == (stage == 3)
    parameter = torch.nn.Parameter(torch.tensor([[1., 2.]]))
    if stage == 3:
        parameter.ds_tensor = torch.tensor([3.])
    assert parameter_storage(parameter).tolist() == ([3.] if stage == 3 else [1., 2.])
    assert not parameter_storage(parameter).requires_grad
    with pytest.raises(ValueError, match='zero_stage'):
        ds_config(dict(max_grad_norm=1, zero_stage=0), 8)
