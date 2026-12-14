"""Boundary retention, interrupted-save safety and local evaluation coverage."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from .continuation.checkpoint import publish
from .periodic import archive_export, export_due, rotate_recovery


def checkpoint(root, step, export=False, omit=None):
    pending = root / f'.pending_step_{step}'
    actor = pending / 'actor'
    actor.mkdir(parents=True)
    for kind in ('model', 'optim', 'extra_state'):
        for rank in range(4):
            name = f'{kind}_world_size_4_rank_{rank}.pt'
            if name != omit: (actor / name).write_bytes(b'checkpoint-data')
    for name in ('data.pt','driver_rng.pt','metrics.json'):
        (pending / name).write_bytes(b'{}')
    hf = actor / 'huggingface'
    hf.mkdir()
    (hf / 'config.json').write_text('{}')
    if export:
        header = json.dumps({'weight':{'dtype':'BF16','shape':[1],'data_offsets':[0,2]}}).encode()
        (hf / 'model.safetensors').write_bytes(len(header).to_bytes(8,'little') + header + b'\0\0')
    final = root / f'global_step_{step}'
    publish(pending, final, dict(outer_step=step, optimizer_steps=step*3, world_size=4), require_export=export)
    return final


def test_latest_state_rotates_but_five_step_weights_survive(tmp_path):
    first = checkpoint(tmp_path, 5, True)
    archive = archive_export(first)
    expected = (archive / 'actor/huggingface/model.safetensors').read_bytes()
    sixth = checkpoint(tmp_path, 6)
    rotate_recovery(tmp_path, sixth)
    assert not first.exists()
    assert (sixth / 'actor/optim_world_size_4_rank_3.pt').exists()
    assert (archive / 'actor/huggingface/model.safetensors').read_bytes() == expected
    pointer = json.loads((tmp_path / 'inference_model.json').read_text())
    assert pointer['step'] == 5 and Path(pointer['path']).exists()
    assert (tmp_path / 'latest_checkpointed_iteration.txt').read_text() == '6'


def test_partial_save_never_replaces_recovery_pointer(tmp_path):
    checkpoint(tmp_path, 4)
    with pytest.raises(RuntimeError, match='Missing native'):
        checkpoint(tmp_path, 5, True, omit='optim_world_size_4_rank_3.pt')
    assert (tmp_path / 'latest_checkpointed_iteration.txt').read_text() == '4'
    assert not (tmp_path / 'global_step_5').exists()


def test_metadata_only_hf_directory_rotates_without_export(tmp_path):
    first = checkpoint(tmp_path, 1)
    second = checkpoint(tmp_path, 2, True)
    archive = archive_export(second)
    rotate_recovery(tmp_path, second)
    assert not first.exists()
    assert (second / 'actor/optim_world_size_4_rank_3.pt').exists()
    assert not (tmp_path / 'inference/step-000001').exists()
    pointer = json.loads((tmp_path / 'inference_model.json').read_text())
    assert pointer['step'] == 2
    assert Path(pointer['path']) == archive / 'actor/huggingface'


def test_no_boundary_evaluation_skip_on_incomplete_status(tmp_path):
    from .host_trainer import HostTrainer
    status = tmp_path / 'evaluations/step-000005/status.json'
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({'stage':'completed','valid':159}))
    called = []
    obj = SimpleNamespace(global_steps=5, total_training_steps=10, latest_only=False,
        config=SimpleNamespace(simplevla=SimpleNamespace(run_dir=str(tmp_path),evaluation_steps=[5,10],evaluation_expected=160)),
        _evaluate_boundary=lambda folder: called.append(folder))
    with patch('simplevla.rl_verl.host_trainer.archive_export', return_value=tmp_path):
        HostTrainer._finish_boundary(obj, tmp_path)
        status.write_text(json.dumps({'stage':'completed','valid':160}))
        HostTrainer._finish_boundary(obj, tmp_path)
    assert called == [tmp_path]


def test_horizon_and_evaluation_are_distinct():
    assert [s for s in range(1,13) if export_due(s,12)] == [5,10,12]
    from .configuration import build, HOST
    if not HOST: pytest.skip('host-only policy')
    c = build('periodic-contract', total_steps=12)
    assert c.trainer.save_freq == 1
    assert list(c.simplevla.evaluation_steps) == [5,10]
    assert list(c.simplevla.evaluation_datasets) == ['libero160']
    assert c.simplevla.evaluation_expected == 160
    assert list(c.trainer.logger) == ['console']
    formal=build('formal-logging-contract',total_steps=30)
    assert list(formal.trainer.logger) == ['console','swanlab']
    assert formal.trainer.project_name == 'simplevla-rl-verl'


def test_local_plan_does_not_load_pro(tmp_path):
    from omegaconf import OmegaConf
    from .configuration import build, HOST
    from .host_evaluation import prepare
    if not HOST: pytest.skip('host-only plan')
    c = build('periodic-plan', total_steps=10)
    run = tmp_path / 'runs/periodic-plan'
    run.mkdir(parents=True)
    (run / 'resolved_config.json').write_text(json.dumps(OmegaConf.to_container(c,resolve=True)))
    with patch.dict('simplevla.rl_verl.host_evaluation.HOST', storage=str(tmp_path)):
        _, plan, cells = prepare('periodic-plan', 5)
    assert list(cells) == ['libero160'] and len(cells['libero160']) == 160
    assert sum(d['expected'] for d in plan['datasets']) == 160
    assert 'initial_state_bank_sha256' not in plan


def test_a800_retains_only_latest_recovery_and_final_export(tmp_path):
    first = checkpoint(tmp_path, 5, True)
    sixth = checkpoint(tmp_path, 6)
    rotate_recovery(tmp_path, sixth, retain_exports=False)
    assert not first.exists() and not (tmp_path / 'inference_model.json').exists()
    last = checkpoint(tmp_path, 30, True)
    rotate_recovery(tmp_path, last, retain_exports=False)
    assert list(tmp_path.glob('global_step_*')) == [last]
    assert not (tmp_path / 'inference').exists()
    assert (last / 'actor/optim_world_size_4_rank_0.pt').exists()
    assert json.loads((tmp_path / 'inference_model.json').read_text())['step'] == 30


def test_a800_final_eval_needs_both_datasets_on_resume(tmp_path):
    from .host_trainer import HostTrainer
    from omegaconf import OmegaConf
    status = tmp_path / 'evaluations/step-000030/status.json'
    status.parent.mkdir(parents=True)
    called = []
    s = dict(run_dir=str(tmp_path), evaluation_steps=[5,10,15,20,25,30],
             evaluation_expected=160, final_evaluation_expected=960)
    obj = SimpleNamespace(global_steps=30, total_training_steps=30, latest_only=True,
        config=OmegaConf.create(dict(simplevla=s)), _evaluate_boundary=called.append)
    folder = checkpoint(tmp_path, 30, True)
    (tmp_path / 'inference_model.json').unlink()
    for count in [160, 959, 960]:
        status.write_text(json.dumps(dict(stage='completed', valid=count)))
        HostTrainer._finish_boundary(obj, folder)
    assert called == [folder, folder]
    assert json.loads((tmp_path / 'inference_model.json').read_text())['step'] == 30


@pytest.mark.parametrize('round2', [False, True])
def test_a800_periodic_and_final_plan(tmp_path, round2):
    from .configuration import PATHS
    if not PATHS:
        pytest.skip('A800 path configuration only')
    with patch.dict(PATHS, experiment='a800-2b-round2-gpu0123' if round2 else None):
        _check_a800_plan(tmp_path, round2)


def _check_a800_plan(tmp_path, round2):
    from omegaconf import OmegaConf
    from .configuration import PATHS, build
    from .host_evaluation import prepare
    if not PATHS:
        pytest.skip('A800 path configuration only')
    for total, expected in [(30, [5,10,15,20,25,30]), (12, [5,10,12])]:
        name = f'a800-plan-{total}'
        c = build(name, total_steps=total)
        assert list(c.simplevla.evaluation_steps) == expected
        assert c.trainer.save_freq == 1 and c.simplevla.checkpoint_policy == 'async_raw_each_step_latest_only'
        assert c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 4
        assert c.actor_rollout_ref.rollout.gpu_memory_utilization == .35
        run = tmp_path / 'runs' / name
        run.mkdir(parents=True)
        (run/'resolved_config.json').write_text(json.dumps(OmegaConf.to_container(c,resolve=True)))
        with patch.dict('simplevla.rl_verl.host_evaluation.PATHS', storage=str(tmp_path)):
            bank = tmp_path / 'data/captain-pro800'
            bank.mkdir(parents=True, exist_ok=True)
            (bank / 'contract.json').write_text('{}')
            for step in expected[:-1]:
                _, plan, cells = prepare(name, step)
                assert {k:len(v) for k,v in cells.items()} == ({'libero160':160,'pro800':800} if round2 else {'libero160':160})
                assert ('initial_state_bank_sha256' in plan) == round2
                if round2:
                    assert plan['parallel'] == 32 and plan['gpus'] == [0,1,2,3]
                    assert plan['pi_gpu'] == plan['sam_gpu'] == '1'
                    assert plan['plan_gpu'] == '0' and plan['render_gpus'] == '2,3'
                    assert (c.simplevla.pi_gpu,c.simplevla.sam_gpu) == (0,1)
                    assert c.simplevla.evaluation_expected == 960
                    assert c.actor_rollout_ref.rollout.tensor_model_parallel_size == 4
            _, plan, cells = prepare(name, total)
            assert {name:len(v) for name,v in cells.items()} == {'libero160':160, 'pro800':800}
            assert plan['source_checkpoint'].endswith(f'/global_step_{total}')
            assert not plan['retained_inference_only']
            with pytest.raises(ValueError, match='Unexpected evaluation'):
                prepare(name, 1)


def test_a800_background_commit_precedes_the_next_update(tmp_path):
    import threading
    from omegaconf import OmegaConf
    from .host_trainer import HostTrainer
    from .trainer_adapter import H1Trainer

    root, run = tmp_path/'ckpt', tmp_path/'run'
    root.mkdir()
    previous = checkpoint(root, 1)
    (run/'acceptance').mkdir(parents=True)
    (run/'acceptance/gates.json').write_text(json.dumps(dict(source_fingerprint='test')))
    started, release = threading.Event(), threading.Event()
    def wait(folder, step):
        started.set()
        assert release.wait(timeout=5)
    def snapshot(folder, step):
        Path(folder).mkdir()
        for rank in range(4):
            for kind in ('model', 'optim', 'extra_state'):
                (Path(folder)/f'{kind}_world_size_4_rank_{rank}.pt').write_bytes(b'test')
    tr = HostTrainer.__new__(HostTrainer)
    tr.config = OmegaConf.create(dict(trainer=dict(default_local_dir=str(root)),
        simplevla=dict(run_dir=str(run), inference_save_freq=5, checkpoint_estimated_bytes=100,
                       checkpoint_policy='async_raw_each_step_latest_only')))
    tr.actor_rollout_wg = SimpleNamespace(stage_native_checkpoint=snapshot)
    tr.train_dataloader = SimpleNamespace(state_dict=lambda: {'cursor':64})
    tr.global_steps, tr.optimizer_steps, tr.total_training_steps = 2, 20, 30
    tr.staged_metrics = dict(step=2, data={})
    module = 'simplevla.rl_verl.host_trainer.'
    with patch(module+'source_fingerprint', return_value='test'), patch(module+'space'), \
         patch(module+'wait_for_snapshots', side_effect=wait), patch.object(H1Trainer, '_after_rollout'):
        try:
            tr._save_checkpoint()
            # The driver is free for rollout while the old checkpoint is still durable.
            assert started.wait(timeout=2)
            assert previous.exists() and not tr._checkpoint_future.done()
            assert (root/'latest_checkpointed_iteration.txt').read_text() == '1'
            release.set()
            tr._after_rollout()
            assert not previous.exists() and tr._checkpoint_future is None
            assert (root/'latest_checkpointed_iteration.txt').read_text() == '2'
            assert (root/'global_step_2/data.pt').is_file()
        finally:
            release.set()
            if hasattr(tr, '_checkpoint_executor'):
                tr._checkpoint_executor.shutdown(wait=True)
