import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simplevla.rl.curve import emit_committed, update_metrics
from simplevla.rl.metrics import Metrics


def fixture_run(tmp_path, steps=2):
    checkpoints = tmp_path / 'weights'
    checkpoints.mkdir()
    (tmp_path / 'config.json').write_text(json.dumps({'checkpoint_dir': str(checkpoints)}))
    for index in range(1, steps + 1):
        folder = tmp_path / f'update-{index:06d}'
        folder.mkdir()
        (folder / 'rollout_summary.json').write_text(json.dumps(dict(
            episodes=32, fixed_episode_budget=32, successes=12, groups=4,
            kept_groups=2, categories={'incomplete': 0})))
        checkpoint = checkpoints / f'checkpoint-{index:06d}'
        checkpoint.mkdir()
        (checkpoint / 'update.json').write_text(json.dumps(dict(
            update_index=index, next_update=index + 1, optimizer_steps=1,
            accumulation=3, loss=.25 * index, gradient_norm=.2, elapsed_seconds=15,
            training_seconds=10, response_tokens=100, clip_fraction=.01)))
        history = [dict(micro_step=0, **{'rollout/success_rate': .75}),
                   dict(micro_step=1, **{'train/loss': 9, 'system/elapsed_seconds': 4}),
                   dict(micro_step=3, **{'train/loss': 7, 'system/elapsed_seconds': 12,
                                        'system/last_micro_step_seconds': 3})]
        (checkpoint / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in history))
    (tmp_path / 'state.json').write_text(json.dumps({'completed_update': 1}))
    output = tmp_path / 'curve'
    output.mkdir()
    return output


def test_final_loss_and_full_batch_reward(tmp_path):
    fixture_run(tmp_path)
    row = update_metrics(tmp_path, 1)
    assert row['train/loss'] == .25  # final token-weighted summary, not micro-loss mean
    assert row['reward/mean'] == 12 / 32
    assert row['reward/filtered_mean'] == .75
    assert row['system/checkpoint_seconds'] == 3
    assert row['train/optimizer_steps'] == row['rl_step'] == 1
    assert 'micro_step' not in row
    assert 'system/last_micro_step_seconds' not in row


def test_committed_steps_only_and_no_duplicate_polling(tmp_path):
    output = fixture_run(tmp_path)
    calls = []
    tracker = SimpleNamespace(log=lambda values, step: calls.append((step, values)))
    last = emit_committed(tmp_path, tracker, output, 0)
    assert [step for step, _ in calls] == [1]
    assert emit_committed(tmp_path, tracker, output, last) == 1
    assert len(calls) == 1
    (tmp_path / 'state.json').write_text(json.dumps({'completed_update': 2}))
    assert emit_committed(tmp_path, tracker, output, last) == 2
    assert [step for step, _ in calls] == [1, 2]
    assert calls[1][1]['train/optimizer_steps'] == 2


def test_backfill_all_steps_without_retained_model_files(tmp_path):
    output = fixture_run(tmp_path, steps=3)
    (tmp_path / 'state.json').write_text(json.dumps({'completed_update': 3}))
    calls = []
    tracker = SimpleNamespace(log=lambda values, step: calls.append(step))
    assert emit_committed(tmp_path, tracker, output, 0) == 3
    assert calls == [1, 2, 3]
    assert len(list(output.glob('step-*.json'))) == 3


def test_failed_upload_is_retried_without_advancing(tmp_path):
    output = fixture_run(tmp_path)
    def fail(*args, **kwargs):
        raise RuntimeError('offline')
    with pytest.raises(RuntimeError, match='offline'):
        emit_committed(tmp_path, SimpleNamespace(log=fail), output, 0)
    assert not list(output.glob('step-*.json'))
    calls = []
    emit_committed(tmp_path, SimpleNamespace(log=lambda values, step: calls.append(step)), output, 0)
    assert calls == [1]


@pytest.mark.parametrize('mutation,match', [('incomplete', 'incomplete'), ('nan', 'nonfinite'), ('skipped', 'successful')])
def test_invalid_summary_rejected(tmp_path, mutation, match):
    fixture_run(tmp_path)
    if mutation == 'incomplete':
        p = tmp_path / 'update-000001/rollout_summary.json'
        data = json.loads(p.read_text()); data['episodes'] -= 1
    else:
        p = tmp_path / 'weights/checkpoint-000001/update.json'
        data = json.loads(p.read_text())
        data['loss' if mutation == 'nan' else 'optimizer_steps'] = float('nan') if mutation == 'nan' else 0
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        update_metrics(tmp_path, 1)


def test_worker_keeps_local_metrics_without_cloud_run(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'swanlab', None)
    (tmp_path / 'swanlab_curve.json').write_text('{}')
    output = tmp_path / 'checkpoint-000003'
    recorder = Metrics({'swanlab': {'enabled': True}}, output)
    assert recorder.run is None
    recorder.log({'micro_step': 5, 'train/loss': .1})
    recorder.finish({'update_index': 3})
    assert json.loads((output / 'metrics.jsonl').read_text())['micro_step'] == 5
    assert (output / 'metrics_destination.json').is_file()


@pytest.mark.parametrize('once', [False, True])
def test_reporter_finishes_and_only_follow_registers_cloud_owner(tmp_path, monkeypatch, once):
    import sys
    from simplevla.rl.curve import follow
    fixture_run(tmp_path, steps=1)
    config = json.loads((tmp_path / 'config.json').read_text())
    config.update(training={'updates': 1}, samples_per_group=8, parallel=32,
                  train_gpus='2,3', manifest_sha256='fixed', swanlab={'enabled': True, 'mode': 'offline'})
    (tmp_path / 'config.json').write_text(json.dumps(config))
    points, finished = [], []
    tracker = SimpleNamespace(mode='offline', id='test', dir=str(tmp_path / 'logs'),
                              log=lambda values, step: points.append(step),
                              finish=lambda state: finished.append(state))
    monkeypatch.setitem(sys.modules, 'swanlab', SimpleNamespace(
        init=lambda **kwargs: tracker, Settings=lambda **kwargs: kwargs))
    follow(tmp_path, once=once)
    assert points == [1]
    assert finished == ['success']
    registration = Path(config['checkpoint_dir']) / 'swanlab_curve.json'
    assert registration.exists() == (not once)
    assert json.loads((tmp_path / 'swanlab_curve/status.json').read_text())['last_logged_step'] == 1
