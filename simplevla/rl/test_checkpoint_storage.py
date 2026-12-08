"""Checkpoint handover must keep the previous resume point until export commits."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from simplevla.eval.contract import write_json, read_result
from simplevla.rl import train as training
from simplevla.storage import checkpoint_directory


@pytest.mark.parametrize('fail_second', [False, True])
def test_two_update_handover_outside_log_directory(tmp_path, monkeypatch, fail_second):
    weights = tmp_path / 'weights'
    monkeypatch.setenv('DUALSYS_CKPT_ROOT', str(weights))
    out = tmp_path / 'logs' / 'run'
    manifest = tmp_path / 'cells.tsv'
    manifest.write_text('benchmark\tsuite\ttask_id\tinit_id\tseed\tinit_sha256\n'
                        + 'libero\tlibero_spatial\t0\t0\t0\t' + 'a' * 64 + '\n')
    base = tmp_path / 'sft-base'
    base.mkdir()
    (base / 'pytorch_model.bin').write_bytes(b'base weights')
    cfg = dict(validation_hashes=[], train_gpus='0,1', plan_gpu='0', sam_gpu='1', pi_gpu='1',
               render_gpus='0,1', checkpoint=str(base), policy_version='base', sampling_seed=42,
               train_python='fixture-python', samples_per_group=8,
               training=dict(updates=2, optimizer_retention='latest', model_retention='latest'))
    checked, commands = [], []
    def disk_usage(path):
        checked.append(Path(path))
        return SimpleNamespace(free=200 * 2**30)
    monkeypatch.setattr(training.shutil, 'disk_usage', disk_usage)
    monkeypatch.setattr(training, 'collect_training_groups', lambda *_: [])
    monkeypatch.setattr(training, 'flatten_groups', lambda *_: [dict(fixture=True)])
    monkeypatch.setattr(training, 'stop_owned', lambda *_: None)
    checkpoint_dir = checkpoint_directory(out, 'rl')
    first, second = [checkpoint_dir / f'checkpoint-{i:06d}' for i in (1, 2)]

    class Process:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.destination = Path(command[command.index('--out') + 1])
        def wait(self):
            index = len(commands)
            if index == 2:
                assert (first / 'resume' / 'optimizer.pt').is_file()
                assert (first / 'pytorch_model.bin').is_file()
                assert commands[-1][-2:] == ['--resume', str(first)]
                if fail_second:
                    return 1
            (self.destination / 'resume').mkdir(parents=True)
            (self.destination / 'resume' / 'optimizer.pt').write_bytes(b'optimizer')
            (self.destination / 'pytorch_model.bin').write_bytes(b'weights')
            write_json(self.destination / 'update.json', dict(next_update=index + 1, policy_version=f'u{index}'))
            return 0

    monkeypatch.setattr(training.subprocess, 'Popen', Process)
    prune = training.prune_previous_checkpoint
    def checked_prune(previous, exported, owned, settings):
        # The durable state must point at the replacement before any deletion.
        assert read_result(out / 'state.json')['checkpoint'] == str(exported)
        assert (exported / 'resume' / 'optimizer.pt').is_file()
        prune(previous, exported, owned, settings)
    monkeypatch.setattr(training, 'prune_previous_checkpoint', checked_prune)
    if fail_second:
        with pytest.raises(subprocess.CalledProcessError):
            training.train(deepcopy(cfg), manifest, out)
        assert (first / 'resume' / 'optimizer.pt').is_file()
        assert (first / 'pytorch_model.bin').is_file()
        assert read_result(out / 'state.json')['checkpoint'] == str(first)
    else:
        training.train(deepcopy(cfg), manifest, out)
        assert not (first / 'resume').exists()
        assert not (first / 'pytorch_model.bin').exists()
        assert (first / 'update.json').is_file()
        assert (second / 'resume' / 'optimizer.pt').is_file()
        training.train(deepcopy(cfg), manifest, out)  # already complete; no extra update
        assert len(commands) == 2
    assert all(path == checkpoint_dir for path in checked)
    assert read_result(out / 'config.json')['checkpoint_dir'] == str(checkpoint_dir)
    assert not list(out.rglob('pytorch_model.bin'))
    assert (base / 'pytorch_model.bin').read_bytes() == b'base weights'
    assert (out / 'update-000001' / 'batch.jsonl').is_file()


def test_retention_ignores_foreign_checkpoint_and_rejects_symlink_state(tmp_path):
    owned = tmp_path / 'owned'
    owned.mkdir()
    foreign = tmp_path / 'foreign' / 'checkpoint-000001'
    (foreign / 'resume').mkdir(parents=True)
    (foreign / 'resume' / 'optimizer.pt').write_bytes(b'foreign optimizer')
    (foreign / 'pytorch_model.bin').write_bytes(b'foreign weights')
    settings = dict(optimizer_retention='latest', model_retention='latest')
    training.prune_previous_checkpoint(str(foreign), owned / 'checkpoint-000002', owned, settings)
    assert (foreign / 'resume' / 'optimizer.pt').is_file()
    older = owned / 'checkpoint-000001'
    older.mkdir()
    (older / 'resume').symlink_to(foreign / 'resume', target_is_directory=True)
    with pytest.raises(ValueError, match='symlinked optimizer'):
        training.prune_previous_checkpoint(str(older), owned / 'checkpoint-000002', owned, settings)
    assert (foreign / 'resume' / 'optimizer.pt').is_file()


def test_same_run_name_in_different_log_directories_cannot_share_weights(tmp_path, monkeypatch):
    monkeypatch.setenv('DUALSYS_CKPT_ROOT', str(tmp_path / 'weights'))
    one = checkpoint_directory(tmp_path / 'logs1' / 'run', 'rl')
    two = checkpoint_directory(tmp_path / 'logs2' / 'run', 'rl')
    assert one != two
    assert one.parent == two.parent == tmp_path / 'weights' / 'rl'
    alias = tmp_path / 'alias'
    (tmp_path / 'logs1').mkdir()
    alias.symlink_to(tmp_path / 'logs1', target_is_directory=True)
    assert checkpoint_directory(alias / 'run', 'rl') == one
