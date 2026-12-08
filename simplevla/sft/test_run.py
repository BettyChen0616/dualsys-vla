"""Keep training protocol, epoch evaluator and resume settings aligned."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from simplevla.sft import run


@pytest.mark.parametrize("version,profile,turns,long_steps", [
    (1, None, 30, None), (3, None, 30, None), (4, "h1", 20, 600),
])
def test_epoch_handoff_and_legacy_resume_settings(tmp_path, monkeypatch, version, profile, turns, long_steps):
    monkeypatch.setenv("DUALSYS_CKPT_ROOT", str(tmp_path / "weights"))
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": {"hidden_size": 2560, "num_hidden_layers": 32}}))
    data, validation = tmp_path / "train.jsonl", tmp_path / "validation.tsv"
    data.write_text("fixture"); validation.write_text("fixture")
    monkeypatch.setattr(run, "load_training_rows", lambda *_: [{"harness_version": 1, "context": {}}])
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setattr(run, "train_epoch", lambda *_: {"epoch": 1, "step": 1, "checkpoint": str(checkpoint)})
    commands = []
    service_commands = []

    def start(command, **kwargs):
        service_commands.append(command)
        kwargs["stdout"].write("Services ready.\n")
        kwargs["stdout"].flush()
        return Mock(poll=lambda: None)

    def evaluate(command, **kwargs):
        commands.append(command)
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({
            "planned": 160, "valid": 160, "successes": 1, "success_rate": 1 / 160}))

    monkeypatch.setattr(run.subprocess, "Popen", start)
    monkeypatch.setattr(run.subprocess, "run", evaluate)
    out = tmp_path / "run"
    argv = ["--data", str(data), "--validation", str(validation), "--base-model", str(base),
            "--out", str(out), "--train-python", sys.executable, "--epochs", "1",
            "--harness-version", str(version)]
    if profile:
        argv += ["--behavior-profile", profile, "--deepspeed-config",
                 str(Path(run.__file__).with_name("configs") / "ds_z3.json"),
                 "--sam-checkpoint", str(tmp_path / "sam3.pt")]
    run.main(argv)
    saved = json.loads((out / "sft_run.json").read_text())
    assert Path(saved["checkpoint_dir"]).parent == tmp_path / "weights" / "sft"
    command = commands[0]
    assert command[command.index("--max-turns") + 1] == str(turns)
    assert "--external-limits" not in command
    if profile:
        assert saved["behavior_profile"] == profile
        assert saved["deepspeed_config"].endswith("configs/ds_z3.json")
        service = service_commands[0]
        assert service[service.index("--sam-checkpoint") + 1] == str(tmp_path / "sam3.pt")
        assert command[command.index("--behavior-profile") + 1] == profile
        assert command[command.index("--long-max-steps") + 1] == str(long_steps)
    else:
        assert "behavior_profile" not in saved and "deepspeed_config" not in saved
        assert "sam_checkpoint" not in saved
        assert "eval_max_turns" not in saved and "eval_long_max_steps" not in saved
        assert "--behavior-profile" not in command and "--long-max-steps" not in command
    if version == 1:
        assert "harness_version" not in saved
    assert json.loads((out / "best_checkpoint.json").read_text())["checkpoint"] == str(checkpoint)


def test_profile_cannot_silently_select_legacy_evaluator(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        run.main(["--data", str(tmp_path / "train"), "--out", str(tmp_path / "run"),
                  "--harness-version", "3", "--behavior-profile", "h1", "--dry-run"])
    assert exc.value.code == 2
    assert "requires --harness-version 4" in capsys.readouterr().err
