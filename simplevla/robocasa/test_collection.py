"""Regression checks for split leakage, replay accounting and physical receipts."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from simplevla.robocasa.configuration import ROOT, load, validate, cells
from simplevla.robocasa.collect import Collection
from simplevla.robocasa.planner import tool_schemas
from simplevla.robocasa.runtime import Runtime
from simplevla.harness_v4.feedback import receipt
from simplevla.robocasa.quality import check
from simplevla.robocasa.prompts import task_prompt, system_prompt, RoboCasaMemory


def test_target50_split_and_seed_identity():
    config = load(ROOT / "configs/robocasa/collection.json")
    validate(config)
    assert len({(c["task_name"], c["seed"]) for c in cells(config)}) == 500
    assert all(c["seed"] >= 11 for c in cells(config))
    assert {s["function"]["name"] for s in tool_schemas()} == {"sam", "move_to", "vla", "stop"}
    assert "WORLD" in next(s["function"]["description"] for s in tool_schemas() if s["function"]["name"] == "move_to")


def test_task_prompts_cover_current_task_without_cross_task_memory():
    config = load(ROOT / "configs/robocasa/collection.json")
    guidance = load(ROOT / "configs/robocasa/task_guidance.json")
    assert set(guidance) == {c["task_name"] for c in cells(config)}
    text = system_prompt("OpenDrawer", 100, 1800)
    assert task_prompt("OpenDrawer") in text and "1800" in text
    assert guidance["PrepareCoffee"] not in text
    assert "WORLD" in text and "full live task" in text


def test_mobile_base_observation_is_visible_but_ground_truth_is_not():
    m = RoboCasaMemory("h1")
    m.observe({"observation_id": 0, "frame": "world", "eef_xyz_m": [1., 1., 1.],
               "base_xyz_m": [1., 2., 0.], "vla_history_reseed_required": True,
               "env_success": True}, {"front": Path("image.jpg")})
    context, _ = m.context("Open the drawer")
    assert context["coordinate_frame"] == "world"
    assert context["current_observation"]["base_xyz_m"] == [1., 2., 0.]
    assert "env_success" not in json.dumps(context)


def test_successful_replay_can_omit_decision(tmp_path):
    result = {"valid": True, "success_at_stop": True, "reason": "stop", "turns": 1}
    (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "image.jpg").write_bytes(b"image")
    (tmp_path / "trajectory.jsonl").write_text(json.dumps({"tool": "stop", "arguments": {}, "decision": "", "images": [{"path": "image.jpg"}]}) + "\n")
    for name in ["control_states.jsonl", "episode.mp4", "config.json", "system.txt"]:
        (tmp_path / name).write_text("artifact")
    assert check(tmp_path)[0]
    result["success_at_stop"] = False
    (tmp_path / "result.json").write_text(json.dumps(result))
    assert not check(tmp_path)[0]


def test_world_receipt_and_rldx_chunk_budget():
    obs = {"observation_id": 0, "frame": "world", "eef_xyz_m": [1., 2., 1.], "gripper_opening_m": .08}
    after = {**obs, "observation_id": 8}
    result = receipt("turn-0", "vla", {"duration_s": .25}, obs, after,
                     {"status": "completed", "code": "requested_steps_executed", "data": {"requested_steps": 8}}, 20.)
    assert result["execution"]["requested_steps"] == 8
    assert result["robot_state"]["frame"] == "world"
    original = receipt("turn-0", "vla", {"duration_s": .25}, {**obs, "frame": "table"}, {**after, "frame": "table"},
                       {"status": "completed", "code": "requested_steps_executed", "data": {}}, 20.)
    assert original["execution"]["requested_steps"] == 5


def test_open_executes_after_already_reached_target():
    r = Runtime.__new__(Runtime)
    r.steps = 0
    r.env = SimpleNamespace(eef_pos=np.asarray([0., 0., 1.]))
    order = []
    def move(*args, **kwargs):
        order.append("move")
        assert kwargs["gripper"] == "hold"
        return SimpleNamespace(data={"ok": True})
    def grip(command, steps):
        order.append("open")
        assert command == -1.
        r.steps += steps
    r.primitives = SimpleNamespace(move_to=move, set_gripper=grip)
    result = r.move_to(0., 0., 1., "open")
    assert order == ["move", "open"]
    assert result["data"]["gripper_phase_steps"] == 8
    assert result["status"] == "completed"


def test_failed_approach_never_releases():
    r = Runtime.__new__(Runtime)
    r.steps = 0
    r.env = SimpleNamespace(eef_pos=np.asarray([0., 0., 1.]))
    r.primitives = SimpleNamespace(move_to=Mock(return_value=SimpleNamespace(data={"ok": False})), set_gripper=Mock())
    assert r.move_to(.1, 0., 1., "open")["status"] == "partial"
    r.primitives.set_gripper.assert_not_called()


def test_whole_body_vla_invalidates_arm_calibration_not_policy_history():
    r = Runtime.__new__(Runtime)
    r.steps, r.task, r.hz = 0, "Open the drawer", 20.
    r.env = SimpleNamespace(gripper_qpos=np.array([.04, -.04]))
    r.primitives = SimpleNamespace(_vla_desync=False, _pos_jac=np.eye(3), _fwd_offset=0.3,
                                    _rldx=SimpleNamespace(run=Mock(return_value={"chunks": 1})))
    r.vla("current intent", .4)
    assert r.primitives._pos_jac is None and r.primitives._fwd_offset is None
    assert r.primitives._vla_desync is False
    assert r.primitives._rldx.run.call_args.kwargs["force_reset"] is False


def test_pilot_attempt_counts_towards_four_attempt_cap(tmp_path):
    host = {"run": str(tmp_path / "formal"), "assets": "unused", "hf_cache": "unused"}
    config = load(ROOT / "configs/robocasa/collection.json")
    pilot = Path(host["run"] + "-pilot")
    pilot.mkdir()
    cell = next(iter(cells(config)))
    rows = []
    for attempt in range(1, 5):
        identity = f"{cell['key']}/attempt-{attempt}"
        rows.extend([{"event": "start", "identity": identity, "cell": cell["key"], "folder": "unused"},
                     {"event": "done", "identity": identity, "cell": cell["key"], "accepted": False, "valid": True}])
    (pilot / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    collector = Collection(host, config)
    assert collector.counts[cell["key"]] == 4
    assert not collector.needed(cell)
    restored = Collection(host, config)
    assert restored.counts[cell["key"]] == 4


def test_valid_unsuccessful_pilot_does_not_erase_infrastructure_attempt(tmp_path):
    host = {"run": str(tmp_path / "formal"), "assets": "unused", "hf_cache": "unused"}
    config = load(ROOT / "configs/robocasa/collection.json")
    pilot = Collection(host, config, pilot=True)
    cell = pilot.all_cells[0]
    for attempt, valid in [(1, False), (2, True)]:
        identity = f"{cell['key']}/attempt-{attempt}"
        pilot.record({"event": "start", "identity": identity, "cell": cell["key"], "folder": "unused"})
        pilot.record({"event": "done", "identity": identity, "cell": cell["key"], "accepted": False,
                      "valid": valid, "steps": 20 if valid else 0, "protocol_errors": 0})
    assert not pilot.needed(cell)
    formal = Collection(host, config)
    assert formal.needed(cell) and formal.counts[cell["key"]] == 2
    assert cell["key"] not in formal.accepted
