"""Behavioral parity with H1, including wire format, memory and budget boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from simplevla.harness import protocol as old_protocol
from simplevla.harness.rollout import run_episode
from simplevla.harness_v4 import protocol
from simplevla.harness_v4.agent import Agent
from simplevla.harness_v4.planner import Planner
from simplevla.harness_v4.runtime import Runtime
from simplevla.harness_v4.rollout import parse_args
from simplevla.eval.run_jobs import add_run_options, validate_run_options
from x_harness.harness.vlm import VLMResponse
from x_harness.core.errors import ProgramError


def response(text, tool, arguments):
    return json.dumps({"decision": text, "tool": tool, "arguments_json": json.dumps(arguments)})


class FakeRuntime(Runtime):
    """Run the real H1 movement and VLA methods against a deterministic actuator."""
    def __init__(self, limit=400):
        self.profile, self.harness_version = "h1", 1
        self.task, self.max_steps, self.hz = "put apple inside basket", limit, 20
        self.steps = self.policy_call_count = self.sam_calls = 0
        self.last_gripper = 1.0
        self.stopped = self.success = False
        self.first_success_step = self.last_success_step = None
        self.position = np.zeros(3)
        self.raw = {"robot0_gripper_qpos": np.array([.02, -.02])}
        self.frame_dir, self.frame_paths = Path('/tmp'), {}
        self.actions = []

    def remaining(self):
        return self.deadline-time.monotonic()

    def _position(self):
        return self.position.copy()

    def _step(self, action):
        assert self.steps < self.max_steps
        self.actions.append(list(action))
        self.position += np.asarray(action[:3])*.05
        self.last_gripper = float(action[-1])
        self.steps += 1
        if self.success:
            self.first_success_step = self.first_success_step or self.steps
            self.last_success_step = self.steps

    def observation(self, folder):
        return {"observation_id": self.steps, "eef_xyz_m": self.position.round(4).tolist(),
                "eef_quat_xyzw": [0., 0., 0., 1.], "gripper_qpos": [.02, -.02]}, {}

    def sam(self, targets, camera):
        self.sam_calls += 1
        return {"observation_id": self.steps, "camera": camera, "candidates": [
            {"xyz_m": [.1, .1, .05], "box_xyxy": [.1, .2, .3, .4],
             "scores_by_target": {targets[0]: .9}}], "unmatched": []}

    def policy_actions(self, instruction):
        self.policy_call_count += 1
        self.success = instruction == "place apple"
        return [[0., 0., 0., 0., 0., 0., self.last_gripper]]*5


class Script:
    def __init__(self, rows):
        self.rows, self.contexts = iter(rows), []

    def __call__(self, context, images, timeout):
        self.contexts.append(deepcopy(context))
        text, tool, args = next(self.rows)
        return text, tool, json.dumps(args)

    def generate(self, context, images, timeout):
        text, tool, args = self(context, images, timeout)
        return VLMResponse(text=json.dumps({"decision": text, "tool": tool, "arguments_json": args}))


def args(folder, turns=30):
    return SimpleNamespace(max_turns=turns, episode_seconds=600, planner_timeout=120,
                           out=folder, harness_version=1, behavior_profile="h1", external_limits=False)


def test_script_matches_original_h1_context_actions_and_scoring(tmp_path):
    rows = [
        ("Plan: locate, grasp, carry and release. Locate apple.", "sam", {"targets": ["apple"], "camera": "front"}),
        ("Check apple again.", "sam", {"targets": ["apple"], "camera": "front"}),
        ("Approach apple.", "move_to", {"x": .1, "y": .1, "z": .1, "gripper": "keep"}),
        ("Grasp apple.", "vla", {"instruction": "grasp apple", "duration_s": .6}),
        ("Plan: place and verify. Release into basket.", "vla", {"instruction": "place apple", "duration_s": .5}),
        ("Apple visibly inside basket.", "stop", {}),
    ]
    old, new = FakeRuntime(), FakeRuntime()
    old_planner, new_planner = Script(rows), Script(rows)
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    baseline = run_episode(old, old_planner, args(old_dir), old_dir)
    trace = []
    agent = Agent(new_planner, new, args(tmp_path), trace.append, lambda _: None)
    result = agent.run()
    assert old_planner.contexts == new_planner.contexts
    assert old.actions == new.actions
    for key in ("success_at_stop", "ever_success", "steps", "turns", "tool_calls", "reason"):
        assert result[key] == baseline[key]
    assert new.sam_calls == 2 and result["sam_cache_hits"] == 0
    assert result["success_at_stop"]
    vla = trace[3]["receipt"]
    assert vla["execution"]["requested_steps"] == 15  # .6 s rounds up to three 5-step chunks.
    assert vla["execution"]["executed_steps"] == 15
    assert result["vla_policy_calls"] == 5
    assert all(t["receipt"]["schema_version"] == "receipt.v1" for t in trace)
    assert "goal_state" not in json.dumps(new_planner.contexts)
    assert "env_success" not in json.dumps(trace)


@pytest.mark.parametrize("limit,turns", [(5, 30), (400, 1)])
def test_h1_budget_does_not_add_a_terminal_turn(tmp_path, limit, turns):
    planner = Script([("Place.", "vla", {"instruction": "place apple", "duration_s": .25})])
    runtime = FakeRuntime(limit)
    result = Agent(planner, runtime, args(tmp_path, turns), lambda _: None, lambda _: None).run()
    assert result["ever_success"] and not result["success_at_stop"]
    assert result["turns"] == 1 and result["terminal_decision_turns"] == 0
    assert result["reason"] == ("step_limit" if limit == 5 else "turn_limit")


def test_h1_wire_contract_and_training_message():
    planner = Planner("qwen", "http://localhost:8000/v1")
    captured = []
    def post(url, headers, body, timeout):
        captured.append(body)
        return 200, json.dumps({"choices": [{"message": {"content": "Plan: grasp apple.", "tool_calls": [
            {"type": "function", "function": {"name": "vla", "arguments":
                json.dumps({"instruction": "grasp apple", "duration_s": .6})}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20}})
    planner.client._post = post
    reply = planner.generate({"task": "grasp apple"}, [], 10)
    decision = protocol.parse(reply.text)
    body = captured[0]
    assert body["messages"][0]["content"] == old_protocol.SYSTEM == protocol.SYSTEM
    assert body["tools"] == old_protocol.tool_schemas(1)
    assert body["tool_choice"] == "auto" and "response_format" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 768
    assert (reply.input_tokens, reply.output_tokens) == (10, 20)
    messages = protocol.training_messages({"task": "grasp apple"}, [], decision)
    assert messages[-1]["tool_calls"][0]["function"]["arguments"] == decision["arguments"]
    with pytest.raises(ProgramError):
        protocol.parse(response("Grasp.", "vla", {"instruction": "grasp", "step": 40}))


def test_h1_rejects_multiple_calls():
    client = Planner("qwen", "http://localhost:8000/v1").client
    with pytest.raises(ProgramError):
        client.parse({"choices": [{"message": {"tool_calls": [{"type": "function"}]*2}}]})


def test_default_budget_and_explicit_h4_profile():
    h1 = parse_args(["--out", "/tmp/unused", "--suite", "libero_10"])
    assert (h1.behavior_profile, h1.max_turns, h1.max_steps, h1.external_limits) == ("h1", 20, 600, False)
    h4 = parse_args(["--out", "/tmp/unused", "--suite", "libero_10", "--behavior-profile", "h4"])
    assert (h4.max_turns, h4.max_steps, h4.external_limits) == (20, 600, True)
    import argparse
    parser = argparse.ArgumentParser()
    add_run_options(parser)
    run = parser.parse_args(["--out", "/tmp/unused", "--policy", "harness", "--harness-version", "4"])
    validate_run_options(run)
    assert run.behavior_profile == "h1" and not run.external_limits
    assert (run.max_turns, run.max_steps, run.long_max_steps) == (20, 400, 600)
    from simplevla.eval.contract import Cell
    from simplevla.eval.run_jobs import control_step_limit
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90",
                  "libero_10_task", "libero_10_swap"):
        direct = parse_args(["--out", "/tmp/unused", "--suite", suite])
        expected = 400 if suite in {"libero_spatial", "libero_object", "libero_goal"} else 600
        assert direct.max_steps == control_step_limit(run, Cell("libero", suite, 0, 0, 0)) == expected
    explicit = parser.parse_args(["--out", "/tmp/unused", "--policy", "harness", "--harness-version", "4",
                                  "--max-turns", "30", "--long-max-steps", "400"])
    validate_run_options(explicit)
    assert (explicit.max_turns, explicit.long_max_steps) == (30, 400)


def test_h1_move_holds_gripper_until_arrival_and_rejects_distant_targets():
    r = FakeRuntime()
    r.deadline = time.monotonic()+600
    outcome = r.execute({"tool": "move_to", "arguments": {"x": .1, "y": .1, "z": .1, "gripper": "open"}})
    assert outcome["status"] == "completed"
    assert r.actions[0][:3] == [.5, .5, .5]
    assert all(a[-1] == 1 for a in r.actions[:-8])
    assert all(a[-1] == -1 for a in r.actions[-8:])
    before = r.steps
    rejected = r.execute({"tool": "move_to", "arguments": {"x": .7, "y": .1, "z": .1, "gripper": "close"}})
    assert rejected["code"] == "waypoint_required" and r.steps == before
    assert r.last_gripper == -1


def test_h1_protocol_errors_are_context_and_do_not_execute(tmp_path):
    script = Script([("Bad duration.", "vla", {"instruction": "grasp", "step": 40})]*3)
    runtime = FakeRuntime()
    result = Agent(script, runtime, args(tmp_path), lambda _: None, lambda _: None).run()
    assert result["reason"] == "protocol_error" and result["turns"] == 3
    assert result["protocol_errors"] == 3 and runtime.steps == 0
    assert script.contexts[1]["recent_turns"][0]["receipt"]["status"] == "protocol_error"


def test_eval_profile_cannot_silently_resume_other_behavior(tmp_path, monkeypatch):
    import argparse
    from simplevla.eval import run_jobs
    parser = argparse.ArgumentParser()
    add_run_options(parser)
    run = parser.parse_args(["--out", str(tmp_path), "--policy", "harness", "--harness-version", "4"])
    validate_run_options(run)
    monkeypatch.setattr(run_jobs, "evaluate", lambda args, cells: 0)
    manifest = b"benchmark\tsuite\ttask_id\tinit_id\tseed\n"
    assert run_jobs.run_manifest(run, [], manifest) == 0
    assert json.loads((tmp_path/'run.json').read_text())["behavior_profile"] == "h1"
    run.behavior_profile = "h4"
    with pytest.raises(ValueError, match="different evaluation settings"):
        run_jobs.run_manifest(run, [], manifest)
    previous = json.loads((tmp_path/'run.json').read_text())
    previous.pop("behavior_profile")
    (tmp_path/'run.json').write_text(json.dumps(previous))
    run.behavior_profile = "h1"
    with pytest.raises(ValueError, match="different evaluation settings"):
        run_jobs.run_manifest(run, [], manifest)
