"""Regression checks for explicit stop, bounded chunks and delayed release."""

from pathlib import Path
from copy import deepcopy
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from simplevla.harness.protocol import ProtocolError, parse_call
from simplevla.harness.rollout import run_episode
from simplevla.harness.runtime import Runtime


def fake_runtime():
    runtime = Runtime.__new__(Runtime)
    runtime.steps = 0
    runtime.max_steps = 100
    runtime.hz = 20
    runtime.raw = {"robot0_gripper_qpos": [0.0, 0.0]}
    runtime.last_gripper = 1.0
    runtime.success = True
    runtime.task = "place the apple in the basket"
    runtime.first_success_step = runtime.last_success_step = 0
    runtime.remaining = lambda: 20
    runtime.observation = lambda folder: ({"observation_id": runtime.steps}, {})
    return runtime


class RolloutTests(TestCase):
    def test_external_limits_send_identical_context_to_an_ordinary_turn(self):
        requests = {}
        for boundary in ("none", "step", "turn"):
            with self.subTest(boundary=boundary), TemporaryDirectory() as d:
                runtime = fake_runtime()
                runtime.max_steps = 1 if boundary == "step" else 100
                def move(**kwargs):
                    runtime.steps += 1
                    return {"status": "reached", "steps": 1}
                runtime.move_to = move
                contexts = []
                def planner(ctx, *_):
                    contexts.append(deepcopy(ctx))
                    if len(contexts) == 1:
                        return "Subtask: place apple", "move_to", '{"x":0,"y":0,"z":0.2}'
                    return "Subtask: stop after confirming placement", "stop", "{}"
                args = SimpleNamespace(episode_seconds=20, planner_timeout=10, harness_version=2,
                                       max_turns=1 if boundary == "turn" else 3, external_limits=True)
                result = run_episode(runtime, planner, args, Path(d))
                requests[boundary] = contexts
                self.assertTrue(result["success"])
                self.assertEqual(result["terminal_decision_turns"], int(boundary != "none"))
                self.assertEqual(result["terminal_decision_trigger"],
                                 None if boundary == "none" else boundary + "_limit")
                self.assertEqual(result["steps"], 1)
                trace = [json.loads(s) for s in (Path(d) / "trajectory.jsonl").read_text().splitlines()]
                self.assertEqual(trace[-1].get("terminal_decision", False), boundary != "none")
        self.assertEqual(requests["none"], requests["step"])
        self.assertEqual(requests["none"], requests["turn"])

    def test_external_turn_limit_scales_without_executing_terminal_requests(self):
        for limit in (1, 3, 20, 30):
            for tool, arguments in (("stop", "{}"), ("sam", '{"targets":["apple"]}'),
                                    ("vla", '{"instruction":"release apple","duration_s":1}'),
                                    ("move_to", '{"x":0,"y":0,"z":0.2}')):
                with self.subTest(limit=limit, tool=tool), TemporaryDirectory() as d:
                    runtime = fake_runtime()
                    physical_calls = []
                    def move(**kwargs):
                        physical_calls.append(kwargs)
                        runtime.steps += 1
                        return {"status": "reached", "steps": 1}
                    runtime.move_to = move
                    runtime.sam = lambda **kwargs: self.fail("terminal SAM executed")
                    runtime.vla = lambda **kwargs: self.fail("terminal VLA executed")
                    calls = []
                    def planner(ctx, *_):
                        calls.append(ctx)
                        if len(calls) <= limit:
                            return "Subtask: place apple", "move_to", '{"x":0,"y":0,"z":0.2}'
                        return "Subtask: inspect state", tool, arguments
                    args = SimpleNamespace(episode_seconds=20, planner_timeout=10,
                                           max_turns=limit, external_limits=True)
                    result = run_episode(runtime, planner, args, Path(d))
                    self.assertEqual(result["turns"], limit + 1)
                    self.assertEqual(result["normal_turns"], limit)
                    self.assertEqual(result["terminal_decision_turns"], 1)
                    self.assertEqual(result["steps"], limit)
                    self.assertEqual(len(physical_calls), limit)
                    self.assertEqual(result["tool_calls"]["move_to"], limit)
                    self.assertEqual(result["success"], tool == "stop")
                    self.assertEqual(result["reason"], "stop" if tool == "stop" else "turn_limit")
                    self.assertNotIn("final_step_check", calls[-1])
                    self.assertNotIn("terminal_reason", calls[-1])

    def test_external_step_limit_records_truncation_without_auto_stop(self):
        with TemporaryDirectory() as d:
            runtime = fake_runtime()
            runtime.max_steps = 1
            def move(**kwargs):
                runtime.steps += 1
                return {"status": "reached", "steps": 1}
            runtime.move_to = move
            runtime.vla = lambda **kwargs: self.fail("terminal VLA executed")
            calls = []
            def planner(ctx, *_):
                calls.append(ctx)
                if len(calls) == 1:
                    return "Subtask: approach", "move_to", '{"x":0,"y":0,"z":0.2}'
                return "Subtask: release", "vla", '{"instruction":"release apple","duration_s":1}'
            args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=3,
                                   external_limits=True)
            result = run_episode(runtime, planner, args, Path(d))
            self.assertTrue(result["success_at_end"])
            self.assertFalse(result["success_at_stop"])
            self.assertEqual(result["reason"], "step_limit")
            self.assertEqual(result["steps"], 1)
            trace = [json.loads(s) for s in (Path(d) / "trajectory.jsonl").read_text().splitlines()]
            self.assertFalse(trace[-1]["receipt"]["executed"])

    def test_external_limits_do_not_extend_wall_clock_or_turn_false_stop_into_success(self):
        for expire in (False, True):
            with self.subTest(expire=expire), TemporaryDirectory() as d:
                runtime = fake_runtime()
                runtime.success = False
                def move(**kwargs):
                    runtime.steps += 1
                    if expire:
                        runtime.remaining = lambda: 0
                    return {"status": "reached", "steps": 1}
                runtime.move_to = move
                decisions = iter([( "Subtask: approach", "move_to", '{"x":0,"y":0,"z":0.2}'),
                                  ("Subtask: stop", "stop", "{}")])
                args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=1,
                                       external_limits=True)
                result = run_episode(runtime, lambda *_: next(decisions), args, Path(d))
                self.assertFalse(result["success"])
                self.assertEqual(result["reason"], "time_limit" if expire else "stop")
                self.assertEqual(result["terminal_decision_turns"], 0 if expire else 1)

    def test_final_step_check_observes_last_action_without_executing_more_tools(self):
        for native_success, final_tool, final_args, expected in (
            (True, "stop", "{}", True),
            (False, "stop", "{}", False),
            (True, "vla", '{"instruction":"release apple","duration_s":1}', False),
            (False, "sam", '{"targets":["apple"]}', False),
            (False, "move_to", '{"x":0,"y":0,"z":0.2}', False),
        ):
            with self.subTest(native_success=native_success, tool=final_tool), TemporaryDirectory() as d:
                runtime = fake_runtime()
                runtime.success = False
                runtime.first_success_step = runtime.last_success_step = None
                calls, contexts = [], []

                def move(**kwargs):
                    calls.append("move_to")
                    runtime.steps = runtime.max_steps
                    runtime.success = native_success
                    if native_success:
                        runtime.first_success_step = runtime.last_success_step = runtime.steps
                    return {"status": "reached", "steps": runtime.steps}

                runtime.move_to = move
                runtime.sam = lambda **kwargs: self.fail("SAM executed during final check")
                runtime.vla = lambda **kwargs: self.fail("VLA executed during final check")
                decisions = iter([
                    ("Subtask: place apple", "move_to", '{"x":0,"y":0,"z":0.2}'),
                    ("Subtask: assess final state", final_tool, final_args),
                ])

                def planner(ctx, *_):
                    contexts.append(ctx)
                    return next(decisions)

                args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=1,
                                       harness_version=2, final_step_check=True)
                result = run_episode(runtime, planner, args, Path(d))
                self.assertEqual(result["success"], expected)
                self.assertEqual(result["steps"], 100)
                self.assertEqual(result["turns"], 2)
                self.assertEqual(result["normal_turns"], 1)
                self.assertEqual(result["final_step_check_turns"], 1)
                self.assertEqual(calls, ["move_to"])
                self.assertEqual(contexts[1]["current_observation"]["observation_id"], 100)
                self.assertTrue(contexts[1]["assess_previous_action"])
                self.assertTrue(contexts[1]["final_step_check"]["read_only"])
                self.assertNotIn("success", contexts[1])
                trace = [json.loads(s) for s in (Path(d) / "trajectory.jsonl").read_text().splitlines()]
                self.assertTrue(trace[-1]["final_step_check"])
                self.assertEqual(result["tool_calls"]["move_to"], 1)
                if final_tool != "stop":
                    self.assertEqual(result["reason"], "step_limit")
                    self.assertFalse(trace[-1]["receipt"]["executed"])
                    self.assertEqual(result["tool_calls"]["vla"], 0)
                    self.assertEqual(result["tool_calls"]["sam"], 0)

    def test_final_check_does_not_extend_regular_turn_or_wall_clock_budget(self):
        for expired in (False, True):
            with self.subTest(expired=expired), TemporaryDirectory() as d:
                runtime = fake_runtime()
                def sam(**kwargs):
                    if expired:
                        runtime.steps = runtime.max_steps
                        runtime.remaining = lambda: 0
                    return {"candidates": []}
                runtime.sam = sam
                args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=1,
                                       final_step_check=True)
                result = run_episode(runtime, lambda *_: ("", "sam", '{"targets":["apple"]}'),
                                     args, Path(d))
                self.assertEqual(result["turns"], 1)
                self.assertEqual(result["final_step_check_turns"], 0)
                self.assertEqual(result["reason"], "time_limit" if expired else "turn_limit")

    def test_final_check_can_be_disabled_for_historical_runs(self):
        with TemporaryDirectory() as d:
            runtime = fake_runtime()
            def move(**kwargs):
                runtime.steps = runtime.max_steps
                return {"status": "reached", "steps": runtime.steps}
            runtime.move_to = move
            args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=3)
            result = run_episode(runtime, lambda *_: ("", "move_to", '{"x":0,"y":0,"z":0.2}'),
                                 args, Path(d))
            self.assertEqual(result["reason"], "step_limit")
            self.assertEqual(result["turns"], 1)
            self.assertFalse(result["success"])

    def test_stop_is_required_even_after_native_success(self):
        for tool, arguments, expected in (
            ("sam", '{"targets":["apple"]}', 0),
            ("stop", "{}", 1),
        ):
            with self.subTest(tool=tool), TemporaryDirectory() as folder:
                runtime = fake_runtime()
                runtime.sam = lambda **kwargs: {"candidates": []}
                args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=1)
                result = run_episode(
                    runtime, lambda *_: ("", tool, arguments), args, Path(folder)
                )
                self.assertEqual(result["reward"], expected)
                self.assertTrue(result["ever_success"])

    def test_move_only_releases_after_arrival(self):
        runtime = fake_runtime()
        position = np.array([0.0, 0.0, 0.1])
        actions = []
        runtime._position = lambda: position

        def step(action):
            actions.append(action)
            position[:] += np.array(action[:3]) * 0.05
            runtime.steps += 1

        runtime._step = step
        receipt = runtime.move_to(0.1, 0, 0.1, "open")
        self.assertTrue(receipt["gripper_complete"])
        self.assertEqual([action[-1] for action in actions[:-8]], [1.0] * (len(actions) - 8))
        self.assertTrue(all(action[-1] == -1.0 for action in actions[-8:]))
        actions.clear()
        receipt = runtime.move_to(0.5, 0, 0.1, "open")
        self.assertEqual(receipt["status"], "waypoint_required")
        self.assertEqual(actions, [])

    def test_lost_native_success_does_not_count_at_stop(self):
        with TemporaryDirectory() as folder:
            runtime = fake_runtime()
            runtime.success = False
            args = SimpleNamespace(episode_seconds=20, planner_timeout=10, max_turns=1)
            result = run_episode(runtime, lambda *_: ("", "stop", "{}"), args, Path(folder))
            self.assertTrue(result["ever_success"])
            self.assertEqual(result["outcome"], "lost_after_success")
            self.assertEqual(result["reward"], 0)

    def test_duration_replans_every_five_steps_and_honors_budget(self):
        runtime = fake_runtime()
        runtime.raw = {}
        runtime.max_steps = 7
        predictions = []

        def predict(*args):
            predictions.append(runtime.steps)
            return np.zeros((10, 7))

        runtime.policy = SimpleNamespace(predict=predict)
        runtime._step = lambda action: setattr(runtime, "steps", runtime.steps + 1)
        result = runtime.vla("pick up the apple", 0.5)
        self.assertEqual(predictions, [0, 5])
        self.assertEqual(result["steps"], 7)
        self.assertEqual(result["executed_chunks"], 1)

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ProtocolError):
            parse_call("vla", '{"instruction":"pick up the apple","duration_s":100}')
        with self.assertRaises(ProtocolError):
            parse_call("stop", '{"success":true}')
