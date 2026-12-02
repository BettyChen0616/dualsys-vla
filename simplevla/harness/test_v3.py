"""Temporal and protocol regressions for live/offline v3 feedback."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from PIL import Image

from simplevla.harness.feedback import action_feedback
from simplevla.harness.protocol import decision_metadata, system_prompt, tool_schemas
from simplevla.harness.rollout import run_episode
from simplevla.sft.review_v3 import backfill, review


class V3Tests(TestCase):
    def test_unexecuted_final_sam_is_masked(self):
        turn = {"turn": 1, "context": {"current_observation": {"observation_id": 400}},
                "tool": "sam", "arguments": {"targets": ["apple"]}, "final_step_check": True,
                "receipt": {"status": "budget", "executed": False}, "result_observation_id": 400}
        with TemporaryDirectory() as d:
            note = review(Path(d), [turn])[0]
            self.assertEqual(note["label"], "mask")

    def test_metadata_keeps_action_progress_separate_from_task(self):
        meta, errors = decision_metadata(
            'Action assessment: {"status":"completed","evidence":"hover reached"}\n'
            'Subtask: grasp the book', True)
        self.assertFalse(errors)
        self.assertEqual(meta["action_assessment"]["status"], "completed")
        self.assertTrue(decision_metadata('Subtask: grasp the book', True)[1])
        self.assertFalse(decision_metadata('Subtask: locate the book', False)[1])
        ignored, errors = decision_metadata('Action assessment: SAM found the book\nSubtask: approach book', False)
        self.assertFalse(errors)
        self.assertIsNone(ignored["action_assessment"])
        self.assertTrue(ignored["ignored_assessment_without_action"])
        self.assertNotIn("one local contact", system_prompt(3))
        self.assertNotEqual(tool_schemas(2)[2]["function"]["description"],
                            tool_schemas(3)[2]["function"]["description"])

    def test_feedback_only_becomes_context_after_action_and_survives_backfill(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            runtime = SimpleNamespace(steps=0, max_steps=10, hz=20, success=False,
                                      first_success_step=None, last_success_step=None, task="put apple in basket")
            runtime.remaining = lambda: 100
            def observation(frames):
                paths = {}
                for camera in ("front", "wrist"):
                    path = frames / f"{runtime.steps:05d}_{camera}.jpg"
                    if not path.exists():
                        Image.new("RGB", (32, 32), (runtime.steps * 60, 0, 0)).save(path)
                    paths[camera] = path
                return {"observation_id": runtime.steps, "eef_xyz_m": [runtime.steps * .1, 0, .2],
                        "gripper_qpos": [0.04, -0.04]}, paths
            runtime.observation = observation
            runtime.sam = lambda **kwargs: {"candidates": [], "unmatched": ["apple"]}
            def move(**kwargs):
                runtime.steps += 1
                return {"status": "reached", "steps": 1, "gripper_steps": 0}
            runtime.move_to = move
            runtime.vla = lambda **kwargs: {}
            decisions = iter([
                ('Goal updates: [{"goal":"apple in basket","status":"pending","evidence":"apple on table"}]\nSubtask: locate apple', 'sam', '{"targets":["apple"]}'),
                ('Subtask: approach apple', 'move_to', '{"x":0.1,"y":0.0,"z":0.2}'),
                ('Action assessment: {"status":"completed","evidence":"approach reached"}\nSubtask: end unrecoverable attempt', 'stop', '{}'),
            ])
            contexts = []
            def planner(ctx, *_):
                contexts.append(deepcopy(ctx))
                return next(decisions)
            args = SimpleNamespace(harness_version=3, episode_seconds=100, planner_timeout=20, max_turns=3)
            result = run_episode(runtime, planner, args, folder)
            self.assertFalse(contexts[0]["assess_previous_action"])
            self.assertFalse(contexts[1]["assess_previous_action"])
            self.assertTrue(contexts[2]["assess_previous_action"])
            self.assertEqual(contexts[2]["previous_action"]["subtask"], "approach apple")
            self.assertNotIn("action_feedback", contexts[1]["recent_turns"][0]["receipt"])
            feedback = contexts[2]["recent_turns"][-1]["receipt"]["action_feedback"]
            self.assertEqual(feedback["after_observation_id"], 1)
            self.assertEqual(feedback["eef_displacement_m"], .1)
            self.assertFalse(feedback["missing_fields"])
            self.assertNotIn("success", feedback)
            self.assertEqual(result["decision_format_errors"], 0)
            raw = [json.loads(s) for s in (folder / "trajectory.jsonl").read_text().splitlines()]
            migrated = backfill(folder, raw, result)
            self.assertEqual(migrated[1]["receipt"]["action_feedback"], feedback)
            self.assertEqual(migrated[2]["context"]["recent_turns"][-1]["receipt"]["action_feedback"], feedback)

    def test_repeated_instruction_with_changed_observation_is_not_automatically_masked(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "frames").mkdir()
            for obs in range(3):
                for cam in ("front", "wrist"):
                    Image.new("RGB", (8, 8), (obs * 90, 0, 0)).save(folder / "frames" / f"{obs:05d}_{cam}.jpg")
            turns = [{"turn": i, "context": {"current_observation": {"observation_id": i}},
                      "tool": "vla", "arguments": {"instruction": "lift apple", "duration_s": 1},
                      "receipt": {"status": "executed", "steps": 1}, "result_observation_id": i + 1,
                      "decision": "continue lifting"} for i in (0, 1)]
            notes = review(folder, turns)
            self.assertEqual([n["label"] for n in notes], ["candidate", "candidate"])
            self.assertFalse(notes[1]["instruction_changed"])
