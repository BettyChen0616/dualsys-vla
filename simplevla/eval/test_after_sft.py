"""Checks for deferred evaluation, frozen-state integrity and PRO scoring."""

import fcntl
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from simplevla.eval.after_sft import completion_gate, profile, select_best
from simplevla.eval.captain_pro import load_start, scene_file, sha256, state_hash
from simplevla.eval.contract import Cell, write_json
from simplevla.eval.run_jobs import control_step_limit
from simplevla.eval.summarize import score


class DeferredEvaluationTests(TestCase):
    def test_epoch_checkpoint_is_not_completion_and_locks_must_be_released(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "run"
            run.mkdir()
            pipeline = root / "pipeline_status.json"
            (run / ".sft.lock").touch()
            (root / ".pipeline.lock").touch()
            entries = []
            for epoch in (1, 2):
                evaluation = run / str(epoch)
                evaluation.mkdir()
                write_json(evaluation / "summary.json", {"planned": 160, "valid": 160})
                entries.append({"epoch": epoch, "eval_dir": str(evaluation)})
            write_json(run / "epochs.json", entries)
            write_json(pipeline, {"stage": "sft_eval_running"})
            self.assertFalse(completion_gate(run, pipeline, 2)[0])
            write_json(pipeline, {"stage": "completed"})
            write_json(run / "2/summary.json", {"planned": 160, "valid": 159})
            self.assertFalse(completion_gate(run, pipeline, 2)[0])
            write_json(run / "2/summary.json", {"planned": 160, "valid": 160})
            with (run / ".sft.lock").open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertFalse(completion_gate(run, pipeline, 2)[0])
            self.assertTrue(completion_gate(run, pipeline, 2)[0])

    def test_best_is_resolved_from_final_records_and_not_last_epoch(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            entries = []
            for epoch, successes in ((1, 60), (2, 70), (3, 65)):
                checkpoint = run / f"checkpoint-{epoch}"
                checkpoint.mkdir()
                (checkpoint / "model.safetensors").touch()
                write_json(checkpoint / "config.json", {})
                evaluation = run / f"eval-{epoch}"
                evaluation.mkdir()
                write_json(evaluation / "summary.json", {"valid": 160, "successes": successes})
                entries.append(dict(epoch=epoch, checkpoint=str(checkpoint), eval_dir=str(evaluation),
                                    successes=successes, success_rate=successes / 160))
            write_json(run / "epochs.json", entries)
            write_json(run / "best_checkpoint.json", entries[1])
            self.assertEqual(select_best(run)["epoch"], 2)
            write_json(run / "best_checkpoint.json", entries[0])
            with self.assertRaisesRegex(ValueError, "disagrees"):
                select_best(run)

    def test_published_state_tampering_is_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = np.arange(4, dtype=np.float64)
            cell = Cell("libero-pro", "libero_10_swap", 1, 17, 17, state_hash(state))
            np.save(root / "start.npy", state)
            write_json(root / "contract.json", {"cells": {cell.key: {
                "file": "start.npy", "file_sha256": sha256((root / "start.npy").read_bytes()),
                "state_sha256": state_hash(state),
            }}})
            np.testing.assert_array_equal(load_start(root, cell)[0], state)
            np.save(root / "start.npy", state + 1)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_start(root, cell)

    def test_long_pro_budget_and_native_profiles_are_preserved(self):
        args = SimpleNamespace(max_steps=400, long_max_steps=600)
        for suite in ("libero_10_task", "libero_10_swap"):
            self.assertEqual(control_step_limit(args, Cell("libero-pro", suite, 0, 1, 1)), 600)
        self.assertEqual(profile({}, "native")["max_turns"], 30)
        self.assertEqual(profile({"harness_version": 2}, "native")["harness_version"], 2)

    def test_host_success_is_final_state_not_ever_success(self):
        rows = [dict(valid=True, success=False, success_at_end=True, ever_success=True, steps=2, elapsed_s=1),
                dict(valid=True, success=False, success_at_end=False, ever_success=True, steps=3, elapsed_s=1)]
        report = score(rows)
        self.assertEqual(report["success_rate"], 0)
        self.assertEqual(report["host_final_success_rate"], 0.5)
        self.assertEqual(report["ever_success"], 2)

    def test_scene_repair_rejects_an_unrecognized_source(self):
        with TemporaryDirectory() as folder, ExitStack() as resources:
            source = Path(folder) / "unknown.bddl"
            source.write_text("(define (problem unexpected))")
            self.assertEqual(scene_file(source, "libero_object_swap", 0, resources), source)
            with self.assertRaisesRegex(ValueError, "source changed"):
                scene_file(source, "libero_spatial_task", 3, resources)
