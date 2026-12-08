"""Regression checks for manifest identity, evaluation scoring and baseline stop."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from simplevla.eval.contract import Cell, latest_result, read_cells, write_json
from simplevla.eval.pi05 import run_baseline
from simplevla.eval.summarize import score, summarize, write_episode_index
from simplevla.eval.run_jobs import control_step_limit


class EvaluationTests(TestCase):
    def test_host_final_success_supports_both_harness_result_formats(self):
        base = {"valid": True, "success": False, "steps": 10, "elapsed_s": 1}
        rows = [
            {**base, "success_at_end": True},
            {**base, "final_env_success": True},
            {**base, "final_env_success": False},
            {"valid": False, "final_env_success": True},
        ]
        report = score(rows)
        self.assertEqual(report["successes"], 0)
        self.assertEqual(report["host_final_observed"], 3)
        self.assertEqual(report["host_final_successes"], 2)
        self.assertEqual(report["host_final_success_rate"], 2 / 3)
        self.assertIsNone(score(rows + [base])["host_final_success_rate"])

    def test_episode_index_retains_h1_final_environment_success(self):
        import json
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cell = Cell("libero", "libero_spatial", 0, 1, 0)
            target = root / cell.key / "attempt-000000"
            target.mkdir(parents=True)
            write_json(target / "result.json", {"valid": True, "final_env_success": True})
            write_episode_index(root, [cell])
            self.assertTrue(json.loads((root / "episodes.jsonl").read_text())["final_env_success"])

    def test_collection_step_budget_depends_on_suite(self):
        args = SimpleNamespace(max_steps=400, long_max_steps=600)
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"):
            cell = Cell("libero", suite, 0, 0, 0)
            expected = 600 if suite in {"libero_10", "libero_90"} else 400
            self.assertEqual(control_step_limit(args, cell), expected)
            self.assertEqual(control_step_limit(SimpleNamespace(max_steps=400), cell), 400)

    def test_duplicate_cells_are_rejected(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "tasks.tsv"
            row = "libero\tlibero_spatial\t0\t1\t42\n"
            manifest.write_text("benchmark\tsuite\ttask_id\tinit_id\tseed\n" + row * 2)
            with self.assertRaisesRegex(ValueError, "duplicate cell"):
                read_cells(manifest)

    def test_valid_failed_case_is_reused_and_infra_is_reported_separately(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            policy_failure = Cell("libero", "libero_spatial", 0, 1, 0)
            infra_failure = Cell("libero-pro", "libero_spatial_task", 0, 1, 0)
            for cell in (policy_failure, infra_failure):
                target = root / cell.key / "attempt-000000"
                target.mkdir(parents=True)
                target.with_suffix(".log").touch()
                write_json(target / "result.json", {"valid": False, "reason": "infra_error"})
            target = root / policy_failure.key / "attempt-000001"
            target.mkdir()
            write_json(target / "result.json", {
                "valid": True, "success": False, "steps": 100, "elapsed_s": 15,
                "reason": "step_limit",
            })
            self.assertTrue(latest_result(root, policy_failure)["valid"])
            result = summarize([policy_failure, infra_failure], root)
            self.assertEqual((result["valid"], result["infra_errors"], result["missing"]), (1, 1, 0))
            self.assertEqual(result["success_rate"], 0)

    def test_baseline_stops_at_first_success_inside_action_chunk(self):
        with TemporaryDirectory() as folder:
            runtime = SimpleNamespace(
                steps=0, success=False, first_success_step=None, task="put the bowl down",
                max_steps=10, remaining=lambda: 10, policy_actions=lambda _: list(range(5)),
                observation=lambda folder: ({}, {}),
            )

            def step(_):
                runtime.steps += 1
                if runtime.steps == 2:
                    runtime.success = True
                    runtime.first_success_step = 2

            runtime._step = step
            result = run_baseline(runtime, SimpleNamespace(episode_seconds=10), Path(folder))
            self.assertEqual(result["steps"], 2)
            self.assertTrue(result["success"])
            self.assertEqual(result["scoring"], "native_success")
