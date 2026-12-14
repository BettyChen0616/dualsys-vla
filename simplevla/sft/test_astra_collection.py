"""Boundary tests for subscription allowance, deduplication, and collection limits."""
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simplevla.sft.codex_budget import (
    BudgetStop, QuotaUnavailable, check_snapshot, weekly_snapshot,
    initialize, guard, recover_query_outage,
)
from simplevla.sft.collect_astra_long import AstraCollection, prior_coverage


class CollectionGuardsTest(unittest.TestCase):
    def test_unlimited_mode_needs_no_quota_service_or_weekly_window(self):
        with tempfile.TemporaryDirectory() as folder, patch(
                "simplevla.sft.codex_budget.read_limits", side_effect=AssertionError("must not query quota")):
            p = Path(folder)
            state = initialize(p, unlimited=True)
            self.assertEqual(state["budget_mode"], "unlimited")
            self.assertEqual(guard(p)["budget_mode"], "unlimited")
            with patch("simplevla.sft.codex_budget.time.time", return_value=9999999999):
                self.assertEqual(guard(p)["budget_mode"], "unlimited")
            self.assertEqual(initialize(p, unlimited=True), state)

    def test_explicit_unlimited_authorization_supersedes_stopped_budget(self):
        with tempfile.TemporaryDirectory() as folder, patch(
                "simplevla.sft.codex_budget.read_limits", side_effect=AssertionError("must not query quota")):
            p = Path(folder)
            previous = dict(stopped="weekly_window_expired", stop_kind="budget_or_account",
                            baseline_used_percent=63, stop_at_used_percent=89, resets_at=1)
            (p / "quota.json").write_text(json.dumps(previous))
            self.assertEqual(initialize(p), previous)
            with self.assertRaises(BudgetStop):
                guard(p)
            state = initialize(p, unlimited=True)
            self.assertEqual(state["previous_budget"], previous)
            self.assertIsNone(state["stopped"])
            self.assertEqual(guard(p)["budget_mode"], "unlimited")

    def test_one_rpc_timeout_retries_without_stopping_collection(self):
        payload=dict(accountId="test",ordinaryUsageAllowed=True,rateLimits=dict(primary=dict(
            usedPercent=70,windowDurationMins=10080,resetsAt=2000000000)))
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            with patch("simplevla.sft.codex_budget.read_limits",return_value=payload):
                initialize(p,baseline_used=63,budget_points=27,reserve_points=1)
            with patch("simplevla.sft.codex_budget.read_limits",side_effect=[QuotaUnavailable("timeout"),payload]) as reader, \
                 patch("simplevla.sft.codex_budget.time.sleep"):
                self.assertEqual(guard(p)["used_percent"],70)
                self.assertEqual(reader.call_count,2)
                self.assertIsNone(json.loads((p/"quota.json").read_text())["stopped"])

    def test_persistent_query_outage_pauses_and_only_original_allowance_can_resume(self):
        def payload(used=70,reset=2000000000):
            return dict(accountId="test",ordinaryUsageAllowed=True,rateLimits=dict(primary=dict(
                usedPercent=used,windowDurationMins=10080,resetsAt=reset)))
        for budget_reached in [False,True]:
            with self.subTest(budget_reached=budget_reached),tempfile.TemporaryDirectory() as folder:
                p=Path(folder)
                with patch("simplevla.sft.codex_budget.read_limits",return_value=payload()):
                    original=initialize(p,baseline_used=63,budget_points=27,reserve_points=1)
                with patch("simplevla.sft.codex_budget.read_limits",side_effect=QuotaUnavailable("timeout")) as reader, \
                     patch("simplevla.sft.codex_budget.time.sleep"):
                    with self.assertRaises(QuotaUnavailable):guard(p)
                    self.assertEqual(reader.call_count,3)
                self.assertEqual(json.loads((p/"quota.json").read_text())["stop_kind"],"quota_query_unavailable")
                with patch("simplevla.sft.codex_budget.read_limits",return_value=payload(89 if budget_reached else 70)) as reader:
                    if budget_reached:
                        with self.assertRaises(BudgetStop):recover_query_outage(p)
                    else:
                        self.assertEqual(recover_query_outage(p)["used_percent"],70)
                        self.assertEqual(reader.call_count,2)
                current=json.loads((p/"quota.json").read_text())
                self.assertEqual(current["resets_at"],original["resets_at"])
                self.assertEqual(current["stop_at_used_percent"],89)
                self.assertEqual(current["baseline_used_percent"],63)
                if budget_reached:self.assertEqual(current["stop_kind"],"budget_or_account")
                else:self.assertIsNone(current["stopped"])

    def test_reset_timestamp_anomaly_requires_two_original_window_confirmations(self):
        def payload(reset=2000000000,used=64):
            return dict(accountId="test",ordinaryUsageAllowed=True,rateLimits=dict(primary=dict(
                usedPercent=used,windowDurationMins=10080,resetsAt=reset)))
        for restored in [True,False]:
            with self.subTest(restored=restored),tempfile.TemporaryDirectory() as folder:
                p=Path(folder)
                with patch("simplevla.sft.codex_budget.read_limits",return_value=payload()):
                    initialize(p,baseline_used=63,budget_points=27,reserve_points=1)
                reads=[payload(2000000001),payload() if restored else payload(2000000001),payload()]
                with patch("simplevla.sft.codex_budget.read_limits",side_effect=reads) as reader:
                    if restored:
                        self.assertEqual(guard(p)["used_percent"],64)
                        self.assertEqual(reader.call_count,3)
                        self.assertIsNone(json.loads((p/"quota.json").read_text())["stopped"])
                    else:
                        with self.assertRaises(BudgetStop):guard(p)
                        self.assertEqual(reader.call_count,2)
                        state=json.loads((p/"quota.json").read_text())
                        self.assertEqual(state["resets_at"],2000000000)
                        self.assertEqual(state["stopped_observation"]["resets_at"],2000000001)
                        with self.assertRaises(BudgetStop):guard(p)
                        self.assertEqual(reader.call_count,2)  # Sticky stop does not spend or recursively wrap errors.

    def test_quota_threshold_is_not_treated_as_transient_metadata(self):
        def payload(used):
            return dict(accountId="test",ordinaryUsageAllowed=True,rateLimits=dict(primary=dict(
                usedPercent=used,windowDurationMins=10080,resetsAt=2000000000)))
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            with patch("simplevla.sft.codex_budget.read_limits",return_value=payload(63)):
                initialize(p,baseline_used=63,budget_points=27,reserve_points=1)
            with patch("simplevla.sft.codex_budget.read_limits",return_value=payload(89)) as reader:
                with self.assertRaises(BudgetStop):guard(p)
                self.assertEqual(reader.call_count,1)
                self.assertEqual(json.loads((p/"quota.json").read_text())["stopped_observation"]["used_percent"],89)

    def test_new_allowance_retains_ten_percent_and_resume_does_not_reset_it(self):
        payload = dict(accountId="test", ordinaryUsageAllowed=True, rateLimits=dict(primary=dict(
            usedPercent=63, windowDurationMins=10080, resetsAt=2000000000)))
        with tempfile.TemporaryDirectory() as folder, patch(
                "simplevla.sft.codex_budget.read_limits", return_value=payload):
            state = initialize(Path(folder), baseline_used=63, budget_points=27, reserve_points=1)
            self.assertEqual(state["minimum_remaining_percent"], 10)
            self.assertEqual(state["authorized_stop_at_used_percent"], 90)
            self.assertEqual(state["stop_at_used_percent"], 89)
            self.assertEqual(initialize(Path(folder)), state)
            current = dict(account_fingerprint=state["account_fingerprint"], resets_at=state["resets_at"], used_percent=88)
            check_snapshot(state, current, now=1900000000)
            with self.assertRaises(BudgetStop):
                check_snapshot(state, {**current, "used_percent": 89}, now=1900000000)

    def test_prior_pilots_do_not_double_count_shared_success_states(self):
        with tempfile.TemporaryDirectory() as folder:
            paths=[]
            for index in range(2):
                p=Path(folder)/str(index);p.mkdir();paths.append(p)
                (p/"journal.jsonl").write_text(json.dumps(dict(event="start",cell="same_cell"))+"\n")
                (p/"accepted.jsonl").write_text(json.dumps(dict(
                    suite="libero_10_task",task_id=0,init_sha256="a"*64))+"\n")
            attempted,counts=prior_coverage(paths,{("libero_10_task",0)})
            self.assertEqual(attempted,{"same_cell"})
            self.assertEqual(counts[("libero_10_task",0)],1)

    def test_continuous_mode_passes_ten_but_pilot_still_stops_at_ten(self):
        for cap,expected in [(0,12),(10,10)]:
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as folder:
                run=object.__new__(AstraCollection)
                run.out=run.quota_dir=run.bank=Path(folder)
                run.allow_uncapped=True;run.quota_options={};run.max_episodes=cap
                run.quotas=SimpleNamespace(started={},done={},accepted={})
                run.service=SimpleNamespace(poll=lambda:None)
                run.stopping=threading.Event();run.children_lock=threading.Lock();run.children={}
                run.last_report=time.monotonic();run.reasoning_effort="low"
                run.report=lambda *a,**k:None
                cells=iter(SimpleNamespace(key=f"cell{i}",suite="libero_10_task",task_id=i) for i in range(12))
                def next_candidate(active):
                    cell=next(cells,None)
                    return ((cell.suite,cell.task_id),cell) if cell else None
                run.next_candidate=next_candidate
                run.record=lambda row:run.quotas.started.update({row["identity"]:row})
                run.episode=lambda *args:None
                def finish(row):
                    value=dict(valid=True,success_at_stop=False,accepted=False)
                    run.quotas.done[row["identity"]]=value
                    return value
                run.finish=finish
                with patch("simplevla.sft.collect_astra_long.initialize"), \
                     patch("simplevla.sft.collect_astra_long.guard"), \
                     patch("simplevla.sft.collect_astra_long.read_cells",return_value=[]), \
                     patch("simplevla.sft.collect_astra_long.shutil.disk_usage",return_value=SimpleNamespace(free=100*2**30)), \
                     patch("simplevla.sft.audit_teacher_compat.audit",return_value=({},[])):
                    run.collect()
                self.assertEqual(len(run.quotas.done),expected)

    def test_weekly_window_is_not_assumed_secondary(self):
        weekly = dict(usedPercent=58, windowDurationMins=10080, resetsAt=2000000000)
        short = dict(usedPercent=12, windowDurationMins=300, resetsAt=1900000000)
        for primary, secondary in ((weekly, short), (short, weekly)):
            value = weekly_snapshot(dict(accountId="test-account", ordinaryUsageAllowed=True,
                rateLimitsByLimitId={"codex": dict(primary=primary, secondary=secondary, planType="prolite")}))
            self.assertEqual(value["used_percent"], 58)
            self.assertEqual(value["resets_at"], 2000000000)
        with self.assertRaises(BudgetStop):
            weekly_snapshot(dict(accountId="test-account", rateLimits=dict(primary=short)))

    def test_quota_guard_fails_closed_at_budget_reset_or_account_change(self):
        state = dict(account_fingerprint="same", resets_at=2000000000, baseline_used_percent=58,
                     stop_at_used_percent=86, stopped=None)
        current = dict(account_fingerprint="same", resets_at=2000000000, used_percent=85)
        check_snapshot(state, current, now=1900000000)
        for patch in (dict(used_percent=86), dict(used_percent=57),
                      dict(resets_at=2000000001), dict(account_fingerprint="different")):
            with self.assertRaises(BudgetStop):
                check_snapshot(state, {**current, **patch}, now=1900000000)
        with self.assertRaises(BudgetStop):
            check_snapshot(state, current, now=2000000000)
        with self.assertRaises(BudgetStop):
            check_snapshot({**state, "stopped": "prior stop"}, current, now=1900000000)


if __name__ == "__main__":
    unittest.main()
