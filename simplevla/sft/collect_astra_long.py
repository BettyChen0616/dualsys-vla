"""Dedicated GPU5 H1 Long collection with fixed effort and explicit budget policy."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.serve import check_endpoints, stop_owned
from simplevla.sft.collect_pro import Collection, Quotas, sha, stamp
from simplevla.sft.codex_budget import BudgetStop, QuotaUnavailable, guard, initialize, recover_query_outage


def paired_candidates(previous, cells):
    starts = [json.loads(line) for line in (previous / "journal.jsonl").read_text().splitlines()]
    keys = [row["cell"] for row in starts if row["event"] == "start"]
    if len(keys) != 10 or len(set(keys)) != 10 or any(key not in cells for key in keys):
        raise ValueError("paired pilot requires exactly ten distinct eligible Long cells")
    for row in starts:
        if row["event"] == "start":
            result = read_result(Path(row["folder"]) / "result.json")
            if result.get("valid") is not True or result.get("init_state_sha256") != cells[row["cell"]].init_sha256:
                raise ValueError("paired pilot initial state differs from verified bank")
    return [cells[key] for key in keys]


def prior_coverage(collections, cells):
    """Count distinct successful initial states, including overlapping teacher pilots."""
    attempted, successes, digests = set(), Counter(), set()
    for folder in collections:
        for filename in ("journal.jsonl", "accepted.jsonl"):
            path = folder / filename
            lines = path.read_text().splitlines()
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except ValueError:
                    if index == len(lines)-1:
                        continue  # The other collector may be appending its last line.
                    raise
                if filename == "journal.jsonl":
                    if row.get("event") == "start":
                        attempted.add(row["cell"])
                    continue
                digest = row["init_sha256"]
                key = (row["suite"], row["task_id"])
                if key in cells and digest not in digests:
                    successes[key] += 1
                    digests.add(digest)
    return attempted, successes


class AstraCollection(Collection):
    def __init__(self, out, bank, qwen, config, allow_uncapped=False,
                 reasoning_effort="low", paired_run=None, quota_dir=None,
                 max_episodes=10, prior_collections=(), weekly_baseline_used=58,
                 weekly_budget_points=30, quota_reserve_points=2, no_weekly_budget=False):
        super().__init__(out, bank, config=config)
        self.qwen = qwen.resolve()
        self.cells = [c for c in self.cells if c.suite.startswith("libero_10_")]
        self.quotas = Quotas(self.cells, quota=10, limit=1)
        self.gpus = [5]
        self.allow_uncapped = allow_uncapped
        if reasoning_effort not in {"low", "xhigh"}:
            raise ValueError("pilot effort must be low or xhigh")
        self.reasoning_effort = reasoning_effort
        self.quota_dir = quota_dir.resolve() if quota_dir else self.out
        self.paired = paired_candidates(paired_run.resolve(), self.quotas.cells) if paired_run else None
        if max_episodes < 0 or (self.paired and max_episodes != 10):
            raise ValueError("max_episodes must be nonnegative; a paired pilot requires exactly ten")
        self.max_episodes = max_episodes
        self.prior_collections = list(dict.fromkeys([self.qwen, *(p.resolve() for p in prior_collections)]))
        if self.out in self.prior_collections:
            raise ValueError("prior collection cannot be the current output directory")
        self.quota_options = dict(baseline_used=weekly_baseline_used, budget_points=weekly_budget_points,
                                  reserve_points=quota_reserve_points)
        if no_weekly_budget:
            self.quota_options["unlimited"] = True
        if not no_weekly_budget and not (0 <= weekly_baseline_used < 100 and 0 < weekly_budget_points <= 100-weekly_baseline_used
                and 0 <= quota_reserve_points < weekly_budget_points):
            raise ValueError("invalid weekly allowance or reserve")
        self.plan.update(model="gpt-6-astra", served_model=None, planner="codex",
                         model_revision=None,
                         planner_gpus=[], sam_gpu=5, pi_gpu=5, render_gpus=[5], render_slots=[5, 5],
                         parallel=2, target_tasks=40, target_successes=400,
                         target_note="stop earlier on weekly budget; count Qwen successes toward task coverage",
                         qwen_collection=str(self.qwen), reasoning_effort_initial=self.reasoning_effort,
                         paired_run=str(paired_run.resolve()) if paired_run else None,
                         paired_cells=[c.key for c in self.paired] if self.paired else None,
                         quota_dir=str(self.quota_dir),
                         max_episodes=max_episodes or None,
                         after_first_ten="stop_for_user_review" if max_episodes == 10 else "continue_same_effort",
                         prior_collections=[str(p) for p in self.prior_collections],
                         automatic_effort_switch=False,
                         requested_max_tokens=8192, effective_max_tokens=None,
                         allow_uncapped_codex=allow_uncapped, temperature=None, enable_thinking=None,
                         max_attempts_per_seed=1, preferred_seeds=[30, 49], fallback_seeds=[11, 29],
                         weekly_budget_percentage_points=weekly_budget_points,
                         weekly_baseline_used_percent=weekly_baseline_used,
                         reserve_percentage_points=quota_reserve_points,
                         authorized_stop_at_used_percent=weekly_baseline_used+weekly_budget_points,
                         stop_at_used_percent=weekly_baseline_used+weekly_budget_points-quota_reserve_points,
                         sam_port=19714, pi_port=19721, max_steps=600, long_max_steps=600)
        if no_weekly_budget:
            self.plan.update(budget_mode="unlimited",
                             target_note="count Qwen successes toward coverage; no user quota limit",
                             weekly_budget_percentage_points=None, weekly_baseline_used_percent=None,
                             reserve_percentage_points=None, authorized_stop_at_used_percent=None,
                             stop_at_used_percent=None)

    def prepare(self):
        if read_result(self.bank / "physics-validation.json").get("passed") is not True:
            raise ValueError("verified PRO bank required")
        if len(self.quotas.tasks) != 40:
            raise ValueError("expected 40 PRO Long tasks")
        saved = self.out / "plan.json"
        if saved.exists() and read_result(saved) != self.plan:
            raise ValueError("collection plan changed; use a new run directory")
        write_json(saved, self.plan)
        if not self.snapshot.exists():
            from simplevla.sft.collect_1128 import freeze_source
            freeze_source(self.out)
            upstream = self.snapshot / "code/x-as-policies/x_harness"
            shutil.copytree(ROOT / "code/x-as-policies/x_harness", upstream,
                            ignore=shutil.ignore_patterns("__pycache__"))
            (self.snapshot / "rpent").symlink_to(ROOT / "rpent", target_is_directory=True)
            manifest = read_result(self.out / "source_manifest.json")
            manifest.update({str(p.relative_to(self.snapshot)): sha(p) for p in upstream.rglob("*") if p.is_file()})
            write_json(self.out / "source_manifest.json", manifest)
        for name, digest in read_result(self.out / "source_manifest.json").items():
            if sha(self.snapshot / name) != digest:
                raise ValueError(f"snapshot changed: {name}")
        if self.journal.exists():
            for line in self.journal.read_text().splitlines():
                self.quotas.apply(json.loads(line))
        self.env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(self.snapshot), str(ROOT / "rpent")]),
                    "PYTHONDONTWRITEBYTECODE": "1", "SIMPLEVLA_PRO_BANK": str(self.bank),
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "5", "CUDA_VISIBLE_DEVICES": "5",
                    "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"}
        if self.plan["egl_vendor_file"]:
            self.env["__EGL_VENDOR_LIBRARY_FILENAMES"] = self.plan["egl_vendor_file"]

    def report(self, stage, **extra):
        counts = Counter(c.suite for c in self.cells if c.key in self.quotas.accepted)
        done = list(self.quotas.done.values())
        write_json(self.out / "status.json", dict(stage=stage, pid=os.getpid(), time_beijing=stamp(),
            accepted=len(self.quotas.accepted), completed_attempts=len(done),
            started_attempts=len(self.quotas.started), by_suite=dict(counts),
            success_at_stop=sum(row["success_at_stop"] for row in done),
            reasoning_effort=self.reasoning_effort, first_ten_completed=min(10, len(done)),
            first_ten_successes=sum(row["success_at_stop"] for row in done[:10]),
            max_episodes=self.max_episodes or None,
            budget_mode=self.plan.get("budget_mode", "limited"), **extra))
        print(json.dumps(read_result(self.out / "status.json")), flush=True)
        self.last_report = time.monotonic()

    def start_services(self):
        logs = self.out / f"services-{time.time_ns()}"
        command = [sys.executable, "-u", "-m", "simplevla.eval.serve", "--strategy", "harness",
                   "--planner", "codex", "--sam-checkpoint", self.plan["sam_checkpoint"],
                   "--sam-gpu", "5", "--sam-port", "19714", "--pi-gpus", "5", "--openpi-port", "19721",
                   "--openpi-root", self.plan["openpi_root"], "--pi-checkpoint", self.plan["pi_checkpoint"],
                   "--start-timeout", "600", "--logs", str(logs)]
        write_json(self.out / "service-command.json", command)
        with (self.out / "service-supervisor.log").open("a") as log:
            self.service = subprocess.Popen(command, cwd=self.snapshot, env=self.env, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
        endpoints = SimpleNamespace(strategy="harness", planner="codex", sam_url="http://127.0.0.1:19714",
                                    vla_backend="openpi", openpi_host="127.0.0.1", openpi_port=19721, openpi_ports="")
        deadline = time.monotonic()+600
        while True:
            if self.service.poll() is not None:
                raise RuntimeError("GPU5 service failed; inspect service-supervisor.log")
            try:
                check_endpoints(endpoints, timeout=2)
                break
            except (OSError, ValueError, TimeoutError):
                if time.monotonic() > deadline:
                    raise RuntimeError("GPU5 service readiness timed out")
                if time.monotonic()-self.last_report > 30:
                    self.report("starting_gpu5_services")
                time.sleep(2)
        smoke = self.out / "validation" / f"tools-{time.time_ns()}"
        smoke.parent.mkdir(parents=True, exist_ok=True)
        with smoke.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable, "-u", "-m", "simplevla.sft.pro_smoke", "--bank", str(self.bank),
                            "--out", str(smoke), "--tools", "--sam-url", endpoints.sam_url,
                            "--openpi-port", "19721"], cwd=self.snapshot, env=self.env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
        self.report("gpu5_tools_verified", smoke=str(smoke))

    def command(self, cell, folder):
        effort = self.reasoning_effort
        return [sys.executable, "-u", "-m", "simplevla.sft.pro_episode", "--benchmark", "libero-pro",
                "--suite", cell.suite, "--task", str(cell.task_id), "--init-id", str(cell.init_id),
                "--seed", str(cell.seed), "--init-sha256", cell.init_sha256,
                "--initial-state-bank", str(self.bank), "--strategy", "harness", "--model", "gpt-6-astra",
                "--harness-version", "4", "--behavior-profile", "h1", "--planner", "codex",
                "--reasoning-effort", effort, "--codex-budget-dir", str(self.quota_dir), "--allow-uncapped-codex",
                "--sam-url", "http://127.0.0.1:19714", "--openpi-port", "19721",
                "--max-turns", "20", "--max-steps", "600", "--episode-seconds", "600",
                "--record-video", "--out", str(folder)]

    def next_candidate(self, active_tasks):
        if self.paired is not None:
            for cell in self.paired:
                task = (cell.suite, cell.task_id)
                if task not in active_tasks and not self.quotas.attempt_counts[cell.key]:
                    return task, cell
            return None
        prior_started, prior_success = prior_coverage(self.prior_collections, self.quotas.tasks)
        attempts = Counter((self.quotas.cells[r["cell"]].suite, self.quotas.cells[r["cell"]].task_id)
                           for r in self.quotas.started.values())
        tasks = sorted(self.quotas.tasks, key=lambda t: (
            len(self.quotas.selected(t))+prior_success[t], attempts[t], t[1], t[0]))
        for task in tasks:
            if task in active_tasks or len(self.quotas.selected(task))+prior_success[task] >= 10:
                continue
            cells = sorted(self.quotas.tasks[task], key=lambda c: (c.seed < 30, c.seed))
            for cell in cells:
                if cell.key not in prior_started and not self.quotas.attempt_counts[cell.key]:
                    return task, cell
        return None

    def collect(self):
        if not self.allow_uncapped:
            raise ValueError("Explicit acceptance of missing server token cap required")
        initialize(self.quota_dir, **self.quota_options)
        active, launched = {}, len(self.quotas.started)
        last_quota = 0
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            while True:
                if self.service.poll() is not None:
                    raise RuntimeError("GPU5 teacher service exited")
                if time.monotonic()-last_quota >= 30:
                    guard(self.quota_dir)
                    last_quota = time.monotonic()
                while len(active) < 2 and (not self.max_episodes or launched < self.max_episodes):
                    if shutil.disk_usage(self.out).free < 12*2**30:
                        raise RuntimeError("disk1 headroom below 12 GiB")
                    item = self.next_candidate({task for task, _ in active.values()})
                    if item is None:
                        break
                    task, cell = item
                    folder = self.out / "rollout" / cell.key / "attempt-000000"
                    row = dict(event="start", identity=f"{cell.key}/0", cell=cell.key,
                               attempt=0, folder=str(folder), render_gpu=5,
                               reasoning_effort=self.reasoning_effort)
                    self.record(row)
                    active[pool.submit(self.episode, cell, folder, 5)] = (task, row)
                    launched += 1
                if not active:
                    self.report("pilot_completed_awaiting_user_review" if self.max_episodes == 10 and len(self.quotas.done) == 10
                                else "episode_limit_reached" if self.max_episodes and launched >= self.max_episodes
                                else "coverage_complete_or_unused_states_exhausted")
                    return
                finished, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                for future in finished:
                    _, row = active.pop(future)
                    future.result()
                    result = self.finish(row)
                    if not result["valid"]:
                        quota_state = read_result(self.quota_dir / "quota.json")
                        stopped = quota_state.get("stopped")
                        if stopped:
                            if quota_state.get("stop_kind") == "quota_query_unavailable":
                                raise QuotaUnavailable(stopped)
                            raise BudgetStop(stopped)
                        # Infrastructure failures should be inspected, not silently charged to a weaker teacher.
                        raise RuntimeError(f"Astra infrastructure failure: {row['folder']}")
                if time.monotonic()-self.last_report >= 15:
                    self.report("collecting", active=len(active))
                if len(self.quotas.done) >= 10 and not (self.out / "first-ten.json").exists():
                    first_ten = list(self.quotas.done.values())[:10]
                    write_json(self.out / "first-ten.json", dict(
                        success_at_stop=sum(r["success_at_stop"] for r in first_ten),
                        accepted=sum(r["accepted"] for r in first_ten),
                        next_effort=None if self.max_episodes == 10 else self.reasoning_effort,
                        reasoning_effort=self.reasoning_effort,
                        next_action="stopped; user decides strength and extra constraints" if self.max_episodes == 10
                                    else "continue within authorized weekly budget"))
                    from simplevla.sft.audit_teacher_compat import audit
                    report, _ = audit(self.out / "accepted.jsonl", eval_hashes={
                        c.init_sha256 for c in read_cells(self.bank / "eval-seeds1-10.tsv")})
                    write_json(self.out / "first-ten-compatibility.json", report)
                    if self.max_episodes == 10:
                        self.report("pilot_completed_awaiting_user_review", active=0)
                        return
        finally:
            self.stopping.set()
            with self.children_lock:
                children = list(self.children.values())
            for child in children:
                stop_owned(child)
            pool.shutdown(wait=True, cancel_futures=True)
            # Preserve every launched attempt, including an intentional quota cancellation.
            for _, row in active.values():
                if row["identity"] in self.quotas.done:
                    continue
                folder = Path(row["folder"])
                result = read_result(folder / "result.json")
                stopped = read_result(self.quota_dir / "quota.json").get("stopped")
                if stopped and result.get("valid") is not True:
                    folder.mkdir(parents=True, exist_ok=True)
                    write_json(folder / "result.json", {**result, "valid": False, "success_at_stop": False,
                                                       "reason": "quota_stop", "error": stopped})
                self.finish(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--qwen-collection", type=Path, required=True)
    p.add_argument("--host-config", type=Path, required=True)
    p.add_argument("--allow-uncapped-codex", action="store_true")
    p.add_argument("--reasoning-effort", choices=("low", "xhigh"), default="low")
    p.add_argument("--paired-run", type=Path, help="repeat exactly the ten previous tasks and initial states")
    p.add_argument("--quota-dir", type=Path, help="share the original authorized weekly budget")
    p.add_argument("--max-episodes", type=int, default=10, help="0: keep collecting until quota or coverage stops")
    p.add_argument("--prior-collection", type=Path, action="append", default=[],
                   help="additional prior teacher collection to exclude and count toward coverage")
    p.add_argument("--weekly-baseline-used", type=float, default=58)
    p.add_argument("--weekly-budget-points", type=float, default=30)
    p.add_argument("--quota-reserve-points", type=float, default=2)
    p.add_argument("--no-weekly-budget", action="store_true",
                   help="explicitly disable user quota limits, quota RPCs, and weekly reset stops")
    p.add_argument("--validate-tools-only", action="store_true")
    args = p.parse_args()
    if not args.allow_uncapped_codex and not args.validate_tools_only:
        p.error("collection awaits explicit acceptance of unavailable server-side max_tokens cap")
    run = AstraCollection(args.out, args.bank, args.qwen_collection,
                          json.loads(args.host_config.read_text()), args.allow_uncapped_codex,
                          args.reasoning_effort, args.paired_run, args.quota_dir,
                          args.max_episodes, args.prior_collection, args.weekly_baseline_used,
                          args.weekly_budget_points, args.quota_reserve_points, args.no_weekly_budget)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with (run.out / ".collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run.prepare()
            run.recover()
            while True:
                try:
                    if not args.validate_tools_only:
                        initialize(run.quota_dir, **run.quota_options)
                        guard(run.quota_dir)
                    run.stopping.clear()
                    run.wait_for_prior()
                    run.start_services()
                    if args.validate_tools_only:
                        run.report("tools_validated_awaiting_token_cap_confirmation")
                    else:
                        run.collect()
                    break
                except QuotaUnavailable as exc:
                    run.report("waiting_for_quota", reason=str(exc), active=0)
                finally:
                    if run.service is not None:
                        stop_owned(run.service)
                        run.service = None
                # Keep checking without model calls. Genuine budget/account/window
                # changes raise BudgetStop and leave this loop permanently.
                while True:
                    try:
                        recover_query_outage(run.quota_dir)
                        run.report("quota_recovered_resuming", active=0)
                        break
                    except QuotaUnavailable as exc:
                        run.report("waiting_for_quota", reason=str(exc), active=0)
                        time.sleep(15)
        except BudgetStop as exc:
            run.report("stopped_weekly_budget", reason=str(exc), active=0)
        except BaseException as exc:
            run.report("stopped", error=repr(exc))
            raise
        finally:
            if run.service is not None:
                stop_owned(run.service)


if __name__ == "__main__":
    main()
