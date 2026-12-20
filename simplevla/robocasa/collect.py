"""Durable Target50 collection, with four attempts per held-out seed."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

from .configuration import ROOT, activate, cells, environment, load, validate
from .quality import check


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class Collection:
    def __init__(self, host, config, pilot=False):
        self.host, self.config, self.pilot = host, config, pilot
        self.run = Path(host["run"] + ("-pilot" if pilot else ""))
        self.run.mkdir(parents=True, exist_ok=True)
        self.journal = self.run / "journal.jsonl"
        self.started, self.done = {}, {}
        self.counts, self.accepted = Counter(), {}
        self.stop = threading.Event()
        self.all_cells = list(cells(config))
        if pilot:
            chosen = {("atomic", "OpenDrawer", 11), ("composite_seen", "PrepareCoffee", 11)}
            self.all_cells = [r for r in self.all_cells if (r["split"], r["task_name"], r["seed"]) in chosen]
        pilot_journal = Path(host["run"] + "-pilot") / "journal.jsonl"
        if not pilot and not self.journal.exists() and pilot_journal.exists():
            shutil.copyfile(pilot_journal, self.journal)
            write(self.run / "pilot-import.json", {"source": str(pilot_journal), "time_beijing": stamp(),
                                                   "policy": "pilot attempts count toward the same per-seed limit"})
        if self.journal.exists():
            with self.journal.open() as stream:
                for line in stream:
                    self.apply(json.loads(line))
        # A previous process can finish its result before the scheduler records done.
        for key, row in list(self.started.items()):
            if key not in self.done:
                folder = Path(row["folder"])
                if (folder / "result.json").exists():
                    self.finish(row)
                else:
                    self.record({"event": "done", "identity": key, "cell": row["cell"],
                                 "accepted": False, "valid": False, "reason": "interrupted_without_result"})
        self.env = environment(host)
        self.parallel = config["pilot_parallel"] if pilot else config["parallel"]

    def apply(self, row):
        if row["event"] == "start":
            if row["identity"] in self.started:
                raise ValueError("Duplicate attempt in journal")
            self.started[row["identity"]] = row
            self.counts[row["cell"]] += 1
        else:
            if row["identity"] not in self.started or row["identity"] in self.done:
                raise ValueError("Unmatched or duplicate completed attempt")
            self.done[row["identity"]] = row
            if row.get("accepted"):
                if row["cell"] in self.accepted:
                    raise ValueError("Multiple successes for one seed")
                self.accepted[row["cell"]] = row

    def record(self, row):
        row = {**row, "time_beijing": stamp()}
        with self.journal.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.apply(row)

    def needed(self, cell):
        if cell["key"] in self.accepted or self.counts[cell["key"]] >= self.config["max_attempts_per_seed"]:
            return False
        if self.pilot:
            completed = [r for r in self.done.values() if r["cell"] == cell["key"]]
            if any(r.get("valid") and r.get("steps", 0) > 0 and not r.get("protocol_errors") for r in completed):
                return False
        return True

    def finish(self, row):
        folder = Path(row["folder"])
        try:
            accepted, reasons, result = check(folder)
        except Exception as exc:
            accepted, reasons, result = False, ["artifact_error"], {"valid": False, "error": repr(exc)}
        record = {"event": "done", "identity": row["identity"], "cell": row["cell"], "folder": str(folder),
                  "accepted": accepted, "quality_reasons": reasons, "quality_policy": "optional_decision_v1",
                  **{k: result.get(k) for k in ("valid", "success_at_stop", "ever_success", "outcome", "reason", "turns", "steps", "worker_wall_s", "error", "protocol_errors", "tool_calls")}}
        self.record(record)

    def execute(self, row, cell, gpu):
        atomic = cell["split"] == "atomic"
        seconds = self.config["episode_seconds_atomic" if atomic else "episode_seconds_composite"]
        command = [self.host["python"], "-m", "simplevla.robocasa.episode", "--task-name", cell["task_name"],
                   "--split", cell["split"], "--seed", str(cell["seed"]), "--render-gpu", str(gpu),
                   "--out", row["folder"], "--max-turns", str(self.config["max_turns"]),
                   "--max-steps", str(self.config["max_steps_atomic" if atomic else "max_steps_composite"]),
                   "--episode-seconds", str(seconds),
                   "--planner-url", f"http://127.0.0.1:{self.host['planner_port']}/v1",
                   "--sam-url", f"http://127.0.0.1:{self.host['sam_port']}",
                   "--vla-url", f"http://127.0.0.1:{self.host['vla_port']}"]
        folder = Path(row["folder"])
        folder.parent.mkdir(parents=True, exist_ok=True)
        with folder.with_suffix(".log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write(folder.with_suffix(".process.json"), {"pid": process.pid, "command": command})
            try:
                process.wait(timeout=seconds + 240)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    def report(self, stage, active=0, queued=0):
        task_counts = Counter(key.rsplit("/seed-", 1)[0] for key in self.accepted)
        for cell in self.all_cells:
            task_counts.setdefault(cell["key"].rsplit("/seed-", 1)[0], 0)
        summary = {"time_beijing": stamp(), "pid": os.getpid(), "stage": stage, "gpus": [6, 7],
                   "parallel": self.parallel, "target": len(self.all_cells), "accepted": len(self.accepted),
                   "started_attempts": len(self.started), "completed_attempts": len(self.done),
                   "active": active, "queued_cells": queued, "free_gib": round(shutil.disk_usage(self.run).free/2**30, 3),
                   "invalid_attempts": sum(not bool(r.get("valid")) for r in self.done.values()),
                   "tasks_complete": sum(n == 10 for n in task_counts.values()),
                   "by_split": dict(Counter(key.split("/")[0] for key in self.accepted)),
                   "by_task": dict(task_counts)}
        summary["remaining_successes"] = len(self.all_cells) - len(self.accepted)
        summary["exhausted_cells"] = sum(c["key"] not in self.accepted and self.counts[c["key"]] >= self.config["max_attempts_per_seed"] for c in self.all_cells)
        write(self.run / "status.json", summary)
        if stage in {"completed", "exhausted_with_shortfall"}:
            write(self.run / "shortfall.json", {"time_beijing": stamp(), "missing": [
                {**cell, "attempts": self.counts[cell["key"]], "attempts_remaining": max(0, self.config["max_attempts_per_seed"] - self.counts[cell["key"]])}
                for cell in self.all_cells if cell["key"] not in self.accepted]})
        entries = [{**next(c for c in self.all_cells if c["key"] == key),
                    "episode_dir": row["folder"], "quality_policy": "optional_decision_v1", "teacher": self.config["planner_model"]}
                   for key, row in self.accepted.items()]
        tmp = self.run / "accepted.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries))
        tmp.replace(self.run / "accepted.jsonl")
        return summary

    def collect(self):
        queue = deque(c for c in self.all_cells if self.needed(c))
        # Round-robin tasks before returning to a task's next seed.
        queue = deque(sorted(queue, key=lambda c: (c["seed"], list(self.config["splits"]).index(c["split"]), c["task_name"])))
        active, slots = {}, deque(range(self.parallel))
        last_report = 0.
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            while queue or active:
                if (self.run / "STOP").exists():
                    self.stop.set()
                free = shutil.disk_usage(self.run).free / 2**30
                while queue and slots and not self.stop.is_set() and free >= self.config["min_free_gib"]:
                    cell, slot = queue.popleft(), slots.popleft()
                    attempt = self.counts[cell["key"]] + 1
                    row = {"event": "start", "identity": f"{cell['key']}/attempt-{attempt}", "cell": cell["key"],
                           "attempt": attempt, "folder": str(self.run / "episodes" / cell["key"] / f"attempt-{attempt:02d}")}
                    self.record(row)
                    active[pool.submit(self.execute, row, cell, 6 + slot % 2)] = (row, cell, slot)
                finished, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED) if active else (set(), set())
                for future in finished:
                    row, cell, slot = active.pop(future)
                    future.result()
                    self.finish(row)
                    slots.append(slot)
                    if self.needed(cell):
                        queue.append(cell)
                    recent = list(self.done.values())[-16:]
                    if len(recent) == 16 and all(not r.get("valid") for r in recent):
                        self.stop.set()
                if time.monotonic() - last_report > 10:
                    self.report("draining" if self.stop.is_set() else "collecting" if free >= self.config["min_free_gib"] else "paused_low_disk", len(active), len(queue))
                    last_report = time.monotonic()
                if not active and self.stop.is_set():
                    return self.report("paused", queued=len(queue))
                if not active:
                    time.sleep(2)
        return self.report("completed" if len(self.accepted) == len(self.all_cells) else "exhausted_with_shortfall")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/robocasa/collection.json")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    activate()
    config = load(args.config)
    validate(config)
    host = load(args.host)
    run = Path(host["run"] + ("-pilot" if args.pilot else ""))
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collection = Collection(host, config, pilot=args.pilot)
        signal.signal(signal.SIGTERM, lambda *_: collection.stop.set())
        signal.signal(signal.SIGINT, lambda *_: collection.stop.set())
        write(collection.run / "plan.json", config)
        try:
            collection.collect()
        except BaseException:
            collection.report("failed")
            raise


if __name__ == "__main__":
    main()
