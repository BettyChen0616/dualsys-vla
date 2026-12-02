"""Collect the 1127 Qwen candidates for manual selection of SFT v3."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.run_jobs import run_manifest
from simplevla.sft.collect import SUITES, available_cells, evaluation_args, plan_file, start_services
from simplevla.sft.data import reserved_task


DATA = ROOT / "disk1/data"
QUOTAS = dict(zip(SUITES, (240, 260, 360, 400, 740), strict=True))
HARD_GOAL = {3, 5, 7}


def make_plan(existing, previous):
    buckets = available_cells(existing, shuffle_seed=1127)
    seen = {cell.init_sha256 for cell in previous}
    counts = Counter((row["suite"], row["task_id"]) for row in existing)
    quotas, weights = {}, {}
    for suite, target in QUOTAS.items():
        keys = sorted(key for key in buckets if key[0] == suite)
        for key in keys:
            # Prefer starts that the previous campaign has never rolled out.
            buckets[key].sort(key=lambda cell: cell.init_sha256 in seen)
            quotas[key] = min(len(buckets[key]), 6 if suite == "libero_90" else 12)
            weight = 2 if suite == "libero_goal" and key[1] in HARD_GOAL else 1
            if suite == "libero_90" and reserved_task("libero", *key):
                weight = 0
            weights[key] = weight
        for _ in range(target - sum(quotas[key] for key in keys)):
            eligible = [key for key in keys if quotas[key] < len(buckets[key]) and weights[key]]
            chosen = min(eligible, key=lambda key: ((quotas[key] + counts[key]) / weights[key], key))
            quotas[chosen] += 1
    order = sorted(quotas, key=lambda key: (
        key[0] != "libero_10", weights[key] != 2, counts[key], SUITES.index(key[0]), key[1],
    ))
    cells = [buckets[key][index] for index in range(max(quotas.values())) for key in order
             if index < quotas[key]]
    if len(cells) != 2000 or len({cell.init_sha256 for cell in cells}) != len(cells):
        raise ValueError("the collection needs 2,000 distinct initial state hashes")
    return cells, quotas, seen


def run(options, out):
    existing = [json.loads(line) for line in options.sft217.read_text().splitlines() if line.strip()]
    if len(existing) != 217:
        raise ValueError(f"expected 217 existing trajectories, found {len(existing)}")
    cells, quotas, seen = make_plan(existing, read_cells(options.previous / "manifest.tsv"))
    qwen = out / "qwen"
    qwen.mkdir(exist_ok=True)
    manifest = plan_file(out / "qwen.tsv", cells)
    previous = read_result(options.previous / "summary.json")
    baseline = previous["invocation"]["episodes_per_min"]
    write_json(out / "plan.json", {
        "planned": len(cells), "by_suite": QUOTAS,
        "existing_sft": len(existing), "held_out_init_ids": [40, 41, 42, 43],
        "previous_campaign_revisits": sum(cell.init_sha256 in seen for cell in cells),
        "hard_goal_task_ids": sorted(HARD_GOAL),
        "max_turns": 20, "record_video": True, "initial_parallel": 24,
        "fallback_parallel": 16, "baseline_per_min": baseline,
        "task_quotas": [
            {"suite": suite, "task_id": task, "planned": quota,
             "eligible_for_sft": not reserved_task("libero", suite, task)}
            for (suite, task), quota in sorted(quotas.items())
        ],
    })
    if options.plan_only:
        return
    if read_result(qwen / "summary.json").get("valid") != len(cells):
        progress = read_result(qwen / "progress.json")
        reason = progress.get("fallback_reason")
        args = evaluation_args(qwen, 16 if reason else 24, "chat")
        args.fallback_parallel = 16
        args.fallback_reason = reason
        args.baseline_per_min = baseline
        args.retry_infra = 0 if args.parallel == 24 else 1
        print(f"Starting services for {len(cells)} cells ({args.parallel} environments).", flush=True)
        with ExitStack() as resources:
            start_services(out, options, args, resources)
            print("Qwen and shared tools ready. Starting 20-turn rollout.", flush=True)
            if run_manifest(args, cells, manifest):
                args.parallel = args.fallback_parallel
                args.fallback_reason = (read_result(qwen / "progress.json").get("fallback_reason")
                                        or "retry_unfinished_infrastructure_failures")
                args.retry_infra = 1
                print("Resuming unfinished cells at 16 environments.", flush=True)
                if run_manifest(args, cells, manifest):
                    raise RuntimeError("unfinished cells remain after infrastructure retries")

    # Import after the rollout so resuming a completed collection can rerun only review.
    from simplevla.sft.review_turns import write_review

    write_review(qwen, cells, existing, options.sft217.parent / "train.jsonl", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sft217", type=Path, default=DATA / "002_sft_v2_217/episodes.jsonl")
    parser.add_argument("--previous", type=Path, default=DATA / "1126_sft_200/qwen")
    parser.add_argument("--qwen-checkpoint", type=Path, default=ROOT / "disk1/models/Qwen3.8-27B")
    parser.add_argument("--plan-only", action="store_true")
    options = parser.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (out / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = out / "status.json"
        if not options.plan_only:
            write_json(status, {"status": "running", "pid": os.getpid()})
        try:
            run(options, out)
        except (Exception, KeyboardInterrupt) as exc:
            if not options.plan_only:
                write_json(status, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt)
                                    else "failed", "error": str(exc)})
            raise
        if not options.plan_only:
            write_json(status, {"status": "complete"})


if __name__ == "__main__":
    main()
