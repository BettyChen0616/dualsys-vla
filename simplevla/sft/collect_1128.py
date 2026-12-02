"""Frozen harness-v3 collection; stops at the user's candidate-selection boundary."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from zoneinfo import ZoneInfo

from simplevla.eval.contract import ROOT, latest_attempt, latest_result, read_cells, read_result, write_json
from simplevla.eval.run_jobs import run_manifest, validate_run_options
from simplevla.eval.summarize import summarize, write_episode_index
from simplevla.sft.collect import SUITES, available_cells, evaluation_args, plan_file, start_services
from simplevla.sft.data import reserved_task
from simplevla.sft.review_v3 import collection_review, prepare_legacy, read_turns


QUOTAS = dict(zip(SUITES, (200, 320, 300, 400, 780), strict=True))
PRIORITY = {("libero_object", 6), ("libero_goal", 9),
            *(("libero_10", t) for t in (0, 1, 3, 8, 9))}


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def make_plan(existing, seen):
    buckets = available_cells(existing, shuffle_seed=1128)
    counts = Counter((e["suite"], e["task_id"]) for e in existing)
    quotas = {}
    for key, cells in buckets.items():
        cells.sort(key=lambda c: c.init_sha256 in seen)
        if len(cells) < 8:
            raise ValueError(f"coverage floor unavailable for {key}")
        quotas[key] = 8
    for suite, target in QUOTAS.items():
        keys = sorted(k for k in buckets if k[0] == suite)
        for _ in range(target - sum(quotas[k] for k in keys)):
            eligible = [k for k in keys if quotas[k] < len(buckets[k])
                        and not reserved_task("libero", *k)]
            if not eligible:
                raise ValueError(f"insufficient unique states for {suite}")
            key = min(eligible, key=lambda k: (
                (counts[k] + quotas[k]) / (3 if k in PRIORITY else 1), k))
            quotas[key] += 1
    order = sorted(buckets, key=lambda k: (k not in PRIORITY, counts[k], SUITES.index(k[0]), k[1]))
    cells = [buckets[k][i] for i in range(max(quotas.values())) for k in order if i < quotas[k]]
    if len(cells) != 2000 or len({c.init_sha256 for c in cells}) != 2000:
        raise ValueError("expected 2,000 distinct states")
    if any(c.init_id in {40, 41, 42, 43} for c in cells):
        raise ValueError("held-out initial state")
    return cells, quotas


def freeze_source(out):
    files = sorted((ROOT / "simplevla").rglob("*.py"))
    fingerprints = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in files if "logs" not in p.parts and "__pycache__" not in p.parts}
    saved = out / "source_manifest.json"
    if saved.exists() and read_result(saved) != fingerprints:
        raise ValueError("source changed since this collection was frozen; use a new revision directory")
    if not saved.exists():
        for name in fingerprints:
            dest = out / "source_snapshot" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
        write_json(saved, fingerprints)


def smoke_cells(cells):
    selected = []
    for suite, quota in zip(SUITES, (4, 4, 6, 10, 8), strict=True):
        seen = set()
        for cell in cells:
            if cell.suite == suite and cell.task_id not in seen:
                selected.append(cell)
                seen.add(cell.task_id)
                if len(seen) == quota:
                    break
    assert len(selected) == 32
    return selected


def check_smoke(out, cells):
    errors, counts = [], Counter()
    for cell in cells:
        folder, result = latest_attempt(out / "qwen", cell)
        if not result.get("valid"):
            errors.append(f"{cell.key}: invalid episode")
            continue
        counts["valid"] += 1
        counts["successes"] += result.get("success_at_stop") is True
        counts["protocol_errors"] += result.get("protocol_errors", 0)
        counts["metadata_errors"] += result.get("decision_format_errors", 0) + result.get("goal_update_errors", 0)
        turns = read_turns(folder)
        counts["turns"] += len(turns)
        for turn in turns:
            ctx = turn["context"]
            if ctx.get("harness_version") != 3:
                errors.append(f"{cell.key}: wrong harness version")
            for item in turn["images"]:
                match = re.search(r"observation (\d+)", item["label"])
                if not (folder / item["path"]).is_file() or not match or int(match[1]) > ctx["current_observation"]["observation_id"]:
                    errors.append(f"{cell.key}: missing/future observation")
            if turn.get("arguments") is not None and turn.get("tool") in {"move_to", "vla"}:
                feedback = turn["receipt"].get("action_feedback", {})
                if (not feedback or feedback["missing_fields"] or
                    feedback["before_observation_id"] != ctx["current_observation"]["observation_id"] or
                    feedback["after_observation_id"] != turn["result_observation_id"]):
                    errors.append(f"{cell.key}: incomplete/misaligned feedback")
            for recent in ctx["recent_turns"]:
                feedback = recent["receipt"].get("action_feedback")
                if feedback and feedback["after_observation_id"] > ctx["current_observation"]["observation_id"]:
                    errors.append(f"{cell.key}: future feedback")
        try:
            video = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,pix_fmt", "-of", "json", str(folder / "episode.mp4")], text=True))
            stream = video["streams"][0]
            if stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p":
                raise ValueError("expected H.264/yuv420p")
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            errors.append(f"{cell.key}: video check failed: {exc}")
    for key in ("protocol_errors", "metadata_errors"):
        if counts[key] / max(1, counts["turns"]) > 0.02:
            errors.append(f"{key} exceeds 2% of smoke turns")
    if not counts["successes"]:
        errors.append("no successful smoke episode; inspect before collecting")
    report = {"checked_at": stamp(), "passed": not errors, **counts, "errors": errors,
              "note": "Engineering gate only; semantic quality requires visual review."}
    write_json(out / "smoke_gate.json", report)
    if errors:
        raise RuntimeError(f"smoke gate failed: {errors[:4]}")


def run(options, out):
    if options.revision:
        return run_revision(options, out)
    existing = [json.loads(s) for s in (options.existing / "episodes.jsonl").read_text().splitlines()]
    if len(existing) != 501:
        raise ValueError("expected the approved 501-episode source")
    seen = set()
    for path in options.previous:
        seen.update(c.init_sha256 for c in read_cells(path))
    cells, quotas = make_plan(existing, seen)
    manifest = plan_file(out / "qwen.tsv", cells)
    plan = {"planned": len(cells), "by_suite": QUOTAS, "harness_version": 3,
            "parallel": 16, "max_turns": 20, "max_steps": 400, "episode_seconds": 600,
            "held_out_init_ids": [40, 41, 42, 43], "existing_501_overlap": 0,
            "prior_campaign_revisits": sum(c.init_sha256 in seen for c in cells),
            "requires_user_selection_before_sft": True,
            "task_quotas": [{"suite": s, "task_id": t, "planned": n,
                             "eligible_for_sft": not reserved_task("libero", s, t)}
                            for (s, t), n in sorted(quotas.items())]}
    write_json(out / "plan.json", plan)
    if options.plan_only:
        print(json.dumps({k: v for k, v in plan.items() if k != "task_quotas"}), flush=True)
        return
    freeze_source(out)
    prepare_legacy(options.existing.resolve(), out / "legacy501")
    qwen, smoke = out / "qwen", out / "smoke"
    qwen.mkdir(exist_ok=True)
    smoke.mkdir(exist_ok=True)
    (qwen / "libero").mkdir(exist_ok=True)
    if not (smoke / "libero").exists():
        (smoke / "libero").symlink_to(qwen / "libero", target_is_directory=True)
    pilot = smoke_cells(cells)
    pilot_manifest = plan_file(smoke / "manifest.tsv", pilot)
    with ExitStack() as resources:
        args = evaluation_args(qwen, 16, "chat")
        args.harness_version = 3
        write_json(out / "status.json", {"status": "starting_services", "pid": os.getpid(), "at": stamp()})
        start_services(out, options, args, resources)
        if not read_result(out / "smoke_gate.json").get("passed"):
            write_json(out / "status.json", {"status": "smoke", "pid": os.getpid(), "at": stamp()})
            args.out = smoke
            if run_manifest(args, pilot, pilot_manifest):
                raise RuntimeError("smoke contains unresolved infrastructure failures")
            check_smoke(out, pilot)
        freeze_source(out)
        write_json(out / "status.json", {"status": "collecting", "pid": os.getpid(), "at": stamp(), "planned": 2000})
        args.out = qwen
        if run_manifest(args, cells, manifest):
            if run_manifest(args, cells, manifest):
                raise RuntimeError("collection has unresolved infrastructure failures")
    collection_review(out, cells)
    write_json(out / "status.json", {"status": "awaiting_user_selection", "at": stamp(),
                                     "planned": 2000, "sft_started": False})


def run_revision(options, out):
    """Resume only unfinished cells, retaining immutable historical run settings."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", options.revision):
        raise ValueError("revision must contain only lowercase letters, digits and hyphens")
    if not read_result(out / "smoke_gate.json").get("passed"):
        raise ValueError("a revision requires an existing collection with a passed smoke gate")
    all_cells = read_cells(out / "qwen.tsv")
    if len(all_cells) != 2000:
        raise ValueError("expected the original frozen 2,000-cell manifest")
    revision = out / "revisions" / options.revision
    revision.mkdir(parents=True, exist_ok=True)
    freeze_source(revision)
    manifest_path = revision / "pending.tsv"
    if not manifest_path.exists():
        pending = [c for c in all_cells if latest_result(out / "qwen", c).get("valid") is not True]
        if not pending:
            raise ValueError("collection is already complete")
        plan_file(manifest_path, pending)
    cells = read_cells(manifest_path)
    manifest = manifest_path.read_bytes()
    stage = revision / "qwen"
    stage.mkdir(exist_ok=True)
    episodes = stage / "libero"
    if not episodes.exists():
        episodes.symlink_to(out / "qwen/libero", target_is_directory=True)
    if episodes.resolve() != (out / "qwen/libero").resolve():
        raise ValueError("revision artifacts must share the original episode directory")
    args = evaluation_args(stage, 16, "chat")
    args.harness_version = 3
    args.long_max_steps = options.long_max_steps
    args.final_step_check = options.final_step_check
    args.external_limits = options.external_limits
    validate_run_options(args)
    settings = {
        "revision": options.revision, "parent": str(out), "planned": len(cells),
        "collection_total": len(all_cells), "preserved_valid": len(all_cells) - len(cells),
        "max_steps": args.max_steps, "long_max_steps": args.long_max_steps,
        "long_suites": ["libero_10", "libero_90"], "max_turns": args.max_turns,
        "final_step_check": args.final_step_check, "episode_seconds": args.episode_seconds,
        "parallel": args.parallel, "requires_user_selection_before_sft": True,
    }
    if args.external_limits:
        settings["termination_mode"] = "ordinary_external_limits"
    saved = revision / "plan.json"
    if saved.exists() and read_result(saved) != settings:
        raise ValueError("revision settings changed; use a new revision name")
    write_json(saved, settings)
    with ExitStack() as resources:
        status = {"pid": os.getpid(), "revision": options.revision, "planned": len(all_cells)}
        write_json(out / "status.json", {**status, "status": "starting_services", "at": stamp()})
        start_services(revision, options, args, resources)
        write_json(out / "status.json", {**status, "status": "collecting", "at": stamp()})
        if run_manifest(args, cells, manifest) and run_manifest(args, cells, manifest):
            raise RuntimeError("revision has unresolved infrastructure failures")
    # Aggregate outcomes remain available at the original collection location.
    summary = summarize(all_cells, out / "qwen")
    summary["configuration_note"] = "Mixed collection revisions; inspect each episode config.json."
    summary["latest_revision"] = options.revision
    write_json(out / "qwen/summary.json", summary)
    write_episode_index(out / "qwen", all_cells)
    collection_review(out, all_cells)
    write_json(out / "status.json", {"status": "awaiting_user_selection", "at": stamp(),
                                     "revision": options.revision, "planned": 2000, "sft_started": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--existing", type=Path, default=ROOT / "disk1/data/003_sft_v3_501")
    parser.add_argument("--previous", type=Path, nargs="*", default=[
        ROOT / "disk1/data/1126_sft_200/qwen/manifest.tsv",
        ROOT / "disk1/data/1127_sft_500/qwen/manifest.tsv"])
    parser.add_argument("--qwen-checkpoint", type=Path, default=ROOT / "disk1/models/Qwen3.8-27B")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--revision", help="resume unfinished cells under a separately frozen configuration")
    parser.add_argument("--long-max-steps", type=int)
    termination = parser.add_mutually_exclusive_group()
    termination.add_argument("--final-step-check", action="store_true")
    termination.add_argument("--external-limits", action="store_true")
    args = parser.parse_args()
    if args.revision and args.plan_only:
        parser.error("--revision cannot be combined with --plan-only")
    if (args.long_max_steps is not None or args.final_step_check or args.external_limits) and not args.revision:
        parser.error("budget changes require --revision to preserve the original collection settings")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (out / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args, out)
        except (Exception, KeyboardInterrupt) as exc:
            write_json(out / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt)
                                            else "failed", "at": stamp(), "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
