"""Prepare and run the 1126 LIBERO candidate collection for manual SFT selection."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from simplevla.eval.contract import ROOT, latest_result, read_cells, read_result, write_json
from simplevla.eval.prepare_eval_data import STANDARD, build_cells, manifest_bytes
from simplevla.eval.run_jobs import add_run_options, run_manifest, validate_run_options
from simplevla.eval.serve import check_endpoints, stop_owned
from simplevla.eval.summarize import summarize, write_episode_index
from simplevla.sft.data import reserved_task


SUITES = (*STANDARD, "libero_90")


def task(cell):
    return cell.suite, cell.task_id


def available_cells(existing, *, shuffle_seed=1126):
    used = {row["init_sha256"] for row in existing}
    cells, _ = build_cells("libero", SUITES, init_ids="0-39,44-49")
    validation = read_cells(ROOT / "simplevla/sft/data/libero160.tsv")
    used.update(cell.init_sha256 for cell in validation)
    buckets = defaultdict(list)
    rng = random.Random(shuffle_seed)
    rng.shuffle(cells)
    for cell in cells:
        if cell.init_sha256 not in used:
            buckets[task(cell)].append(cell)
            used.add(cell.init_sha256)
    if len(buckets) != 130:
        raise ValueError(f"expected 130 tasks with available states, found {len(buckets)}")
    return buckets


def qwen_plan(buckets, existing):
    v1 = Counter((row["suite"], row["task_id"]) for row in existing)
    core = sorted((key for key in buckets if key[0] in STANDARD),
                  key=lambda key: (v1[key], STANDARD.index(key[0]), key[1]))
    extended = sorted(key for key in buckets if key[0] == "libero_90")
    quotas = dict.fromkeys(core, 10)
    for _ in range(240):
        key = min(core, key=lambda key: v1[key] + quotas[key])
        quotas[key] += 1
    quotas.update(dict.fromkeys(extended, 4))
    if any(len(buckets[key]) < quota for key, quota in quotas.items()):
        raise ValueError("too few unique initial states for the rollout quotas")
    cells = []
    for index in range(max(quotas.values())):
        for key in (*core, *extended):
            if index < quotas[key]:
                cells.append(buckets[key][index])
    return cells


def plan_file(path, cells):
    data = manifest_bytes(cells)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen manifest differs: {path}")
    else:
        with path.open("xb") as output:
            output.write(data)
    return data


def write_coverage(out, buckets, existing, qwen, sol=()):
    v1 = Counter((row["suite"], row["task_id"]) for row in existing)
    stats = {}
    for stage, cells in (("qwen", qwen), ("sol", sol)):
        accum = defaultdict(Counter)
        for cell in cells:
            row = latest_result(out / stage, cell)
            counts = accum[task(cell)]
            counts["planned"] += 1
            counts["valid"] += row.get("valid") is True
            counts["success"] += row.get("success_at_stop") is True
        stats[stage] = accum
    rows = [
        {"suite": suite, "task_id": index, "sft73": v1[suite, index],
         "qwen": dict(stats["qwen"][suite, index]), "sol": dict(stats["sol"][suite, index]),
         "legacy_libero90_holdout": reserved_task("libero", suite, index)}
        for suite, index in sorted(buckets, key=lambda key: (SUITES.index(key[0]), key[1]))
    ]
    write_json(out / "coverage.json", rows)
    return rows


def sol_plan(buckets, coverage, qwen):
    qwen_states = {cell.init_sha256 for cell in qwen}
    ordered = sorted(coverage, key=lambda row: (
        row["suite"] == "libero_90", row["sft73"] + row["qwen"]["success"],
        SUITES.index(row["suite"]), row["task_id"],
    ))
    selected = []
    for row in ordered:
        count = row["sft73"] + row["qwen"]["success"]
        if count >= 2:
            continue
        key = row["suite"], row["task_id"]
        fresh = (cell for cell in buckets[key] if cell.init_sha256 not in qwen_states)
        for _, cell in zip(range(2 - count), fresh):
            selected.append(cell)
    return selected


def evaluation_args(folder, parallel, planner, effort=None):
    parser = argparse.ArgumentParser(add_help=False)
    add_run_options(parser)
    args = parser.parse_args([
        "--out", str(folder), "--policy", "harness", "--parallel", str(parallel),
        "--max-turns", "20", "--harness-version", "2", "--planner", planner, "--record-video",
        *(["--reasoning-effort", effort, "--render-gpus", "0,2",
           "--openpi-ports", "8221,8222,8223"] if effort else []),
    ])
    validate_run_options(args)
    return args


def start_services(out, options, args, resources):
    directory = args.out.resolve() / "services"
    index = 0
    while directory.with_name(f"services-{index:02d}").exists():
        index += 1
    directory = directory.with_name(f"services-{index:02d}")
    host = ROOT.parent
    command = [
        sys.executable, "-m", "simplevla.eval.serve", "--planner", args.planner,
        "--openpi-root", str(host / "openpi-main"),
        "--pi-checkpoint", str(Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_libero"),
        "--logs", str(directory),
    ]
    if args.planner == "codex":
        command.extend(("--pi-gpus", "1,3,5"))
    else:
        command.extend((
            "--vllm-python", str(host / "miniconda3/envs/qwen35-vllm/bin/python"),
            "--qwen-checkpoint", str(options.qwen_checkpoint.resolve()),
            "--flashinfer-py311-overlay",
        ))
    log = out / f"{args.out.name}-services-{index:02d}.log"
    with log.open("x") as output:
        service = subprocess.Popen(
            command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        )
    resources.callback(stop_owned, service)
    deadline = time.monotonic() + 620
    while True:
        if service.poll() is not None:
            raise RuntimeError(f"service launcher failed, see {log}")
        try:
            check_endpoints(args, timeout=3)
            return
        except (OSError, ValueError, TimeoutError) as exc:
            if time.monotonic() > deadline:
                raise RuntimeError(f"services did not become ready: {exc}") from exc
            time.sleep(2)


def run_sol(out, options, cells):
    sol = out / "sol"
    sol.mkdir(exist_ok=True)
    (sol / "libero").mkdir(exist_ok=True)
    plan_file(sol / "manifest.tsv", cells)
    core = [cell for cell in cells if cell.suite != "libero_90"]
    extended = [cell for cell in cells if cell.suite == "libero_90"]
    core_only = (sol / "core-only.json").is_file()
    if core_only:
        extended = []
    pilot = extended[:10]
    remaining = extended[10:]
    route_path = sol / "routing.json"
    route = {
        "planner": "gpt-6.2-sol", "parallel": options.sol_parallel, "core_effort": "high",
        "core_planned": len(core), "pilot_effort": "low", "pilot_planned": len(pilot),
        "low_minimum_success_rate": 0.30, "libero90_remaining": len(remaining),
    }
    if core_only:
        route.update(scope="core-only", libero90_excluded=len(cells) - len(core))

    def run_phase(name, subset, effort):
        if not subset:
            return True
        route["active_phase"] = name
        write_json(route_path, route)
        folder = sol / "stages" / name
        folder.mkdir(parents=True, exist_ok=True)
        # Share episode artifacts with earlier attempts and the aggregate index.
        episodes = folder / "libero"
        if not episodes.is_symlink():
            episodes.symlink_to(sol / "libero", target_is_directory=True)
        args = evaluation_args(folder, options.sol_parallel, "codex", effort)
        manifest = manifest_bytes(subset)
        print(f"Sol {name}: {len(subset)} cells, {options.sol_parallel} environments.", flush=True)
        if run_manifest(args, subset, manifest):
            print(f"Retrying unfinished infrastructure failures in {name}.", flush=True)
            return run_manifest(args, subset, manifest) == 0
        return True

    route["active_phase"] = "starting-services"
    write_json(route_path, route)
    args = evaluation_args(sol, options.sol_parallel, "codex", "high")
    with ExitStack() as resources:
        start_services(out, options, args, resources)
        core_done = run_phase("core-high", core, "high")
        extended_done = True
        if not core_only:
            if not run_phase("libero90-low-pilot", pilot, "low"):
                raise RuntimeError("Sol Low pilot needs valid results before choosing the effort")
            successes = sum(latest_result(sol, cell).get("success_at_stop") is True for cell in pilot)
            effort = "low" if not pilot or successes / len(pilot) >= 0.30 else "high"
            route.update(pilot_successes=successes, remaining_effort=effort)
            print(f"Sol Low pilot: {successes}/{len(pilot)} strict successes. Remaining LIBERO-90: {effort}.",
                  flush=True)
            extended_done = run_phase(f"libero90-{effort}", remaining, effort)
    route["active_phase"] = "complete" if core_done and extended_done else "incomplete"
    write_json(route_path, route)
    effective_cells = core if core_only else cells
    write_json(sol / "summary.json", summarize(effective_cells, sol))
    write_episode_index(sol, effective_cells)
    if not core_done or not extended_done:
        raise RuntimeError("Sol stage has unfinished cells after infrastructure retries")


def run(options, out):
    existing = [json.loads(line) for line in options.sft73.read_text().splitlines()]
    if len(existing) != 73:
        raise ValueError(f"expected 73 existing trajectories, found {len(existing)}")
    buckets = available_cells(existing)
    qwen = qwen_plan(buckets, existing)
    assert len(qwen) == 1000
    qwen_manifest = plan_file(out / "qwen.tsv", qwen)
    write_coverage(out, buckets, existing, qwen)
    print("Planned 1000 Qwen cells across 130 tasks (640 core, 360 LIBERO-90).", flush=True)
    qwen_args = evaluation_args(out / "qwen", options.parallel, "chat")
    qwen_summary = read_result(out / "qwen/summary.json")
    if qwen_summary.get("valid") != len(qwen):
        with ExitStack() as resources:
            start_services(out, options, qwen_args, resources)
            print("Qwen and shared tools ready. Starting 20-turn rollout.", flush=True)
            if run_manifest(qwen_args, qwen, qwen_manifest):
                raise RuntimeError("Qwen stage has unfinished cells. Resume to retry infrastructure failures.")
    coverage = write_coverage(out, buckets, existing, qwen)
    sol_path = out / "sol.tsv"
    sol = read_cells(sol_path) if sol_path.is_file() else sol_plan(buckets, coverage, qwen)
    if sol:
        plan_file(sol_path, sol)
        try:
            run_sol(out, options, sol)
        finally:
            if (out / "sol/core-only.json").is_file():
                sol = [cell for cell in sol if cell.suite != "libero_90"]
            write_coverage(out, buckets, existing, qwen, sol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sft73", type=Path,
                        default=ROOT / "disk1/data/001_sft_v1_73/episodes.jsonl")
    parser.add_argument("--qwen-checkpoint", type=Path, default=ROOT / "disk1/models/Qwen3.8-27B")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--sol-parallel", type=int, default=6)
    options = parser.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (out / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = out / "status.json"
        write_json(status, {"status": "running", "pid": os.getpid()})
        try:
            run(options, out)
        except (Exception, KeyboardInterrupt) as exc:
            write_json(status, {"status": "interrupted" if isinstance(exc, KeyboardInterrupt)
                                else "failed", "error": str(exc)})
            raise
        write_json(status, {"status": "complete"})


if __name__ == "__main__":
    main()
