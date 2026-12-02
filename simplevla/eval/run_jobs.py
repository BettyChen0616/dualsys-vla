"""Run a frozen TSV manifest in parallel with per-episode artifacts and resume."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import math
import os
import signal
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import time

from simplevla.eval.contract import ROOT, latest_result, read_cells, read_result, write_json
from simplevla.eval.summarize import summarize, write_episode_index


def control_step_limit(args, cell):
    long_limit = getattr(args, "long_max_steps", None)
    if long_limit is not None and cell.suite in {
        "libero_10", "libero_90", "libero_10_swap", "libero_10_task",
    }:
        return long_limit
    return args.max_steps


def sample_resources(peaks):
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
        for line in output.splitlines():
            gpu, memory, util = [part.strip() for part in line.split(",")]
            counters = peaks.setdefault(gpu, {"memory_mib": 0, "util_percent": 0})
            counters["memory_mib"] = max(counters["memory_mib"], int(memory))
            if util.isdecimal():
                counters["util_percent"] = max(counters["util_percent"], int(util))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass


def run_cell(cell, args, slots):
    gpu, port = slots.get()
    try:
        directory = args.out / cell.key
        previous = [
            int(path.stem.removeprefix("attempt-"))
            for path in directory.glob("attempt-*")
            if path.stem.removeprefix("attempt-").isdecimal()
        ]
        next_id = max(previous, default=-1) + 1
        for attempt in range(next_id, next_id + args.retry_infra + 1):
            out = args.out / cell.key / f"attempt-{attempt:06d}"
            out.parent.mkdir(parents=True, exist_ok=True)
            module = ("simplevla.harness_v4.rollout" if getattr(args, "harness_version", 1) == 4
                      else "simplevla.harness.rollout")
            command = [
                sys.executable, "-m", module, "--strategy", args.strategy,
                "--benchmark", cell.benchmark, "--suite", cell.suite, "--task", str(cell.task_id),
                "--init-id", str(cell.init_id), "--seed", str(cell.seed), "--model", args.model,
                "--planner-url", args.planner_url, "--sam-url", args.sam_url,
                "--vla-backend", args.vla_backend, "--rpent-vla-url", args.rpent_vla_url,
                "--openpi-host", args.openpi_host, "--openpi-port", str(port),
                "--max-steps", str(control_step_limit(args, cell)), "--max-turns", str(args.max_turns),
                "--episode-seconds", str(args.episode_seconds), "--out", str(out),
            ]
            if cell.init_sha256:
                command.extend(("--init-sha256", cell.init_sha256))
            if getattr(args, "initial_state_bank", None):
                command.extend(("--initial-state-bank", str(args.initial_state_bank)))
            if getattr(args, "final_step_check", False):
                command.append("--final-step-check")
            if getattr(args, "external_limits", False):
                command.append("--external-limits")
            if getattr(args, "harness_version", 1) != 1:
                command.extend(("--harness-version", str(args.harness_version)))
            if getattr(args, "harness_version", 1) == 4:
                command.extend(("--behavior-profile", getattr(args, "behavior_profile", None) or "h1"))
            if getattr(args, "planner", "chat") != "chat":
                command.extend(("--planner", args.planner))
            if getattr(args, "reasoning_effort", None):
                command.extend(("--reasoning-effort", args.reasoning_effort))
            if args.record_video:
                command.append("--record-video")
            env = os.environ.copy()
            env.update({
                "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": gpu,
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "rpent"), env.get("PYTHONPATH")))),
            })
            start = time.monotonic()
            log = out.with_suffix(".log")
            failure = ""
            cancelled = False
            with log.open("x", encoding="utf-8") as output:
                try:
                    finished = subprocess.run(
                        command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                        timeout=args.episode_seconds + 90, check=False,
                    )
                    if finished.returncode:
                        failure = f"episode process exited {finished.returncode}"
                        cancelled = finished.returncode in {-signal.SIGTERM, -signal.SIGINT}
                except subprocess.TimeoutExpired:
                    failure = "episode process exceeded its hard timeout"
            result = read_result(out / "result.json")
            if result.get("valid") is True:
                return cell.key, result
            if result.get("valid") is not False:
                out.mkdir(exist_ok=True)
                result = {"valid": False, "reason": "infra_error",
                          "error": failure or "episode produced no result"}
                write_json(out / "result.json", result)
            print(f"{cell.key} infra_error ({time.monotonic() - start:.1f}s): "
                  f"{result.get('error', failure)}", flush=True)
            if cancelled:
                # A shutdown signal must not launch replacement environments during teardown.
                return cell.key, result
        return cell.key, result
    finally:
        slots.put((gpu, port))


class ParallelMonitor:
    """Track sustained throughput and downgrade once, then drain excess workers."""

    def __init__(self, baseline, fallback, total, reason=None):
        self.baseline = baseline
        self.fallback = fallback
        self.started = self.last_valid = time.monotonic()
        self.next_rate_check = self.started + 20 * 60
        self.recent = deque()
        self.slow_windows = 0
        self.total = total
        self.reason = reason

    def record(self, now, result):
        if result.get("valid") is True:
            self.last_valid = now
            self.recent.append(now)

    def fallback_reason(self, now, queued, result_timeout):
        while self.recent and self.recent[0] < now - 15 * 60:
            self.recent.popleft()
        if self.reason or queued == 0:
            return None
        if result_timeout:
            return "episode_hard_timeout"
        if now - self.last_valid >= 7 * 60:
            return "no_valid_episode_for_7_minutes"
        if queued >= self.fallback and now >= self.next_rate_check:
            self.next_rate_check = now + 5 * 60
            rate = len(self.recent) / 15
            self.slow_windows = self.slow_windows + 1 if rate < 0.9 * self.baseline else 0
            if self.slow_windows >= 2:
                return f"sustained_throughput_{rate:.2f}_per_min"
        return None


def run_pending(args, pending, slots, peaks, monitor):
    limit = args.parallel
    completed = finished = 0
    queued = deque(pending)
    next_report = 0
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = set()
        while queued or futures:
            while queued and len(futures) < limit:
                futures.add(pool.submit(run_cell, queued.popleft(), args, slots))
            done, futures = wait(futures, timeout=2, return_when=FIRST_COMPLETED)
            sample_resources(peaks)
            now = time.monotonic()
            result_timeout = False
            for future in done:
                key, result = future.result()
                finished += 1
                completed += result.get("valid") is True
                if monitor:
                    monitor.record(now, result)
                    result_timeout |= "hard timeout" in result.get("error", "")
                print(f"{key} {result.get('reason')} steps={result.get('steps', '-')}", flush=True)
            if monitor:
                reason = monitor.fallback_reason(now, len(queued), result_timeout)
                if reason:
                    limit = monitor.fallback
                    monitor.reason = reason
                    print(f"Parallelism reduced to {limit}: {reason}", flush=True)
                if now >= next_report or reason or not (queued or futures):
                    next_report = now + 10
                    elapsed = now - monitor.started
                    write_json(args.out / "progress.json", {
                        "target_parallel": limit, "active": len(futures), "queued": len(queued),
                        "valid": monitor.total - len(pending) + completed,
                        "planned": monitor.total, "infra_errors_this_pass": finished - completed,
                        "wall_s_this_pass": round(elapsed, 3),
                        "new_valid_per_min": round(completed * 60 / elapsed, 3) if elapsed else 0,
                        "fallback_reason": monitor.reason,
                    })
    return completed


def evaluate(args, cells):
    from simplevla.eval.serve import check_endpoints, openpi_ports

    pending = [cell for cell in cells if latest_result(args.out, cell).get("valid") is not True]
    if pending:
        check_endpoints(args, timeout=15)
    devices = args.render_gpus.split(",")
    ports = openpi_ports(args)
    slots = SimpleQueue()
    for index in range(args.parallel):
        slots.put((devices[index % len(devices)], ports[index % len(ports)]))
    start = time.monotonic()
    peaks = {}
    sample_resources(peaks)
    baseline_memory = {gpu: item["memory_mib"] for gpu, item in peaks.items()}
    fallback = getattr(args, "fallback_parallel", None)
    monitor = ParallelMonitor(args.baseline_per_min, fallback, len(cells),
                              getattr(args, "fallback_reason", None)) if fallback else None
    completed = run_pending(args, pending, slots, peaks, monitor) if pending else 0
    elapsed = time.monotonic() - start
    summary = summarize(cells, args.out)
    summary["invocation"] = {
        "parallel": args.parallel, "render_gpus": devices, "resumed_valid": len(cells) - len(pending),
        "new_valid": completed, "wall_s": round(elapsed, 3),
        "episodes_per_min": round(completed / elapsed * 60, 3) if pending else None,
        "gpu_baseline_memory_mib": baseline_memory, "gpu_sampled_peak": peaks,
    }
    if monitor:
        summary["invocation"].update(
            final_parallel=fallback if monitor.reason else args.parallel,
            fallback_reason=monitor.reason,
        )
    write_json(args.out / "summary.json", summary)
    write_episode_index(args.out, cells)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(summary["valid"] != summary["planned"])


def add_run_options(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", "--strategy", dest="strategy",
                        choices=("pi05", "harness"), required=True)
    parser.add_argument("--model", help="served vLLM model ID for harness evaluation")
    parser.add_argument("--behavior-profile", choices=("h1", "h4"),
                        help="framework v4 behavior; default h1 (H1 controllers and planner contract)")
    parser.add_argument("--planner", choices=("chat", "codex"), default="chat")
    parser.add_argument("--harness-version", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--planner-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--sam-url", default="http://127.0.0.1:8114")
    parser.add_argument("--vla-backend", choices=("openpi", "rpent"), default="openpi")
    parser.add_argument("--openpi-host", default="127.0.0.1")
    parser.add_argument("--openpi-port", type=int, default=8221)
    parser.add_argument("--openpi-ports", default="", help="comma-separated OpenPI replica ports")
    parser.add_argument("--rpent-vla-url", default="http://127.0.0.1:8220")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--render-gpus", default="4,5")
    parser.add_argument("--retry-infra", type=int, default=1)
    parser.add_argument("--initial-state-bank", type=Path,
                        help="verified CaPtain PRO frozen-state directory")
    parser.add_argument("--max-turns", type=int,
                        help="default: framework v4 20, legacy harnesses 30")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--long-max-steps", type=int,
                        help="limit for libero_10, libero_90 and PRO libero_10 slices; framework v4 default 600")
    termination = parser.add_mutually_exclusive_group()
    termination.add_argument("--final-step-check", action="store_true",
                        help="allow one read-only final decision after the control-step limit")
    termination.add_argument("--external-limits", action="store_true",
                             help="ordinary planner input with one read-only decision at step/turn limits")
    parser.add_argument("--episode-seconds", type=float, default=600)
    parser.add_argument("--record-video", action="store_true",
                        help="store front and wrist views as a synchronized MP4 per episode")


def validate_run_options(args):
    framework_v4 = getattr(args, "harness_version", 1) == 4
    if args.max_turns is None:
        args.max_turns = 20 if framework_v4 else 30
    if framework_v4:
        if args.strategy != "harness" or getattr(args, "final_step_check", False):
            raise ValueError("Framework v4 requires harness; prompted final checks are unsupported")
        args.behavior_profile = getattr(args, "behavior_profile", None) or "h1"
        if getattr(args, "long_max_steps", None) is None:
            args.long_max_steps = 600
        if args.behavior_profile == "h4":
            args.external_limits = True
    elif getattr(args, "behavior_profile", None) is not None:
        raise ValueError("--behavior-profile requires --harness-version 4")
    if args.model is None:
        if args.strategy == "harness":
            args.model = "gpt-6.2-sol" if getattr(args, "planner", "chat") == "codex" else "qwen3.8-27b"
        else:
            args.model = "pi05_libero" if args.vla_backend == "openpi" else "rpent-pi05"
    if not all(value > 0 for value in (args.parallel, args.max_turns, args.max_steps)) or (
        args.retry_infra < 0 or args.episode_seconds <= 0 or not math.isfinite(args.episode_seconds)
    ):
        raise ValueError("invalid parallelism, budget or retry count")
    if not all(gpu.isdecimal() for gpu in args.render_gpus.split(",")):
        raise ValueError("--render-gpus must be a comma-separated list of EGL device indices")
    if getattr(args, "long_max_steps", None) is not None and args.long_max_steps <= 0:
        raise ValueError("--long-max-steps must be positive")
    if getattr(args, "final_step_check", False) and args.strategy != "harness":
        raise ValueError("--final-step-check requires the harness strategy")
    if getattr(args, "external_limits", False):
        if args.strategy != "harness" or getattr(args, "final_step_check", False):
            raise ValueError("--external-limits requires harness and excludes --final-step-check")


def run_manifest(args, cells, manifest):
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        keys = (
            "strategy", "model", "planner_url", "sam_url", "vla_backend", "openpi_host",
            "openpi_port", "openpi_ports", "rpent_vla_url", "max_turns", "max_steps",
            "episode_seconds",
        )
        config = {key: getattr(args, key) for key in keys}
        if getattr(args, "harness_version", 1) == 4:
            # Never resume an old H4 directory under the new default H1 behavior.
            config["behavior_profile"] = getattr(args, "behavior_profile", None) or "h1"
        for key, default in (("planner", "chat"), ("harness_version", 1), ("reasoning_effort", None),
                             ("long_max_steps", None), ("final_step_check", False),
                             ("external_limits", False)):
            value = getattr(args, key, default)
            if value != default:
                config[key] = value
        if args.record_video:
            config["record_video"] = True
        if getattr(args, "initial_state_bank", None):
            args.initial_state_bank = args.initial_state_bank.resolve()
            config["initial_state_bank"] = str(args.initial_state_bank)
            config["initial_state_bank_sha256"] = hashlib.sha256(
                (args.initial_state_bank / "contract.json").read_bytes()
            ).hexdigest()
        config["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        saved = args.out / "run.json"
        if saved.is_file() and read_result(saved) != config:
            raise ValueError("this run directory belongs to different evaluation settings")
        (args.out / "manifest.tsv").write_bytes(manifest)
        write_json(saved, config)
        return evaluate(args, cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    add_run_options(parser)
    args = parser.parse_args()
    try:
        validate_run_options(args)
        data = args.manifest.read_bytes()
        return run_manifest(args, read_cells(args.manifest, data), data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
