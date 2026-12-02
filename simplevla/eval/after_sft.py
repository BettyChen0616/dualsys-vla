"""Wait for a completed SFT run, then evaluate selected best checkpoints in order."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.summarize import summarize, write_episode_index
from simplevla.eval.serve import stop_owned


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text())


def completion_gate(run, pipeline, required_epochs):
    """A checkpoint alone is insufficient: every validation and the supervisor must finish."""
    status = read_result(pipeline)
    if status.get("stage") == "failed":
        raise RuntimeError(f"SFT supervisor failed: {status.get('error')}")
    if status.get("stage") != "completed":
        return False, "waiting_for_sft_and_epoch_evaluations"
    epochs_path = run / "epochs.json"
    epochs = load_json(epochs_path) if epochs_path.exists() else []
    if sorted(row["epoch"] for row in epochs) != list(range(1, required_epochs + 1)):
        return False, "waiting_for_all_epoch_records"
    for row in epochs:
        summary = read_result(Path(row["eval_dir"]) / "summary.json")
        if summary.get("planned") != 160 or summary.get("valid") != 160:
            return False, f"waiting_for_epoch_{row['epoch']}_validation"
    # Read-only flock probes; never wait on a lock inside the status loop.
    for path in (run / ".sft.lock", pipeline.parent / ".pipeline.lock"):
        if not path.exists():
            return False, "waiting_for_sft_lock_files"
        with path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return False, "waiting_for_sft_resource_release"
    return True, "ready"


def select_best(run):
    epochs = load_json(run / "epochs.json")
    best = max(epochs, key=lambda row: row["success_rate"])
    saved = load_json(run / "best_checkpoint.json")
    if any(saved.get(key) != best.get(key) for key in ("epoch", "checkpoint", "success_rate")):
        raise ValueError(f"best checkpoint marker disagrees with epoch results: {run}")
    checkpoint = Path(best["checkpoint"])
    if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise ValueError(f"model weights missing: {checkpoint}")
    summary = read_result(Path(best["eval_dir"]) / "summary.json")
    if summary.get("valid") != 160 or summary.get("successes") != best["successes"]:
        raise ValueError(f"best checkpoint validation incomplete: {run}")
    return best


def profile(settings, mode):
    if mode == "unified_v3":
        return dict(harness_version=3, max_turns=20, max_steps=400,
                    long_max_steps=600, episode_seconds=600, external_limits=True)
    return {
        "harness_version": settings.get("harness_version", 1),
        "max_turns": settings.get("eval_max_turns", 30),
        "max_steps": settings.get("eval_max_steps", 400),
        "long_max_steps": settings.get("eval_long_max_steps"),
        "episode_seconds": settings.get("eval_episode_seconds", 600),
        "external_limits": settings.get("eval_external_limits", False),
    }


def commands(plan, selection, folder, service_root):
    settings = load_json(Path(selection["run"]) / "sft_run.json")
    model = f"simplevla-{selection['name']}-best"
    service = [settings["eval_python"], "-u", "-m", "simplevla.eval.serve",
               "--strategy", "harness", "--openpi-root", settings["openpi_root"],
               "--pi-checkpoint", settings["pi_checkpoint"],
               "--qwen-checkpoint", selection["best"]["checkpoint"],
               "--vllm-python", settings["vllm_python"], "--model", model,
               "--qwen-gpus", settings["plan_gpu"], "--sam-gpu", settings["sam_gpu"],
               "--pi-gpus", settings["pi_gpu"], "--vllm-port", str(settings["vllm_port"]),
               "--sam-port", str(settings["sam_port"]), "--openpi-port", str(settings["pi_port"]),
               "--max-num-seqs", str(plan["parallel"]), "--logs", str(service_root / "services")]
    if settings.get("flashinfer_py311_overlay"):
        service.append("--flashinfer-py311-overlay")
    evaluation = [settings["eval_python"], "-u", "-m", "simplevla.eval.evaluate",
                  "--dataset", "libero-pro", "--manifest", str(Path(plan["initial_state_bank"]) / "manifest.tsv"),
                  "--initial-state-bank", plan["initial_state_bank"],
                  "--policy", "harness", "--model", model,
                  "--planner-url", f"http://127.0.0.1:{settings['vllm_port']}/v1",
                  "--sam-url", f"http://127.0.0.1:{settings['sam_port']}",
                  "--openpi-port", str(settings["pi_port"]), "--parallel", str(plan["parallel"]),
                  "--render-gpus", settings["render_gpus"], "--retry-infra", "1",
                  "--record-video", "--out", str(folder)]
    for key, value in selection["profile"].items():
        if value is not None and value is not False:
            evaluation.append("--" + key.replace("_", "-"))
            if value is not True:
                evaluation.append(str(value))
    return service, evaluation


def gpu_processes():
    data = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    return sorted({int(line.strip()) for line in data.splitlines() if line.strip().isdigit()})


def finish_services(services):
    if services.poll() is None:
        services.terminate()  # serve.py terminates all of its owned process groups.
        try:
            services.wait(timeout=90)
        except subprocess.TimeoutExpired:
            stop_owned(services)


def evaluate_one(plan, selection, root, cells, update):
    folder = root / selection["name"]
    folder.mkdir(exist_ok=True)
    for attempt in range(3):
        report = summarize(cells, folder)
        if report["valid"] == len(cells):
            write_json(folder / "summary.json", report)
            write_episode_index(folder, cells)
            return report
        service_root = Path(tempfile.mkdtemp(prefix="services-", dir=folder))
        service, evaluation = commands(plan, selection, folder, service_root)
        write_json(service_root / "commands.json", {"serve": service, "evaluate": evaluation})
        update("starting_services", model=selection["name"], attempt=attempt + 1)
        with (service_root / "serve.log").open("x") as log:
            services = subprocess.Popen(service, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        worker = None
        try:
            deadline = time.monotonic() + 660
            while "Services ready." not in (service_root / "serve.log").read_text(errors="replace"):
                if services.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"services did not become ready: {service_root}")
                time.sleep(2)
            with (service_root / "evaluate.log").open("x") as log:
                worker = subprocess.Popen(evaluation, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            while worker.poll() is None:
                report = summarize(cells, folder)
                update("evaluating", model=selection["name"], attempt=attempt + 1,
                       valid=report["valid"], planned=len(cells), successes=report["successes"],
                       host_final_successes=report["host_final_successes"])
                if services.poll() is not None:
                    raise RuntimeError("shared evaluation services exited")
                time.sleep(30)
            if worker.returncode:
                raise RuntimeError(f"evaluation incomplete, see {service_root / 'evaluate.log'}")
        except (OSError, RuntimeError) as exc:
            update("retrying_infrastructure", model=selection["name"], error=str(exc))
        finally:
            if worker is not None and worker.poll() is None:
                stop_owned(worker)
            finish_services(services)
    report = summarize(cells, folder)
    write_json(folder / "summary.json", report)
    write_episode_index(folder, cells)
    return report


def comparison(root, selections, cells):
    result = {}
    for selection in selections:
        report = summarize(cells, root / selection["name"])
        # CaPtain publishes both six-cell (without LIBERO-10) and eight-cell means.
        short = [cell for cell in cells if not cell.suite.startswith("libero_10_")]
        result[selection["name"]] = {
            "selection": selection, "eight_cell_800": report,
            "six_cell_600": summarize(short, root / selection["name"]),
        }
    write_json(root / "comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="CPU-only plan checks; never starts services")
    args = parser.parse_args()
    plan = load_json(args.plan)
    root = args.plan.resolve().parent
    bank = Path(plan["initial_state_bank"])
    cells = read_cells(bank / "manifest.tsv")
    if len(cells) != 800:
        raise ValueError("the CaPtain PRO contract requires all 800 cells")
    if hashlib.sha256((bank / "contract.json").read_bytes()).hexdigest() != plan["initial_state_bank_sha256"]:
        raise ValueError("frozen state contract changed after plan creation")
    status = {"pid": os.getpid(), "plan": str(args.plan.resolve()), "total_episodes": 800 * len(plan["models"])}

    def update(stage, **details):
        status.clear()
        status.update(pid=os.getpid(), stage=stage, time_beijing=now(),
                      total_episodes=800 * len(plan["models"]), **details)
        write_json(root / "queue_status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)

    if args.check:
        from simplevla.eval.captain_pro import load_start
        for cell in cells:
            load_start(plan["initial_state_bank"], cell)
        previews = []
        for model in plan["models"]:
            run = Path(model["run"])
            selected = {**model, "best": select_best(run),
                        "profile": profile(load_json(run / "sft_run.json"), plan["profile_mode"])}
            previews.append({**selected, "commands": commands(plan, selected, root / model["name"], root / "CHECK_ONLY")})
        print(json.dumps({"checked_states": len(cells), "previews_not_final_selections": previews}, indent=2))
        return 0

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    with ExitStack() as resources:
        lock = resources.enter_context((root / ".queue.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = root / "queue_plan.json"
        if snapshot.exists() and load_json(snapshot) != plan:
            raise ValueError("queue plan changed; use a new output directory")
        write_json(snapshot, plan)
        try:
            wait_run = Path(plan["wait_run"])
            pipeline = Path(plan["wait_pipeline_status"])
            while True:
                ready, reason = completion_gate(wait_run, pipeline, plan["required_epochs"])
                if ready:
                    # Keep these shared locks until the comparison ends, preventing a concurrent resume.
                    for path in (wait_run / ".sft.lock", pipeline.parent / ".pipeline.lock"):
                        held = resources.enter_context(path.open("r"))
                        fcntl.flock(held, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    break
                update(reason, wait_run=str(wait_run))
                time.sleep(30)
            while pids := gpu_processes():
                update("waiting_for_gpu_release", gpu_pids=pids)
                time.sleep(30)
            environment_check = read_result(bank / "environment_preflight.json")
            expected_resets = set()
            seen_tasks = set()
            for cell in cells:
                if (cell.suite, cell.task_id) not in seen_tasks or cell.seed > 10:
                    expected_resets.add(cell.key)
                seen_tasks.add((cell.suite, cell.task_id))
            if environment_check.get("failures") or expected_resets != {
                row["cell"] for row in environment_check.get("checked", [])
            }:
                # Also covers a preparation session interrupted before all CPU resets finished.
                update("checking_simulator")
                settings = load_json(wait_run / "sft_run.json")
                env = {**os.environ, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                       "MUJOCO_EGL_DEVICE_ID": settings["render_gpus"].split(",")[0],
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "rpent"), os.getenv("PYTHONPATH"))))}
                with (root / "queued_environment_preflight.log").open("a") as log:
                    subprocess.run([settings["eval_python"], "-u", "-m", "simplevla.eval.captain_pro",
                                    "--out", str(bank), "--check-environments"],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=1800)
            selections_path = root / "selected_checkpoints.json"
            if selections_path.exists():
                selections = load_json(selections_path)
            else:
                selections = []
                for model in plan["models"]:
                    run = Path(model["run"])
                    selections.append({**model, "best": select_best(run),
                                       "profile": profile(load_json(run / "sft_run.json"), plan["profile_mode"])})
                write_json(selections_path, selections)
            comparison(root, selections, cells)
            failures = []
            for selection in selections:
                report = evaluate_one(plan, selection, root, cells, update)
                if report["valid"] != 800:
                    failures.append(selection["name"])
                comparison(root, selections, cells)
            update("incomplete" if failures else "completed", incomplete_models=failures)
            return int(bool(failures))
        except KeyboardInterrupt:
            update("stopped")
            return 130
        except Exception as exc:
            update("failed", error=str(exc))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
