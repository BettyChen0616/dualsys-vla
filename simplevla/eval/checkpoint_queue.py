"""Sequential, resumable PRO800 evaluation of explicitly selected checkpoints."""

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from zoneinfo import ZoneInfo

from simplevla.eval.captain_pro import load_start
from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.serve import stop_owned
from simplevla.eval.summarize import summarize, write_episode_index
from simplevla.rl.services import serving
from simplevla.sft.checkpoints import verify_model


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command(plan, model, folder):
    return [plan["eval_python"], "-u", "-m", "simplevla.eval.evaluate",
            "--dataset", "libero-pro", "--manifest", plan["manifest"],
            "--initial-state-bank", plan["initial_state_bank"],
            "--policy", "harness", "--model", model["model"],
            "--planner-url", f"http://127.0.0.1:{plan['vllm_port']}/v1",
            "--sam-url", f"http://127.0.0.1:{plan['sam_port']}",
            "--openpi-port", str(plan["pi_port"]),
            "--parallel", str(plan["parallel"]), "--render-gpus", plan["render_gpus"],
            "--retry-infra", "1", "--harness-version", "4", "--behavior-profile", "h1",
            "--max-turns", "20", "--max-steps", "400", "--long-max-steps", "600",
            "--episode-seconds", "600", "--record-video", "--out", str(folder)]


def preflight(plan, root):
    bank = Path(plan["initial_state_bank"])
    if digest(plan["manifest"]) != plan["manifest_sha256"]:
        raise ValueError("Frozen evaluation manifest changed")
    if digest(bank / "contract.json") != plan["initial_state_bank_sha256"]:
        raise ValueError("Frozen initial-state contract changed")
    cells = read_cells(Path(plan["manifest"]))
    counts = Counter(c.suite for c in cells)
    if len(cells) != 800 or len(counts) != 8 or set(counts.values()) != {100}:
        raise ValueError("Expected eight PRO suites, 100 fixed starts per suite")
    for cell in cells:
        load_start(bank, cell)
    names = [m["name"] for m in plan["models"]]
    if len(set(names)) != len(names) or any(Path(n).name != n or n in (".", "..") for n in names):
        raise ValueError("Model output names must be unique directory names")
    provenance = []
    for model in plan["models"]:
        checkpoint = Path(model["checkpoint"])
        verify_model(checkpoint)
        config = json.loads((checkpoint / "config.json").read_text())
        if config["model_type"] != "qwen3_5":
            raise ValueError(f"Unexpected model family: {checkpoint}")
        for filename in ("tokenizer_config.json", "chat_template.jinja"):
            if not (checkpoint / filename).is_file():
                raise ValueError(f"Missing processor artifact: {checkpoint / filename}")
        processor = read_result(checkpoint / "processor_config.json")
        if not (checkpoint / "preprocessor_config.json").is_file() and not processor.get("image_processor"):
            raise ValueError(f"Missing standalone or nested image processor: {checkpoint}")
        files = []
        if model["step"]:
            source = Path(model["source_checkpoint"])
            commit = json.loads((source / "commit.json").read_text())
            if commit["outer_step"] != model["step"]:
                raise ValueError("Export step disagrees with selected checkpoint")
            for item in commit["files"]:
                path = (source / item["path"]).resolve()
                if not path.is_relative_to(source.resolve()):
                    raise ValueError("Invalid export manifest path")
                if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
                    raise ValueError(f"Export integrity check failed: {path}")
                files.append(item)
        else:
            training = json.loads(Path(plan["training_config"]).read_text())
            if Path(training["actor_rollout_ref"]["model"]["path"]).resolve() != checkpoint.resolve():
                raise ValueError("Step 0 must be the exact SFT initialization of this RL run")
            for path in sorted(checkpoint.glob("*.safetensors")):
                files.append(dict(path=path.name, bytes=path.stat().st_size, sha256=digest(path)))
        provenance.append(dict(name=model["name"], step=model["step"],
                               checkpoint=str(checkpoint), files=files))
        subprocess.run(command(plan, model, root / model["name"]) + ["--dry-run"],
                       cwd=ROOT, check=True)
    write_json(root / "preflight.json", dict(status="passed", time_beijing=stamp(),
               checked_states=len(cells), suites=counts, checkpoints=provenance))
    return cells


def resource_blockers(plan):
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
        "--format=csv,noheader,nounits"], text=True, timeout=10)
    selected = set(plan["gpus"])
    uuids, blockers = {}, []
    for line in inventory.splitlines():
        index, uuid, memory = [s.strip() for s in line.split(",")]
        if int(index) in selected:
            uuids[uuid] = int(index)
            if int(memory) > 256:
                blockers.append(dict(gpu=int(index), memory_mib=int(memory)))
    if len(uuids) != len(selected):
        raise RuntimeError("Requested GPUs are not visible")
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
        "--format=csv,noheader,nounits"], text=True, timeout=10)
    for line in processes.splitlines():
        pid, uuid = [s.strip() for s in line.split(",")]
        if uuid in uuids:
            blockers.append(dict(gpu=uuids[uuid], pid=int(pid)))
    return blockers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())

    def update(stage, **details):
        record = dict(stage=stage, pid=os.getpid(), time_beijing=stamp(),
                      order=[m["name"] for m in plan["models"]],
                      total_episodes=800 * len(plan["models"]), **details)
        write_json(root / "queue_status.json", record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def stopped(*_):
        raise KeyboardInterrupt

    def progress(model):
        report = summarize(cells, root / model["name"])
        folder = root / model["name"]
        folder.mkdir(exist_ok=True)
        write_json(folder / "progress_summary.json", report)
        update("evaluating", model=model["name"],
               **{k: report[k] for k in ("planned", "valid", "successes", "success_rate", "infra_errors", "missing")})
        return report

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = root / "queue_plan.json"
        if saved.exists() and json.loads(saved.read_text()) != plan:
            raise ValueError("Plan changed; use a new output directory")
        write_json(saved, plan)
        try:
            update("checking")
            cells = preflight(plan, root)
            if args.check:
                update("preflight_passed")
                return
            reports = {}
            for model in plan["models"]:
                folder = root / model["name"]
                for attempt in range(1, 4):
                    if (root / "STOP").exists():
                        raise KeyboardInterrupt
                    report = progress(model)
                    if report["valid"] == len(cells):
                        break
                    while blockers := resource_blockers(plan):
                        update("waiting_for_gpu_release", model=model["name"], blockers=blockers)
                        if (root / "STOP").exists():
                            raise KeyboardInterrupt
                        time.sleep(15)
                    for port in (plan["vllm_port"], plan["sam_port"], plan["pi_port"]):
                        with socket.socket() as sock:
                            sock.bind(("127.0.0.1", port))
                    worker = None
                    update("starting_services", model=model["name"], attempt=attempt)
                    try:
                        with serving({**plan, **model}, folder / f"services-{time.time_ns()}") as services:
                            cmd = command(plan, model, folder)
                            write_json(folder / "evaluate_command.json", cmd)
                            with (folder / f"evaluate-{time.time_ns()}.log").open("x") as log:
                                worker = subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
                            try:
                                while worker.poll() is None:
                                    progress(model)
                                    if (root / "STOP").exists():
                                        raise KeyboardInterrupt
                                    if services.poll() is not None:
                                        raise RuntimeError("Evaluation services exited")
                                    time.sleep(15)
                                if worker.returncode:
                                    raise RuntimeError(f"Evaluation exited {worker.returncode}")
                            finally:
                                if worker is not None and worker.poll() is None:
                                    stop_owned(worker)
                    except (OSError, RuntimeError) as exc:
                        update("retrying_infrastructure", model=model["name"], attempt=attempt, error=str(exc))
                report = progress(model)
                if report["valid"] != len(cells):
                    raise RuntimeError(f"Incomplete {model['name']}; resume before advancing the queue")
                if not (folder / "summary.json").exists():
                    write_json(folder / "summary.json", report)
                write_episode_index(folder, cells)
                reports[model["name"]] = dict(checkpoint=model["checkpoint"], eight_cell_800=report,
                    six_cell_600=summarize([c for c in cells if not c.suite.startswith("libero_10_")], folder))
                write_json(root / "comparison.json", reports)
                update("model_completed", model=model["name"], successes=report["successes"],
                       success_rate=report["success_rate"])
            update("completed")
        except KeyboardInterrupt:
            update("stopped")
        except BaseException as exc:
            update("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
