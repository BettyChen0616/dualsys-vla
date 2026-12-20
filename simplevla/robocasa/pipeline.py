"""Wait for GPUs/assets, validate the adapter, then collect with durable retries."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from .configuration import ROOT, environment, load
from .collect import stamp, write
from .services import stop_owned


ASSET_FOLDERS = ("textures", "generative_textures", "fixtures", "objects/objaverse", "objects/aigen_objs", "objects/lightwheel")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True, type=Path)
    p.add_argument("--config", type=Path, default=ROOT / "configs/robocasa/collection.json")
    args = p.parse_args()
    host = load(args.host)
    report = Path(host["report"])
    report.mkdir(parents=True, exist_ok=True)
    env, stopping = environment(host), threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    def status(stage, **extra):
        write(report / "pipeline-status.json", {"pid": os.getpid(), "stage": stage, "time_beijing": stamp(), **extra})
    def wait_for(test, stage, timeout):
        expires = time.monotonic() + timeout
        while not test():
            status(stage)
            if stopping.wait(10):
                raise InterruptedError("Pipeline stopped before collection")
            if time.monotonic() > expires:
                raise TimeoutError(stage)
    def cards_free():
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        memory = {int(row.split(',')[0]): int(row.split(',')[1]) for row in output.splitlines()}
        return all(memory[g] < 256 for g in (6, 7))
    def assets_ready():
        return all((Path(host["assets"]) / name / ".robocasa-download.json").is_file() for name in ASSET_FOLDERS)
    children = []
    try:
        with ExitStack() as resources:
            import fcntl
            lock = resources.enter_context((report / "pipeline.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            wait_for(cards_free, "waiting_gpu_6_7", 86400)
            def start(command, name):
                stream = resources.enter_context((report / f"{name}.log").open("a"))
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                resources.callback(stop_owned, process)
                children.append(process)
                return process
            services = start([host["python"], "-m", "simplevla.robocasa.services", "--host", str(args.host.resolve())], "services-supervisor")
            def ready():
                if services.poll() is not None:
                    raise RuntimeError("Model services exited; see services-supervisor.log")
                path = report / "services-status.json"
                return path.exists() and load(path).get("pid") == services.pid and load(path).get("stage") == "ready"
            wait_for(ready, "loading_services", 1500)
            wait_for(assets_ready, "waiting_assets", 7200)
            validation = report / f"gpu-validation-{time.time_ns()}"
            validation.mkdir()
            results = []
            specs = [("OpenDrawer", "atomic", "--probe"), ("OpenDrawer", "atomic", "--smoke"),
                     ("PrepareCoffee", "composite_seen", "--smoke"), ("ArrangeTea", "composite_unseen", "--smoke")]
            for i, (task, split, mode) in enumerate(specs):
                status("validating", task=task, mode=mode)
                folder = validation / f"{i}-{task}"
                process = start([host["python"], "-m", "simplevla.robocasa.episode", "--task-name", task, "--split", split,
                                 "--seed", "0", "--out", str(folder), "--render-gpu", str(6 + i % 2),
                                 "--planner-url", f"http://127.0.0.1:{host['planner_port']}/v1",
                                 "--sam-url", f"http://127.0.0.1:{host['sam_port']}",
                                 "--vla-url", f"http://127.0.0.1:{host['vla_port']}", mode], f"validation-{i}")
                wait_for(lambda: process.poll() is not None, "validating", 600)
                result = load(folder / "result.json")
                if process.returncode or not result.get("valid"):
                    raise RuntimeError(f"GPU validation failed: {folder}")
                results.append({"folder": str(folder), "result": result, "config": load(folder / "config.json")})
            assert results[0]["config"]["initial_state_sha256"] == results[1]["config"]["initial_state_sha256"], "Scene seed is not deterministic"
            write(report / "gpu-validation.json", {"passed": True, "time_beijing": stamp(), "results": results})
            for pilot in (True, False):
                command = [host["python"], "-m", "simplevla.robocasa.collect", "--host", str(args.host.resolve()), "--config", str(args.config.resolve())]
                if pilot:
                    command.append("--pilot")
                process = start(command, "pilot" if pilot else "collection")
                run = Path(host["run"] + ("-pilot" if pilot else ""))
                status("pilot" if pilot else "collecting", collector_pid=process.pid, run=str(run))
                while process.poll() is None:
                    if services.poll() is not None:
                        process.send_signal(signal.SIGTERM)
                        raise RuntimeError("Model services stopped during collection")
                    if stopping.wait(10):
                        process.send_signal(signal.SIGTERM)
                        status("draining", collector_pid=process.pid)
                        while process.poll() is None:
                            time.sleep(10)
                        return
                summary = load(run / "status.json")
                if process.returncode or summary["stage"] not in {"completed", "exhausted_with_shortfall"}:
                    raise RuntimeError(f"Collection stopped: {summary}")
                if pilot:
                    verified_cells = set()
                    for row in map(json.loads, (run / "journal.jsonl").read_text().splitlines()):
                        if row["event"] != "start":
                            continue
                        path = Path(row["folder"]) / "result.json"
                        if not path.exists():
                            continue
                        result = load(path)
                        if result.get("valid") and not result.get("protocol_errors") and result.get("steps", 0) > 0:
                            verified_cells.add(row["cell"])
                    if len(verified_cells) != 2:
                        raise RuntimeError("Pilot did not validate both tasks within their four-attempt limits")
            status("finished", collection=summary)
    except BaseException as exc:
        status("stopped" if isinstance(exc, InterruptedError) else "failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
