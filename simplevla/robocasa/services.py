"""Owned Qwen27 TP2, SAM3 and per-episode-session RLDX services on GPUs 6–7."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

from .configuration import ROOT, activate, environment, load
from .collect import write, stamp


def stop_owned(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def commands(host):
    return [
        ("qwen", [host["planner_python"], "-m", "vllm.entrypoints.openai.api_server", "--model", host["planner_model"],
                  "--served-model-name", host.get('served_model_name', 'qwen3.8-27b'), "--host", "127.0.0.1", "--port", str(host["planner_port"]),
                  "--dtype", "bfloat16", "--tensor-parallel-size", str(len(host.get('planner_gpus', [6, 7]))), "--gpu-memory-utilization", str(host["planner_memory_utilization"]),
                  "--max-model-len", "16384", "--max-num-seqs", str(host.get('max_num_seqs', 16)), "--limit-mm-per-prompt", '{"image":6,"video":0}',
                  "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--default-chat-template-kwargs", '{"enable_thinking":false}',
                  "--disable-custom-all-reduce"], {"CUDA_VISIBLE_DEVICES": ','.join(map(str, host.get('planner_gpus', [6, 7]))), "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_ALLREDUCE_USE_FLASHINFER": "0"}),
        ("sam", [host["sam_python"], "-m", "simplevla.harness.sam_server", "--checkpoint", host["sam_checkpoint"], "--port", str(host["sam_port"])], {"CUDA_VISIBLE_DEVICES": str(host.get("sam_gpu",6))}),
        ("rldx", [host["python"], "-m", host.get('rldx_server_module', 'robots.robocasa.vla_server'), "--model-path", host["rldx_checkpoint"],
                  "--host", "127.0.0.1", "--port", str(host["vla_port"])], {"CUDA_VISIBLE_DEVICES": str(host.get("vla_gpu",7))}),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=Path, required=True)
    args = p.parse_args()
    activate()
    host = load(args.host)
    from rpent.utils.rpc.http_rpc import HttpRpcClient
    env = environment(host)
    logs = Path(host["report"]) / f"services-{time.time_ns()}"
    logs.mkdir(parents=True)
    from simplevla.eval.serve import flashinfer_overlay
    overlay = flashinfer_overlay(host["planner_python"], logs)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    with ExitStack() as resources:
        lock = resources.enter_context((Path(host["report"]) / "services.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = {}
        for name, command, overrides in commands(host):
            if name == "qwen":
                overrides["PYTHONPATH"] = os.pathsep.join((str(overlay), env["PYTHONPATH"]))
            log = resources.enter_context((logs / f"{name}.log").open("w"))
            process = subprocess.Popen(command, cwd=ROOT, env={**env, **overrides}, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            processes[name] = process
            resources.callback(stop_owned, process)
        write(logs / "commands.json", [{"name": n, "command": c, "overrides": e} for n, c, e in commands(host)])
        state = {"pid": os.getpid(), "children": {n: p.pid for n, p in processes.items()}, "logs": str(logs)}
        ready, expires = False, time.monotonic() + 1200
        while not stopping.wait(2):
            for name, process in processes.items():
                if process.poll() is not None:
                    write(Path(host["report"]) / "services-status.json", {**state, "stage": "failed", "service": name, "returncode": process.returncode, "time_beijing": stamp()})
                    raise RuntimeError(f"{name} exited {process.returncode}; see {logs}")
            if not ready:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{host['planner_port']}/v1/models", timeout=2) as response:
                        json.load(response)
                    for port in [host["sam_port"], host["vla_port"]]:
                        HttpRpcClient(f"http://127.0.0.1:{port}").call("healthz", timeout_s=2)
                    ready = True
                    write(Path(host["report"]) / "services-status.json", {**state, "stage": "ready", "time_beijing": stamp()})
                except (OSError, ValueError, RuntimeError):
                    if time.monotonic() > expires:
                        raise RuntimeError("Services did not become ready within 1200 seconds")
        write(Path(host["report"]) / "services-status.json", {**state, "stage": "stopped", "time_beijing": stamp()})


if __name__ == "__main__":
    main()
