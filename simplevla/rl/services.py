"""Owned serving phase; stop all inference services before actor updates."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time
from simplevla.eval.contract import ROOT, write_json
from simplevla.eval.serve import stop_owned


@contextmanager
def serving(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", "-m", "simplevla.eval.serve", "--strategy", "harness",
        "--qwen-checkpoint", config["checkpoint"], "--model", config["model"],
        "--vllm-python", config["vllm_python"], "--qwen-gpus", config["plan_gpu"],
        "--sam-gpu", config["sam_gpu"], "--pi-gpus", config["pi_gpu"],
        "--sam-checkpoint", config["sam_checkpoint"], "--openpi-root", config["openpi_root"],
        "--pi-checkpoint", config["pi_checkpoint"], "--vllm-port", str(config["vllm_port"]),
        "--sam-port", str(config["sam_port"]), "--openpi-port", str(config["pi_port"]),
        "--max-num-seqs", str(config["parallel"]), "--max-model-len", "8192",
        "--gpu-memory-utilization", str(config.get("gpu_memory_utilization", .80)), "--start-timeout", "900",
        "--flashinfer-py311-overlay", "--logs", str(directory / "services")]
    if config.get("vllm_args"):
        command += ["--vllm-args", *config["vllm_args"]]
    write_json(directory / "command.json", command)
    logfile = directory / "serve.log"
    with logfile.open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic()+930
        while "Services ready." not in logfile.read_text(errors="replace"):
            if process.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f"serving failed: {logfile}")
            time.sleep(2)
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=90)
            except subprocess.TimeoutExpired:
                stop_owned(process)
