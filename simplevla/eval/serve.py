"""Start and monitor shared evaluation services."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

from simplevla.eval.contract import ROOT


def health(url, timeout):
    opener = build_opener(ProxyHandler({}))
    request = Request(url)
    if url.endswith("/call"):
        request = Request(
            url, b'{"method":"healthz","args":[],"kwargs":{},"session_id":null}',
            {"Content-Type": "application/json"},
        )
    api_key = os.getenv("OPENAI_API_KEY")
    if url.endswith("/models") and api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with opener.open(request, timeout=timeout) as response:
        value = json.load(response)
    if url.endswith("/call") and value.get("ok") is not True:
        raise ValueError(f"unhealthy RPC: {url}")
    return value


def check_openpi(host, port, timeout):
    from websockets.sync.client import connect

    with connect(f"ws://{host}:{port}", open_timeout=timeout, close_timeout=1, proxy=None) as connection:
        if not isinstance(connection.recv(timeout=timeout), bytes):
            raise ValueError(f"invalid OpenPI greeting on {host}:{port}")


def openpi_ports(args):
    replicas = getattr(args, "openpi_ports", "")
    return [int(port) for port in replicas.split(",")] if replicas else [args.openpi_port]


def check_endpoints(args, timeout):
    if args.strategy == "harness":
        if getattr(args, "planner", "chat") == "chat":
            models = health(f"{args.planner_url.rstrip('/')}/models", timeout)
            if not any(model.get("id") == args.model for model in models.get("data", [])):
                raise ValueError(f"vLLM is not serving {args.model}")
        elif not shutil.which("codex"):
            raise ValueError("Codex planner requires codex on PATH")
        health(f"{args.sam_url.rstrip('/')}/call", timeout)
    if args.vla_backend == "rpent":
        health(f"{args.rpent_vla_url.rstrip('/')}/call", timeout)
    else:
        for port in openpi_ports(args):
            check_openpi(args.openpi_host, port, timeout)


def stop_owned(process):
    # vLLM owns subprocesses and can leave them running if only the API PID is stopped.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def flashinfer_overlay(python, logs):
    """Work around an evaluated array.array annotation in one FlashInfer build."""
    source = Path(subprocess.check_output(
        [str(python), "-c",
         'import importlib.util; from pathlib import Path; '
         'print(Path(importlib.util.find_spec("flashinfer").origin).parent)'],
        text=True,
    ).strip())
    overlay = logs / "python_overlay"
    package = overlay / "flashinfer"
    comm = package / "comm"
    comm.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name not in {"comm", "__pycache__"}:
            (package / entry.name).symlink_to(entry)
    for entry in (source / "comm").iterdir():
        if entry.name not in {"fd_exchange.py", "__pycache__"}:
            (comm / entry.name).symlink_to(entry)
    broken = (source / "comm/fd_exchange.py").read_text(encoding="utf-8")
    (comm / "fd_exchange.py").write_text(
        broken.replace("array.array[int]", "array.array"), encoding="utf-8"
    )
    return overlay


def serve(args):
    args.logs.mkdir(parents=True, exist_ok=False)
    port = args.openpi_port
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), str(ROOT / "rpent"), os.getenv("PYTHONPATH")))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    specs = []
    for offset, gpu in enumerate(args.pi_gpus.split(",")):
        specs.append((
            f"pi05-{port + offset}",
            [str(args.openpi_root / ".venv/bin/python"), "-m", "simplevla.eval.openpi_server",
             "--port", str(port + offset), "--checkpoint", str(args.pi_checkpoint)],
            args.openpi_root, {"CUDA_VISIBLE_DEVICES": gpu, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        ))
    if args.strategy == "harness":
        specs.append(
            ("sam3", [sys.executable, "-m", "simplevla.harness.sam_server", "--checkpoint",
                      str(args.sam_checkpoint), "--port", str(args.sam_port)],
             ROOT, {"CUDA_VISIBLE_DEVICES": args.sam_gpu})
        )
    if args.strategy == "harness" and args.planner == "chat":
        vllm_env = {
            "CUDA_VISIBLE_DEVICES": args.qwen_gpus, "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
        }
        if args.flashinfer_py311_overlay:
            overlay = flashinfer_overlay(args.vllm_python, args.logs)
            vllm_env["PYTHONPATH"] = os.pathsep.join((str(overlay), env["PYTHONPATH"]))
        specs.append(
            ("vllm", [
                str(args.vllm_python), "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(args.qwen_checkpoint), "--served-model-name", args.model,
                "--host", "127.0.0.1", "--port", str(args.vllm_port),
                "--dtype", "bfloat16", "--tensor-parallel-size", str(len(args.qwen_gpus.split(","))),
                "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.max_num_seqs),
                "--limit-mm-per-prompt", '{"image":6,"video":0}',
                "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
                "--default-chat-template-kwargs", '{"enable_thinking":false}',
                "--disable-custom-all-reduce", *args.vllm_args,
            ], ROOT, vllm_env)
        )
    with ExitStack() as resources:
        processes = {}
        for name, command, cwd, overrides in specs:
            with (args.logs / f"{name}.log").open("x") as log:
                process = subprocess.Popen(
                    command, cwd=cwd, env={**env, **overrides}, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            processes[name] = process
            resources.callback(stop_owned, process)
        expires = time.monotonic() + args.start_timeout
        while True:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited {process.returncode}; see {args.logs}/{name}.log")
            try:
                check_endpoints(args, timeout=2)
                break
            except (OSError, ValueError, TimeoutError) as exc:
                if time.monotonic() >= expires:
                    raise RuntimeError(f"services failed readiness: {exc}; see {args.logs}") from exc
                time.sleep(2)
        print(f"Services ready. Logs: {args.logs}", flush=True)
        while True:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited {process.returncode}; see {args.logs}/{name}.log")
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("pi05", "harness"), default="harness")
    parser.add_argument("--planner", choices=("chat", "codex"), default="chat")
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--pi-checkpoint", type=Path, required=True)
    parser.add_argument("--pi-gpus", default="5", help="one OpenPI replica per GPU")
    parser.add_argument("--openpi-port", type=int, default=8221, help="base port for OpenPI replicas")
    parser.add_argument("--vllm-python", type=Path)
    parser.add_argument("--qwen-checkpoint", type=Path)
    parser.add_argument("--qwen-gpus", default="0,1,2,3")
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--vllm-port", type=int, default=8000)
    parser.add_argument("--sam-checkpoint", type=Path, default=ROOT / "rpent/checkpoints/sam3/sam3.pt")
    parser.add_argument("--sam-gpu", default="4")
    parser.add_argument("--sam-port", type=int, default=8114)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--flashinfer-py311-overlay", action="store_true",
                        help="use only for the FlashInfer array.array[int] import error")
    parser.add_argument("--start-timeout", type=int, default=600)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--vllm-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if args.strategy == "harness" and args.planner == "chat" and not (
        args.vllm_python and args.qwen_checkpoint
    ):
        parser.error("the chat planner requires --vllm-python and --qwen-checkpoint")
    for name in ("openpi_root", "pi_checkpoint", "vllm_python", "qwen_checkpoint", "sam_checkpoint"):
        path = getattr(args, name)
        if path:
            setattr(args, name, path.absolute())
    args.vla_backend = "openpi"
    args.openpi_host = "127.0.0.1"
    args.logs = args.logs.absolute()
    args.openpi_ports = ",".join(
        str(args.openpi_port + i) for i, _ in enumerate(args.pi_gpus.split(","))
    )
    args.planner_url = f"http://127.0.0.1:{args.vllm_port}/v1"
    args.sam_url = f"http://127.0.0.1:{args.sam_port}"

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        serve(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
