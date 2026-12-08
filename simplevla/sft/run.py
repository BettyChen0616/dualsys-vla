"""Alternate full Qwen3.5-4B SFT epochs and 160-cell LIBERO validation."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from simplevla.eval.contract import ROOT, read_result, write_json
from simplevla.sft.data import load_training_rows
from simplevla.sft.checkpoints import retain_latest_optimizer
from simplevla.sft.prepare_data import VALIDATION
from simplevla.storage import checkpoint_directory


HOST_ROOT = Path("/mnt/disk3/cs25-chenjy")
CONDA = HOST_ROOT / "miniconda3/envs"
VLLM = CONDA / "qwen35-vllm/bin/python"
CONFIG = Path(__file__).with_name("configs") / "qwen35_4b.json"


def completed(summary):
    return summary.get("planned") == summary.get("valid") == 160


def train_epoch(args, marker, settings_path, epoch, previous):
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.optimizer_state_retention == "latest" and shutil.disk_usage(args.checkpoint_dir).free < 75 * 1024**3:
        raise RuntimeError("less than 75 GiB available for the next full checkpoint; existing models are preserved")
    with (args.out / f"train-epoch-{epoch:03d}.log").open("a", encoding="utf-8") as log:
        command = [
            str(args.train_python), "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node", str(len(args.train_gpus.split(","))),
            "--module", "simplevla.sft.train_epoch", "--settings", str(settings_path),
            "--epoch", str(epoch),
        ]
        if previous:
            command.extend(("--resume", previous["checkpoint"]))
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": args.train_gpus,
                            "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    state = read_result(marker)
    if state.get("epoch") != epoch:
        raise RuntimeError(f"training exited without a saved checkpoint for epoch {epoch}")
    return state


def evaluate_epoch(args, checkpoint, folder):
    summary = folder / "summary.json"
    previous = read_result(summary)
    if completed(previous):
        return previous
    service_root = Path(tempfile.mkdtemp(prefix="serve-", dir=folder.parent))
    log_path = service_root / "serve.log"
    model = "qwen3.5-4b-sft"
    command = [
        str(args.eval_python), "-m", "simplevla.eval.serve", "--strategy", "harness",
        "--openpi-root", str(args.openpi_root), "--pi-checkpoint", str(args.pi_checkpoint),
        "--qwen-checkpoint", checkpoint, "--vllm-python", str(args.vllm_python),
        "--model", model, "--qwen-gpus", args.plan_gpu, "--sam-gpu", args.sam_gpu,
        "--pi-gpus", args.pi_gpu, "--vllm-port", str(args.vllm_port),
        "--sam-port", str(args.sam_port), "--openpi-port", str(args.pi_port),
        "--max-num-seqs", str(args.eval_parallel), "--logs", str(service_root / "services"),
    ]
    if args.flashinfer_py311_overlay:
        command.append("--flashinfer-py311-overlay")
    if getattr(args, "sam_checkpoint", None) is not None:
        command.extend(("--sam-checkpoint", str(args.sam_checkpoint)))
    with log_path.open("x", encoding="utf-8") as log:
        services = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    try:
        deadline = time.monotonic() + 630
        while "Services ready." not in log_path.read_text(errors="replace"):
            if services.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"evaluation services failed to start, see {log_path}")
            time.sleep(2)
        with (service_root / "evaluate.log").open("x", encoding="utf-8") as log:
            evaluation_command = [
                str(args.eval_python), "-m", "simplevla.eval.evaluate", "--dataset", "libero",
                "--manifest", str(args.validation), "--policy", "harness", "--model", model,
                "--planner-url", f"http://127.0.0.1:{args.vllm_port}/v1",
                "--sam-url", f"http://127.0.0.1:{args.sam_port}",
                "--openpi-port", str(args.pi_port), "--parallel", str(args.eval_parallel),
                "--harness-version", str(args.harness_version),
                "--max-turns", str(args.eval_max_turns),
                "--max-steps", str(args.eval_max_steps),
                "--episode-seconds", str(args.eval_episode_seconds),
                "--render-gpus", args.render_gpus, "--out", str(folder),
            ]
            if getattr(args, "behavior_profile", None) is not None:
                evaluation_command.extend(("--behavior-profile", args.behavior_profile))
            if args.eval_long_max_steps is not None:
                evaluation_command.extend(("--long-max-steps", str(args.eval_long_max_steps)))
            if args.eval_external_limits:
                evaluation_command.append("--external-limits")
            subprocess.run(evaluation_command, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    finally:
        if services.poll() is None:
            services.terminate()
            services.wait(timeout=90)
    report = read_result(summary)
    if not completed(report):
        raise RuntimeError(f"validation incomplete, see {service_root}")
    return report


def main(argv=None):
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-python", type=Path)
    parser.add_argument("--eval-python", type=Path, default=CONDA / "rpent/bin/python")
    parser.add_argument("--vllm-python", type=Path, default=VLLM)
    parser.add_argument("--base-model", type=Path, default=HOST_ROOT / "models/Qwen3.5-4B")
    parser.add_argument("--openpi-root", type=Path, default=HOST_ROOT / "openpi-main")
    parser.add_argument("--pi-checkpoint", type=Path,
                        default=Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--sam-checkpoint", type=Path,
                        help="SAM3 weights for epoch evaluation; default uses the RPent checkpoint path")
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--optimizer-state-retention", choices=("all", "latest"), default="all",
                        help="keep all epoch model weights; optionally retain only latest optimizer state")
    parser.add_argument("--train-gpus", default="0,1,2,3,4,5")
    parser.add_argument("--plan-gpu", default="0")
    parser.add_argument("--sam-gpu", default="4")
    parser.add_argument("--pi-gpu", default="5")
    parser.add_argument("--render-gpus", default="1,2,3")
    parser.add_argument("--eval-parallel", type=int, default=16)
    parser.add_argument("--eval-max-turns", type=int,
                        help="default: framework v4 20, legacy harnesses 30")
    parser.add_argument("--eval-max-steps", type=int, default=400)
    parser.add_argument("--eval-long-max-steps", type=int)
    parser.add_argument("--eval-episode-seconds", type=float, default=600)
    parser.add_argument("--eval-external-limits", action="store_true")
    parser.add_argument("--harness-version", type=int, choices=(1, 2, 3, 4), default=1,
                        help="harness framework used for epoch validation")
    parser.add_argument("--behavior-profile", choices=("h1",),
                        help="framework v4 validation profile; current SFT supports H1 native tools")
    parser.add_argument("--deepspeed-config", type=Path,
                        help="override the historical VLN ZeRO-3 config path")
    parser.add_argument("--vllm-port", type=int, default=18000)
    parser.add_argument("--sam-port", type=int, default=18114)
    parser.add_argument("--pi-port", type=int, default=18221)
    parser.add_argument("--flashinfer-py311-overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.harness_version == 4:
            args.behavior_profile = args.behavior_profile or "h1"
            if args.eval_max_turns is None:
                args.eval_max_turns = 20
            if args.eval_long_max_steps is None:
                args.eval_long_max_steps = 600
        elif args.behavior_profile is not None:
            raise ValueError("--behavior-profile requires --harness-version 4")
        if args.eval_max_turns is None:
            args.eval_max_turns = 30
        if args.epochs < 1 or args.eval_parallel < 1:
            raise ValueError("epochs and eval parallelism must be positive")
        if min(args.eval_max_turns, args.eval_max_steps, args.eval_episode_seconds) <= 0:
            raise ValueError("evaluation limits must be positive")
        if args.eval_long_max_steps is not None and args.eval_long_max_steps <= 0:
            raise ValueError("long evaluation step limit must be positive")
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        base = json.loads((args.base_model / "config.json").read_text())
        text = base.get("text_config", {})
        if (base.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers")) != ("qwen3_5", 2560, 32):
            raise ValueError("--base-model must be Qwen3.5-4B")
        rows = load_training_rows(args.data, args.validation)
        if args.harness_version == 4 and any(
            row.get("harness_version", row["context"].get(
                "harness_version", 2 if "goal_state" in row["context"] else 1)) != 1
            for row in rows
        ):
            raise ValueError("framework v4 H1 validation requires H1 protocol training rows")
        if args.deepspeed_config is not None:
            if not args.deepspeed_config.is_file():
                raise ValueError("--deepspeed-config must name an existing JSON file")
            json.loads(args.deepspeed_config.read_text())
        args.checkpoint_dir = checkpoint_directory(args.out, "sft")
        settings = {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items() if key != "dry_run"}
        if args.harness_version == 1:
            settings.pop("harness_version")
        for key in ("behavior_profile", "deepspeed_config", "sam_checkpoint"):
            if settings[key] is None:
                settings.pop(key)
        if args.optimizer_state_retention == "all":
            settings.pop("optimizer_state_retention")
        # Preserve compatibility with existing runs using the original defaults.
        for key, default in {"eval_max_turns": 30, "eval_max_steps": 400,
                             "eval_long_max_steps": None, "eval_episode_seconds": 600,
                             "eval_external_limits": False}.items():
            if settings[key] == default:
                settings.pop(key)
        settings["optimizer"] = json.loads(args.config.read_text())
        for key in ("data", "validation"):
            settings[f"{key}_sha256"] = hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
        print(json.dumps({
            "base": str(args.base_model), "supervised_turns": len(rows), "epochs": args.epochs,
            "checkpoint_dir": str(args.checkpoint_dir),
            "validation_cells_per_epoch": 160, "eval_parallel": args.eval_parallel,
            "eval_harness_version": args.harness_version,
            "eval_behavior_profile": args.behavior_profile,
            "effective_batch": len(args.train_gpus.split(","))
            * settings["optimizer"]["per_device_train_batch_size"]
            * settings["optimizer"]["gradient_accumulation_steps"],
        }, indent=2), flush=True)
        if args.dry_run:
            return 0
        if not args.train_python or not args.train_python.is_file():
            raise ValueError("provide --train-python in the installed SFT environment")
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".sft.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            profile = args.out / "sft_run.json"
            if profile.exists() and read_result(profile) != settings:
                raise ValueError("this output directory uses a different SFT configuration")
            write_json(profile, settings)
            previous = None
            results = []
            for epoch in range(1, args.epochs + 1):
                marker = args.out / f"epoch-{epoch:03d}.json"
                state = read_result(marker)
                if not state:
                    state = train_epoch(args, marker, profile, epoch, previous)
                if state.get("epoch") != epoch or not Path(state["checkpoint"]).is_dir():
                    raise ValueError(f"invalid checkpoint marker {marker}")
                if args.optimizer_state_retention == "latest":
                    retain_latest_optimizer(args.out, len(args.train_gpus.split(",")))
                folder = args.out / f"libero-epoch-{epoch:03d}"
                report = evaluate_epoch(args, state["checkpoint"], folder)
                results.append({**state, "success_rate": report["success_rate"],
                                "successes": report["successes"], "eval_dir": str(folder)})
                write_json(args.out / "epochs.json", results)
                write_json(args.out / "best_checkpoint.json",
                           max(results, key=lambda item: item["success_rate"]))
                print(f"epoch {epoch}: {report['successes']}/160 {state['checkpoint']}", flush=True)
                previous = state
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
