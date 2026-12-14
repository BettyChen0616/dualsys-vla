"""Single-GPU full-parameter SFT and memory profiling on materialized SFT554.

Run this file directly: its data imports intentionally use the dataset's frozen
loader/prompt, including the published legacy task-holdout exception.
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
from zoneinfo import ZoneInfo


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stress_order(audit, rows, seed):
    indices = []
    for key in ("tokens", "target_tokens", "image_tokens"):
        indices.extend(sorted(range(len(rows)), key=lambda i: audit[i][key], reverse=True)[:8])
    indices.extend(next(i for i, row in enumerate(rows) if row["tool"] == tool)
                   for tool in sorted({r["tool"] for r in rows}))
    stress = list(dict.fromkeys(indices))
    # Repeat after Adam allocation, then use a deterministic shuffled data order.
    regular = list(range(len(rows)))
    random.Random(seed).shuffle(regular)
    return stress * 2 + regular, stress


class MemoryMonitor:
    def __init__(self, nvml, handle, path):
        self.nvml, self.handle, self.path = nvml, handle, path
        self.peak_process = self.peak_device = 0
        self.error = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
        processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
        own = sum(p.usedGpuMemory for p in processes if p.pid == os.getpid())
        self.peak_process = max(self.peak_process, own)
        self.peak_device = max(self.peak_device, mem.used)
        return {"time_beijing": stamp(), "process_bytes": own, "device_bytes": mem.used,
                "free_bytes": mem.free}

    def run(self):
        try:
            with self.path.open("a") as stream:
                while not self.done.is_set():
                    stream.write(json.dumps(self.sample()) + "\n")
                    stream.flush()
                    self.done.wait(0.2)
        except Exception as exc:
            self.error = repr(exc)

    def close(self):
        self.done.set()
        self.thread.join(timeout=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=4, help="physical nvidia-smi index")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--accumulation", type=int, default=6)
    parser.add_argument("--cutoff", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2")
    parser.add_argument("--allocator-gib", type=float, default=22)
    parser.add_argument("--target-gib", type=float, default=22)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args()
    if min(args.steps, args.accumulation, args.save_every) < 1:
        parser.error("steps, accumulation and save-every must be positive")
    if not args.index_only and not args.checkpoint_dir:
        parser.error("training requires --checkpoint-dir")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.index_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        # Select the physical card before importing Torch/Transformers: imports
        # may cache CUDA availability and device enumeration.
        import pynvml as nvml
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(args.gpu)
        uuid = nvml.nvmlDeviceGetUUID(handle)
        if isinstance(uuid, bytes):
            uuid = uuid.decode()
        existing = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
        if existing:
            raise RuntimeError(f"GPU {args.gpu} still has compute PIDs {[p.pid for p in existing]}; will not stop them")
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        if memory.free < 23 * 2**30:
            raise RuntimeError("This full-model check requires at least 23 GiB free")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    snapshot = args.data_root.resolve() / "source_snapshot"
    if not (snapshot / "simplevla/sft/data.py").is_file():
        parser.error("materialize the published dataset before running")
    sys.path.insert(0, str(snapshot))
    from simplevla.sft.data import Collator, load_training_rows
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(4)
    rows = load_training_rows(args.data_root / "train.local.jsonl", args.data_root / "libero160.tsv")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    collate = Collator(processor, args.cutoff)
    fingerprint = {"data": sha(args.data_root / "train.local.jsonl"),
                   "template": sha(args.model / "chat_template.jinja"),
                   "loader": sha(snapshot / "simplevla/sft/data.py"),
                   "protocol": sha(snapshot / "simplevla/harness/protocol.py"),
                   "processor": sha(args.model / "preprocessor_config.json"),
                   "tokenizer": sha(args.model / "tokenizer.json"), "cutoff": args.cutoff}
    audit_file = args.out / "data_index.json"
    if audit_file.exists():
        audit = json.loads(audit_file.read_text())
        if audit["fingerprint"] != fingerprint or len(audit["rows"]) != len(rows):
            raise ValueError("data index does not match input data/model")
        audit_rows = audit["rows"]
    else:
        audit_rows = []
        for i, row in enumerate(rows):
            batch = collate([row])
            target = int((batch["labels"] != -100).sum())
            if target <= 0 or (batch["labels"][:, :1] != -100).any():
                raise ValueError("invalid causal target boundary")
            audit_rows.append({"row": i, "tokens": batch["input_ids"].shape[1],
                               "target_tokens": target, "images": len(row["images"]),
                               "image_tokens": int(batch["image_grid_thw"].prod(dim=-1).sum()) // 4,
                               "tool": row["tool"]})
            if i % 250 == 0:
                print(json.dumps({"event": "index", "rows": i, "time_beijing": stamp()}), flush=True)
        audit = {"fingerprint": fingerprint, "rows": audit_rows,
                 "max_tokens": max(r["tokens"] for r in audit_rows),
                 "max_target_tokens": max(r["target_tokens"] for r in audit_rows),
                 "image_counts": dict(Counter(r["images"] for r in audit_rows))}
        write_json(audit_file, audit)
    print(json.dumps({"event": "index_passed", "rows": len(rows),
                      "max_tokens": audit["max_tokens"], "max_target_tokens": audit["max_target_tokens"]}), flush=True)
    if args.index_only:
        return

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.allocator_gib * 2**30 / memory.total)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    monitor = MemoryMonitor(nvml, handle, args.out / "nvml.jsonl")
    monitor.thread.start()
    stop_requested = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.set())
    signal.signal(signal.SIGINT, lambda *_: stop_requested.set())
    order, stress = stress_order(audit_rows, rows, args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(time_beijing=stamp(), gpu_uuid=uuid, pid=os.getpid(), fingerprint=fingerprint,
                  precision="FP32 parameters/gradients/Adam moments; BF16 autocast",
                  micro_batch=1, effective_batch=args.accumulation, stress_rows=stress,
                  purpose="infrastructure and memory stress test; stress-first order, no evaluation",
                  data_loader=str(snapshot / "simplevla/sft/data.py"))
    write_json(args.out / "config.json", config)
    step, cursor = 0, 0
    started = time.monotonic()
    status = {"stage": "loading", "time_beijing": stamp(), "pid": os.getpid()}
    write_json(args.out / "status.json", status)
    try:
        # FP32 master parameters + native FP32 Adam state, without CPU offload,
        # quantized optimizer state or layer reduction. Autocast handles compute.
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.float32, local_files_only=True,
            attn_implementation=args.attention).to("cuda")
        if (model.config.text_config.hidden_size, model.config.text_config.num_hidden_layers) != (1024, 24):
            raise ValueError("this measured configuration is Qwen3.5-0.8B only")
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        parameters = list(model.parameters())
        if not all(p.requires_grad for p in parameters):
            raise ValueError("all parameters must be trainable")
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, fused=True)
        # Load the current repository's tested dispatch checker explicitly; the
        # dataset snapshot remains authoritative for the data/prompt imports.
        spec = importlib.util.spec_from_file_location(
            "sft_kernel_runtime", Path(__file__).resolve().parents[1] / "rl_verl/runtime.py")
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        routes = runtime.kernel_dispatch()
        config.update(parameters=sum(p.numel() for p in parameters), routes=routes,
                      checkpointed_modules=sum(bool(getattr(m, "gradient_checkpointing", False))
                                               for m in model.modules()),
                      attention=model.config._attn_implementation)
        write_json(args.out / "config.json", config)
        if args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != fingerprint or saved["accumulation"] != args.accumulation:
                raise ValueError("resume data/accumulation mismatch")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            step, cursor = saved["step"], saved["cursor"]
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        def save():
            checkpoint = args.checkpoint_dir / "latest.pt"
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "cursor": cursor, "fingerprint": fingerprint,
                        "accumulation": args.accumulation, "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()}, tmp)
            tmp.replace(checkpoint)
            return str(checkpoint)

        with (args.out / "steps.jsonl").open("a") as log:
            while step < args.steps and not stop_requested.is_set():
                tick = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                total_loss, selected = 0.0, []
                for _ in range(args.accumulation):
                    i = order[cursor] if cursor < len(order) else order[len(stress) * 2 + (cursor - len(stress) * 2) % len(rows)]
                    cursor += 1
                    selected.append(i)
                    batch = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in collate([rows[i]]).items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(**batch)
                        loss = output.loss / args.accumulation
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite loss")
                    loss.backward()
                    total_loss += float(loss.detach())
                    del batch, output, loss
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                if step == 0:
                    before = parameters[0].detach().clone()
                    if not all(p.grad is not None for p in parameters):
                        raise RuntimeError("some trainable parameters received no gradient")
                optimizer.step()
                if step == 0:
                    change = float((parameters[0].detach() - before).abs().max())
                    del before
                    if change <= 0:
                        raise RuntimeError("optimizer did not update parameters")
                    config.update(first_parameter_update_max=change,
                                  optimizer_state_bytes=sum(v.numel() * v.element_size()
                                      for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)),
                                  optimizer_state_dtypes=sorted({str(v.dtype) for s in optimizer.state.values()
                                      for v in s.values() if torch.is_tensor(v)}))
                    write_json(args.out / "config.json", config)
                torch.cuda.synchronize()
                step += 1
                monitor.sample()
                status = {"stage": "training", "step": step, "max_steps": args.steps,
                          "pid": os.getpid(), "time_beijing": stamp(), "loss": total_loss,
                          "grad_norm": float(norm), "step_seconds": time.monotonic() - tick,
                          "elapsed_seconds": time.monotonic() - started, "rows": selected,
                          "max_tokens_this_step": max(audit_rows[i]["tokens"] for i in selected),
                          "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                          "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                          "nvml_peak_process_gib": monitor.peak_process / 2**30,
                          "nvml_peak_device_gib": monitor.peak_device / 2**30,
                          "within_target": monitor.peak_process <= args.target_gib * 2**30,
                          "nvml_monitor_error": monitor.error}
                if monitor.error:
                    raise RuntimeError(f"memory monitor failed: {monitor.error}")
                log.write(json.dumps(status) + "\n")
                log.flush()
                write_json(args.out / "status.json", status)
                print(json.dumps(status), flush=True)
                if step % args.save_every == 0:
                    save()
                if not status["within_target"]:
                    raise RuntimeError("measured process memory exceeded target; do not approve configuration")
        status.update(stage="stopped" if stop_requested.is_set() else "completed", checkpoint=save())
    except BaseException as exc:
        status.update(stage="failed", error=repr(exc), step=step,
                      nvml_peak_process_gib=monitor.peak_process / 2**30,
                      torch_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      torch_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        raise
    finally:
        monitor.close()
        status.update(time_beijing=stamp(), nvml_peak_device_gib=monitor.peak_device / 2**30)
        write_json(args.out / "status.json", status)
        nvml.nvmlShutdown()


if __name__ == "__main__":
    main()
