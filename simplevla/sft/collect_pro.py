"""Resumable success-quota PRO collection with explicit host resource mapping."""
import argparse
import base64
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from simplevla.eval.contract import ROOT, read_cells, read_result, write_json
from simplevla.eval.serve import check_endpoints, stop_owned

STORE = ROOT.parent / "dualsys-storage"
MODEL = "qwen3.8-27b"
LIMIT = 4
QUOTA = 10


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



def project_usage_bytes(path):
    """Measure allocated blocks, tolerating only paths deleted during the scan."""
    result = subprocess.run(
        ["du", "-sx", "--block-size=1", str(path)], capture_output=True, text=True,
        timeout=60, env={**os.environ, "LC_ALL": "C"}, check=False)
    lines = result.stdout.strip().splitlines()
    fields = lines[0].split("\t", 1) if len(lines) == 1 else []
    if len(fields) != 2 or fields[1] != str(path) or not fields[0].isdigit():
        raise ValueError(f"Invalid disk usage result: {result.stdout[:200]!r}; {result.stderr[:500]}")
    warnings = result.stderr.strip().splitlines()
    vanished_only = result.returncode == 1 and warnings and all(
        line.startswith("du: cannot access ") and line.endswith(": No such file or directory")
        for line in warnings)
    if result.returncode != 0 and not vanished_only:
        raise OSError(f"Disk usage check failed ({result.returncode}): {result.stderr[:1000]}")
    return int(fields[0]), warnings


def quality(folder, cell):
    """Strict success and artifact validity; never manufacture semantic approval."""
    result = read_result(folder / "result.json")
    reasons = []
    if result.get("valid") is not True or result.get("success_at_stop") is not True:
        return False, [result.get("reason", "missing_result")], result
    if result.get("protocol_errors", 0):
        reasons.append("protocol_errors")
    if result.get("init_state_sha256") != cell.init_sha256:
        reasons.append("initial_state_mismatch")
    if result.get("first_success_step") == 0:
        reasons.append("already_successful_initial_state")
    try:
        turns = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
        if not turns or turns[-1].get("tool") != "stop":
            reasons.append("missing_final_stop")
        if len(turns) != result.get("turns"):
            reasons.append("incomplete_trajectory")
        for turn in turns:
            if not turn.get("decision", "").strip() or not isinstance(turn.get("arguments"), dict):
                reasons.append("missing_decision_or_arguments")
            if not turn.get("images"):
                reasons.append("missing_observation")
            for image in turn.get("images", []):
                path = (folder / image["path"]).resolve()
                if not path.is_relative_to(folder.resolve()) or not path.is_file() or path.stat().st_size == 0:
                    reasons.append("missing_image")
        if not (folder / "episode.mp4").is_file() or (folder / "episode.mp4").stat().st_size == 0:
            reasons.append("missing_video")
    except (OSError, ValueError, KeyError, TypeError):
        reasons.append("malformed_artifacts")
    return not reasons, sorted(set(reasons)), result


class Quotas:
    def __init__(self, cells, quota=QUOTA, limit=LIMIT):
        self.quota, self.limit = quota, limit
        self.cells = {c.key: c for c in cells}
        self.tasks = {}
        for cell in cells:
            self.tasks.setdefault((cell.suite, cell.task_id), []).append(cell)
        for rows in self.tasks.values():
            rows.sort(key=lambda c: c.seed)
        self.started, self.done, self.accepted = {}, {}, {}
        self.attempt_counts = Counter()

    def apply(self, row):
        identity = row["identity"]
        if row["event"] == "start":
            if identity in self.started:
                raise ValueError("duplicate attempt identity")
            self.started[identity] = row
            self.attempt_counts[row["cell"]] += 1
        elif row["event"] == "done":
            if identity not in self.started or identity in self.done:
                raise ValueError("unmatched or duplicate completion")
            self.done[identity] = row
            if row["accepted"]:
                key = self.started[identity]["cell"]
                if key in self.accepted:
                    raise ValueError("multiple accepted trajectories for one seed")
                self.accepted[key] = row

    def selected(self, task):
        return [c for c in self.tasks[task] if c.key in self.accepted]

    def next(self, task):
        if len(self.selected(task)) >= self.quota:
            return None
        for cell in self.tasks[task]:
            if cell.key not in self.accepted and self.attempt_counts[cell.key] < self.limit:
                return cell, self.attempt_counts[cell.key]
        return None


class Collection:
    def __init__(self, out, bank, prior=None, config=None, pilot_attempts=0):
        self.out, self.bank = out.resolve(), bank.resolve()
        self.prior = prior.resolve() if prior else None
        self.pilot_attempts = pilot_attempts
        self.out.mkdir(parents=True, exist_ok=True)
        self.cells = read_cells(self.bank / "collect-seeds11-49.tsv")
        self.quotas = Quotas(self.cells)
        if len(self.quotas.tasks) != 160 or any(not 11 <= c.seed <= 49 or c.seed != c.init_id for c in self.cells):
            raise ValueError("incorrect collection seed split")
        self.snapshot = self.out / "source_snapshot"
        self.children = {}
        self.children_lock = threading.Lock()
        self.stopping = threading.Event()
        self.service = None
        self.journal = self.out / "journal.jsonl"
        self.last_report = 0
        self.last_storage_check = 0
        self.project_used_bytes = None
        self.storage_check_error = None
        self.plan = dict(model=str(STORE / "models/Qwen3.8-27B"), served_model=MODEL,
                         model_revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
                         pi_checkpoint=str(STORE / "cache/openpi/openpi-assets/checkpoints/pi05_libero"),
                         sam_checkpoint=str(STORE / "models/sam3/sam3.pt"),
                         vllm_python=str(STORE / "envs/planner-vllm/bin/python"),
                         prior_run=str(self.prior) if self.prior else None, bank=str(self.bank), parallel=32, vllm_max_num_seqs=32,
                         planner_gpus=[0, 1], sam_gpu=0, pi_gpu=1, render_gpus=[0, 1],
                         target_tasks=160, successes_per_task=10, target_successes=1600,
                         preferred_seeds=[11, 20], fallback_seeds=[21, 49], max_attempts_per_seed=4,
                         attempts_include_infrastructure_failures=True, one_success_per_seed=True,
                         evaluation_seeds=[1, 10], temperature=0, top_p=1, enable_thinking=False,
                         framework_version=4, behavior_profile="h1", protocol_version=1,
                         max_turns=20, max_steps=400, long_max_steps=600, episode_seconds=600,
                         vllm_memory_utilization=0.65, min_free_gib=10, project_budget_bytes=300000000000, record_video=True,
                         semantic_review="pending; accepted means strict success and artifact checks passed",
                         contract_sha256=sha(self.bank / "contract.json"),
                         candidates_sha256=sha(self.bank / "collect-seeds11-49.tsv"),
                         eval_manifest_sha256=sha(self.bank / "eval-seeds1-10.tsv"),
                         excluded_states=len(read_result(self.bank / "preflight.json")["excluded"]))
        self.plan.update(openpi_root=str(ROOT / "openpi"),
                         verification_path=str(STORE / "logs/qwen38-27b-verification.json"),
                         smoke_dir=str(self.out / "validation/runtime-smoke"),
                         storage_root=str(self.out), egl_vendor_file=None,
                         render_slots=[i % 2 for i in range(32)])
        if config:
            hardware = {"model", "pi_checkpoint", "sam_checkpoint", "vllm_python", "openpi_root",
                        "verification_path", "smoke_dir", "storage_root", "egl_vendor_file",
                        "planner_gpus", "sam_gpu", "pi_gpu", "render_slots", "vllm_memory_utilization",
                        "project_budget_bytes", "min_free_gib"}
            if set(config) - hardware:
                raise ValueError(f"Unknown host settings: {set(config) - hardware}")
            self.plan.update(config)
        slots = self.plan["render_slots"]
        if not slots or any(type(g) is not int or g < 0 for g in slots):
            raise ValueError("render_slots must contain physical GPU indices")
        if not self.plan["planner_gpus"] or not 0 < self.plan["vllm_memory_utilization"] < 1:
            raise ValueError("invalid planner GPU configuration")
        if pilot_attempts < 0:
            raise ValueError("pilot_attempts cannot be negative")
        self.plan.update(parallel=len(slots), vllm_max_num_seqs=len(slots), render_gpus=sorted(set(slots)))
        self.gpus = sorted(set(self.plan["planner_gpus"] + slots + [self.plan["sam_gpu"], self.plan["pi_gpu"]]))

    def prepare(self):
        physics = read_result(self.bank / "physics-validation.json")
        if physics.get("passed") is not True or physics.get("tasks") != 160:
            raise ValueError("All 160 PRO tasks must pass CPU physics validation before launch")
        saved = self.out / "plan.json"
        if saved.exists() and read_result(saved) != self.plan:
            raise ValueError("collection plan changed; use a new run")
        write_json(saved, self.plan)
        if not self.snapshot.exists():
            from simplevla.sft.collect_1128 import freeze_source
            freeze_source(self.out)
            upstream = self.snapshot / "code/x-as-policies/x_harness"
            shutil.copytree(ROOT / "code/x-as-policies/x_harness", upstream,
                            ignore=shutil.ignore_patterns("__pycache__"))
            (self.snapshot / "rpent").symlink_to(ROOT / "rpent", target_is_directory=True)
            # Freeze the X-Harness dependency as well as our own code.
            manifest = read_result(self.out / "source_manifest.json")
            manifest.update({str(p.relative_to(self.snapshot)): sha(p) for p in upstream.rglob("*") if p.is_file()})
            write_json(self.out / "source_manifest.json", manifest)
        for name, digest in read_result(self.out / "source_manifest.json").items():
            if sha(self.snapshot / name) != digest:
                raise ValueError(f"snapshot changed: {name}")
        verification = read_result(Path(self.plan["verification_path"]))
        if verification.get("status") != "passed" or verification["revision"] != self.plan["model_revision"]:
            raise ValueError("teacher model verification missing")
        for row in verification["files"]:
            if (Path(self.plan["model"]) / row["path"]).stat().st_size != row["size"]:
                raise ValueError("teacher model file changed")
        write_json(self.out / "model-verification.json", verification)
        if self.journal.exists():
            lines = self.journal.read_text().splitlines()
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except ValueError:
                    if index != len(lines) - 1:
                        raise
                    self.journal.write_text("\n".join(lines[:index]) + "\n")
                    break
                self.quotas.apply(row)
        self.env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(self.snapshot), str(ROOT / "rpent")]),
                    "PYTHONDONTWRITEBYTECODE": "1", "SIMPLEVLA_PRO_BANK": str(self.bank),
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": ",".join(map(str, self.gpus)),
                    "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"}
        if self.plan["egl_vendor_file"]:
            self.env["__EGL_VENDOR_LIBRARY_FILENAMES"] = self.plan["egl_vendor_file"]
        write_json(self.out / "preflight.json", dict(status="passed", time_beijing=stamp(),
                   task_count=len(self.quotas.tasks), candidate_count=len(self.cells),
                   data_preflight=read_result(self.bank / "preflight.json"),
                   source_snapshot_verified=True, teacher_model_verified=True))

    def record(self, row):
        row = {**row, "time_beijing": stamp()}
        with self.journal.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.quotas.apply(row)

    def report(self, stage, **extra):
        counts = Counter(c.suite for c in self.cells if c.key in self.quotas.accepted)
        coverage = [dict(suite=s, task_id=t, successes=len(self.quotas.selected((s, t))), target=QUOTA,
                        seeds=[c.seed for c in self.quotas.selected((s, t))],
                        exhausted=self.quotas.next((s, t)) is None and len(self.quotas.selected((s, t))) < QUOTA)
                    for s, t in self.quotas.tasks]
        write_json(self.out / "coverage.json", coverage)
        state = dict(stage=stage, pid=os.getpid(), time_beijing=stamp(), target=1600,
                     accepted=len(self.quotas.accepted), started_attempts=len(self.quotas.started),
                     completed_attempts=len(self.quotas.done), parallel=self.plan["parallel"],
                     tasks_complete=sum(row["successes"] == QUOTA for row in coverage),
                     tasks_exhausted=sum(row["exhausted"] for row in coverage),
                     by_suite=dict(counts), project_used_bytes=self.project_used_bytes,
                     storage_check_error=self.storage_check_error, free_gib=round(shutil.disk_usage(self.out).free / 2**30, 3), **extra)
        write_json(self.out / "status.json", state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
        self.last_report = time.monotonic()

    def wait_for_prior(self):
        clear = 0
        while True:
            status = read_result(self.prior / "evaluations/step-000030/status.json") if self.prior else {}
            process = read_result(self.prior / "process.json") if self.prior else {}
            ready = not self.prior or (status.get("stage") == "completed" and status.get("valid") == 960 and process.get("status") == "complete")
            used = {}
            if ready:
                data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                                "--format=csv,noheader,nounits"], text=True)
                used = {int(i): int(m) for i, m in (line.split(",") for line in data.splitlines()) if int(i) in self.gpus}
                clear = clear + 1 if len(used) == len(self.gpus) and max(used.values()) < 2000 else 0
                if clear >= 2:
                    self.report("target_gpus_available", gpu_memory_mib=used)
                    return
            if time.monotonic() - self.last_report >= 30:
                self.report("waiting_for_gpus" if ready else "waiting_for_step30_evaluation",
                            prior_stage=status.get("stage"), prior_valid=status.get("valid"),
                            prior_process_status=process.get("status"), gpu_memory_mib=used)
            time.sleep(10)

    def start_services(self):
        logs = self.out / f"services-{time.time_ns()}"
        command = [sys.executable, "-u", "-m", "simplevla.eval.serve", "--strategy", "harness",
                   "--qwen-checkpoint", self.plan["model"], "--model", MODEL,
                   "--vllm-python", self.plan["vllm_python"], "--qwen-gpus", ",".join(map(str, self.plan["planner_gpus"])),
                   "--sam-checkpoint", self.plan["sam_checkpoint"], "--sam-gpu", str(self.plan["sam_gpu"]),
                   "--openpi-root", self.plan["openpi_root"], "--pi-checkpoint", self.plan["pi_checkpoint"],
                   "--pi-gpus", str(self.plan["pi_gpu"]), "--gpu-memory-utilization", str(self.plan["vllm_memory_utilization"]),
                   "--max-num-seqs", str(self.plan["vllm_max_num_seqs"]),
                   "--max-model-len", "8192", "--start-timeout", "1200", "--flashinfer-py311-overlay",
                   "--vllm-port", "19600", "--sam-port", "19614", "--openpi-port", "19621", "--logs", str(logs)]
        write_json(self.out / "service-command.json", command)
        with (self.out / "service-supervisor.log").open("a") as stream:
            self.service = subprocess.Popen(command, cwd=self.snapshot, env=self.env, stdout=stream,
                                            stderr=subprocess.STDOUT, start_new_session=True)
        endpoints = SimpleNamespace(strategy="harness", planner="chat", model=MODEL,
                                    planner_url="http://127.0.0.1:19600/v1", sam_url="http://127.0.0.1:19614",
                                    vla_backend="openpi", openpi_host="127.0.0.1", openpi_port=19621, openpi_ports="")
        deadline = time.monotonic() + 1200
        while True:
            if self.service.poll() is not None:
                raise RuntimeError(f"teacher services exited; inspect {logs}")
            try:
                check_endpoints(endpoints, timeout=3)
                self.transport_smoke(endpoints)
                break
            except (OSError, ValueError, TimeoutError):
                if time.monotonic() > deadline:
                    raise RuntimeError("teacher services readiness timed out")
                if time.monotonic() - self.last_report >= 30:
                    self.report("starting_services", service_pid=self.service.pid)
                time.sleep(3)
        smoke = self.out / "validation" / f"tools-{time.time_ns()}"
        smoke.parent.mkdir(parents=True, exist_ok=True)
        with smoke.with_suffix(".log").open("w") as stream:
            subprocess.run([sys.executable, "-u", "-m", "simplevla.sft.pro_smoke", "--bank", str(self.bank),
                            "--out", str(smoke), "--tools"], cwd=self.snapshot,
                           env={**self.env, "MUJOCO_EGL_DEVICE_ID": str(self.plan["sam_gpu"])},
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
        self.report("services_ready", service_pid=self.service.pid, six_image_tool_call="passed",
                    real_tool_smoke=str(smoke))

    def transport_smoke(self, endpoints):
        from openai import OpenAI
        from simplevla.harness.protocol import tool_schemas, parse_call
        parts = [dict(type="text", text="Transport test. Inspect these six images, then call stop exactly once.")]
        for _ in range(3):
            for camera in ("front", "wrist"):
                data = base64.b64encode((Path(self.plan["smoke_dir"]) / f"00000_{camera}.jpg").read_bytes()).decode()
                parts.append(dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + data)))
        response = OpenAI(base_url=endpoints.planner_url, api_key="EMPTY", max_retries=0).chat.completions.create(
            model=MODEL, messages=[dict(role="user", content=parts)], tools=tool_schemas(1),
            tool_choice="auto", temperature=0, top_p=1, max_tokens=768, timeout=180,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        (self.out / "six-image-tool-call.json").write_text(response.model_dump_json(indent=2) + "\n")
        calls = response.choices[0].message.tool_calls
        if len(calls or []) != 1 or calls[0].function.name != "stop":
            raise RuntimeError("teacher six-image tool-call smoke failed")
        parse_call(calls[0].function.name, calls[0].function.arguments)

    def command(self, cell, folder):
        return [sys.executable, "-u", "-m", "simplevla.sft.pro_episode", "--benchmark", "libero-pro",
                "--suite", cell.suite, "--task", str(cell.task_id), "--init-id", str(cell.init_id),
                "--seed", str(cell.seed), "--init-sha256", cell.init_sha256,
                "--initial-state-bank", str(self.bank), "--strategy", "harness", "--model", MODEL,
                "--harness-version", "4", "--behavior-profile", "h1",
                "--planner-url", "http://127.0.0.1:19600/v1", "--sam-url", "http://127.0.0.1:19614",
                "--openpi-port", "19621", "--max-turns", "20", "--max-steps",
                "600" if cell.suite.startswith("libero_10_") else "400",
                "--episode-seconds", "600", "--record-video", "--out", str(folder)]

    def episode(self, cell, folder, gpu):
        command = self.command(cell, folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with folder.with_suffix(".log").open("w") as stream:
            with self.children_lock:
                if self.stopping.is_set():
                    return
                process = subprocess.Popen(command, cwd=self.snapshot,
                                           env={**self.env, "MUJOCO_EGL_DEVICE_ID": str(gpu)},
                                           stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                self.children[process.pid] = process
                write_json(folder.with_suffix(".process.json"), dict(pid=process.pid, command=command))
            try:
                code = process.wait(timeout=690)
                if code and not (folder / "result.json").exists():
                    folder.mkdir(exist_ok=True)
                    write_json(folder / "result.json", dict(valid=False, reason="infra_error", error=f"exit {code}"))
            except subprocess.TimeoutExpired:
                stop_owned(process)
                folder.mkdir(exist_ok=True)
                write_json(folder / "result.json", dict(valid=False, reason="infra_error", error="hard timeout"))
            finally:
                with self.children_lock:
                    self.children.pop(process.pid, None)

    def finish(self, row):
        folder = Path(row["folder"])
        accepted, reasons, result = quality(folder, self.quotas.cells[row["cell"]])
        done = dict(event="done", identity=row["identity"], accepted=accepted,
                    quality_reasons=reasons, valid=result.get("valid") is True,
                    success_at_stop=result.get("success_at_stop") is True,
                    result_reason=result.get("reason"), semantic_review="pending",
                    turns=result.get("turns"), worker_wall_s=result.get("worker_wall_s"),
                    tool_counts=result.get("tool_counts"), error=result.get("error"))
        self.record(done)
        if accepted:
            with (self.out / "accepted.jsonl").open("a") as stream:
                stream.write(json.dumps({**vars(self.quotas.cells[row["cell"]]),
                                         "episode_dir": row["folder"], "attempt": row["attempt"],
                                         "semantic_review": "pending"}) + "\n")
        return done

    def recover(self):
        for identity, row in list(self.quotas.started.items()):
            if identity in self.quotas.done:
                continue
            meta = read_result(Path(row["folder"]).with_suffix(".process.json"))
            pid = meta.get("pid")
            if pid:
                try:
                    cmd = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
                    if row["folder"].encode() in cmd and b"simplevla.sft.pro_episode" in cmd:
                        os.killpg(pid, signal.SIGTERM)
                        for _ in range(30):
                            if not (Path("/proc") / str(pid)).exists():
                                break
                            time.sleep(1)
                        else:
                            os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except FileNotFoundError:
                    pass
            self.finish(row)
        # The journal is authoritative even if a crash interrupted index writing.
        with (self.out / "accepted.jsonl").open("w") as stream:
            for key, done in self.quotas.accepted.items():
                row = self.quotas.started[done["identity"]]
                stream.write(json.dumps({**vars(self.quotas.cells[key]), "episode_dir": row["folder"],
                                         "attempt": row["attempt"], "semantic_review": "pending"}) + "\n")

    def storage_headroom(self):
        interval = 30 if self.project_used_bytes is None else 120
        if time.monotonic() - self.last_storage_check >= interval:
            try:
                self.project_used_bytes, warnings = project_usage_bytes(Path(self.plan.get("storage_root", self.out)))
                self.storage_check_error = None
                if warnings:
                    print(json.dumps(dict(event="storage_check_warning", time_beijing=stamp(),
                                          warnings=warnings, action="accepted_vanished_paths")), flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                # Unknown usage must pause new work, not kill already running episodes.
                self.project_used_bytes = None
                self.storage_check_error = repr(exc)
            self.last_storage_check = time.monotonic()
        if self.project_used_bytes is None:
            return "paused_storage_check", 0.0
        budget_free = (self.plan["project_budget_bytes"] - self.project_used_bytes) / 2**30
        floor = self.plan.get("min_free_gib", 10)
        free = min(shutil.disk_usage(self.out).free / 2**30, budget_free + floor)
        return ("collecting" if free >= floor + 2 else "paused_low_disk"), free

    def collect(self):
        tasks = sorted(self.quotas.tasks, key=lambda key: (key[1], list(self.quotas.tasks).index(key)))
        pending = deque(task for task in tasks if self.quotas.next(task))
        active, slots, invalid = {}, deque(self.plan["render_slots"]), 0
        pool = ThreadPoolExecutor(max_workers=self.plan["parallel"])
        launched = 0
        try:
            while pending or active:
                if self.service.poll() is not None:
                    raise RuntimeError("teacher service exited during collection")
                # Leave room for in-flight episodes; transient scans must not terminate them.
                stage, free = self.storage_headroom()
                while pending and slots and stage == "collecting" and (not self.pilot_attempts or launched < self.pilot_attempts):
                    task = pending.popleft()
                    item = self.quotas.next(task)
                    if item is None:
                        continue
                    cell, attempt = item
                    folder = self.out / "rollout" / cell.key / f"attempt-{attempt:06d}"
                    gpu = slots.popleft()
                    row = dict(event="start", identity=f"{cell.key}/{attempt}", cell=cell.key,
                               attempt=attempt, folder=str(folder), render_gpu=gpu)
                    self.record(row)
                    launched += 1
                    active[pool.submit(self.episode, cell, folder, gpu)] = (task, row, gpu)
                finished, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED) if active else (set(), set())
                for future in finished:
                    task, row, gpu = active.pop(future)
                    future.result()
                    result = self.finish(row)
                    invalid = 0 if result["valid"] else invalid + 1
                    if invalid >= 32:
                        raise RuntimeError("32 consecutive infrastructure failures; inspect episodes before resuming")
                    slots.append(gpu)
                    if self.quotas.next(task):
                        pending.append(task)
                if time.monotonic() - self.last_report >= 15:
                    self.report(stage, active=len(active), queued_tasks=len(pending), peak_parallel=self.plan["parallel"])
                if self.pilot_attempts and launched >= self.pilot_attempts and not active:
                    self.report("pilot_completed", active=0, pilot_attempts=launched)
                    return
                if not active:
                    time.sleep(2)
        finally:
            self.stopping.set()
            with self.children_lock:
                processes = list(self.children.values())
            for process in processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for process in processes:
                stop_owned(process)
            pool.shutdown(wait=True, cancel_futures=True)
        self.report("completed" if len(self.quotas.accepted) == 1600 else "exhausted_with_shortfall", active=0)

    def run(self):
        with (self.out / ".collector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.prepare()
                self.recover()
                self.wait_for_prior()
                self.start_services()
                self.collect()
            except BaseException as exc:
                self.report("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
                raise
            finally:
                if self.service is not None:
                    stop_owned(self.service)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, help="Optional dependency on an A800 step-30 run")
    parser.add_argument("--host-config", type=Path, help="JSON with host paths and physical GPU slots")
    parser.add_argument("--pilot-attempts", type=int, default=0, help="Finish this many real attempts, then stop; journal is retained")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    collection = Collection(args.out, args.bank, args.prior_run,
                            json.loads(args.host_config.read_text()) if args.host_config else None,
                            args.pilot_attempts)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if args.prepare_only:
        collection.prepare()
        collection.report("prepared")
    else:
        collection.run()


if __name__ == "__main__":
    main()
