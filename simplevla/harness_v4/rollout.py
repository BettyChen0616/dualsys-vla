"""H4 episode lifecycle and durable trajectory/audit artifacts."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time
from . import UPSTREAM_COMMIT, UPSTREAM
from .agent import Agent
from .planner import Planner, CodexPlanner
from .runtime import Runtime
from .protocol import system_prompt, tool_schemas
from simplevla.eval.contract import write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=("libero", "libero-pro"), default="libero")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--init-id", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-sha256")
    p.add_argument("--assets-dir", type=Path)
    p.add_argument("--initial-state-bank", type=Path)
    p.add_argument("--strategy", choices=("harness",), default="harness")
    p.add_argument("--harness-version", type=int, choices=(4,), default=4)
    p.add_argument("--behavior-profile", choices=("h1", "h4"), default="h1",
                   help="H1 policy behavior in the current framework (default), or earlier H4")
    p.add_argument("--planner", choices=("chat", "codex"), default="chat")
    p.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    p.add_argument("--codex-budget-dir", type=Path,
                   help="enable quota-guarded subscription teacher collection")
    p.add_argument("--allow-uncapped-codex", action="store_true",
                   help="explicitly accept that Codex CLI cannot enforce max_tokens=8192")
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--planner-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-steps", type=int,
                   help="default: 600 for long suites, otherwise 400")
    p.add_argument("--episode-seconds", type=float, default=600)
    p.add_argument("--planner-timeout", type=float, default=120)
    p.add_argument("--external-limits", action="store_true", default=None,
                   help="allow one ordinary read-only terminal decision; H1 default is hard limits")
    p.add_argument("--sam-url", default="http://127.0.0.1:8114")
    p.add_argument("--vla-backend", choices=("openpi", "rpent"), default="openpi")
    p.add_argument("--openpi-host", default="127.0.0.1")
    p.add_argument("--openpi-port", type=int, default=8221)
    p.add_argument("--rpent-vla-url", default="http://127.0.0.1:8220")
    p.add_argument("--record-video", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.codex_budget_dir and (args.planner != "codex" or args.behavior_profile != "h1"
                                 or not args.allow_uncapped_codex):
        p.error("quota-guarded collection requires H1 Codex and --allow-uncapped-codex")
    if args.max_steps is None:
        args.max_steps = 600 if args.suite in {
            "libero_10", "libero_90", "libero_10_task", "libero_10_swap"} else 400
    if args.external_limits is None:
        args.external_limits = args.behavior_profile == "h4"
    if not all(math.isfinite(v) and v > 0 for v in
               (args.max_turns, args.max_steps, args.episode_seconds, args.planner_timeout)):
        p.error("budgets must be finite and positive")
    return args


def main():
    args = parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    frames = args.out / "frames"
    frames.mkdir()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    h1 = args.behavior_profile == "h1"
    config.update(protocol_version=1 if h1 else 4, framework_version=4,
                  receipt_version="receipt.v1", upstream_commit=UPSTREAM_COMMIT,
                  enable_thinking=False, temperature=0, max_output_tokens=768 if h1 else 1024,
                  planner_response_format="native_function_call" if h1 else "json_decision",
                  system_sha256=hashlib.sha256(system_prompt(args.behavior_profile).encode()).hexdigest(),
                  frame="table", primitive_frame="table", replan_steps=5,
                  source_hashes={str(f.name): hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in Path(__file__).parent.glob("*.py")})
    if args.planner == "codex":
        config.update(enable_thinking=None, temperature=None, max_output_tokens=None,
                      reasoning_effort=args.reasoning_effort,
                      planner_response_format="structured_json_adapter",
                      requested_max_output_tokens=8192 if args.codex_budget_dir else None,
                      server_token_cap_supported=False)
    from x_harness.benchmarks.libero.primitives import MACRO
    from simplevla.harness import runtime as native_module
    from simplevla.harness import protocol as native_protocol
    config["native_protocol_sha256"] = hashlib.sha256(Path(native_protocol.__file__).read_bytes()).hexdigest()
    config["upstream_source_hashes"] = {
        name: hashlib.sha256((UPSTREAM / "x_harness" / name).read_bytes()).hexdigest()
        for name in ("harness/rescue.py", "harness/vlm.py", "benchmarks/libero/primitives.py")}
    config["native_runtime_sha256"] = hashlib.sha256(Path(native_module.__file__).read_bytes()).hexdigest()
    config["motion_parameters"] = {"controller": "h1_native" if h1 else "x_harness_primitive",
                                    "arrival_tolerance_m": .012, "move_max_steps": 80,
                                    "gripper_after_reach_steps": 8,
                                    **({"action_scale_m": .05, "axis_action_clip": .5,
                                        "stall_steps": 20, "stall_progress_m": .001} if h1 else {"upstream": MACRO})}
    (args.out / "system.txt").write_text(system_prompt(args.behavior_profile))
    if h1:
        write_json(args.out / "tools.json", tool_schemas(1))
    write_json(args.out / "manifest.json", config)
    write_json(args.out / "config.json", config)
    started, agent = time.monotonic(), None
    try:
        with ExitStack() as resources:
            trace = resources.enter_context((args.out / "trajectory.jsonl").open("x", buffering=1))
            audit = resources.enter_context((args.out / "audit.jsonl").open("x", buffering=1))
            states = resources.enter_context((args.out / "control_states.jsonl").open("x", buffering=1))
            emit = lambda f, value: f.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")
            runtime = Runtime(args, resources, frames)
            runtime.record_state = lambda value: emit(states, value)
            runtime.record_audit = lambda value: emit(audit, value)
            if args.record_video:
                from simplevla.harness.video import EpisodeVideo
                video = EpisodeVideo(args.out / "episode.mp4", runtime.hz, runtime.raw)
                resources.callback(video.close)
                runtime.record_frame = video.append
                video.append(runtime.raw)
            planner = (Planner(args.model, args.planner_url, profile=args.behavior_profile) if args.planner == "chat" else
                       CodexPlanner(args.model, args.reasoning_effort, profile=args.behavior_profile))
            if args.codex_budget_dir:
                from simplevla.sft.astra_planner import CollectionCodexPlanner
                planner = CollectionCodexPlanner(args.model, args.reasoning_effort,
                                                 args.codex_budget_dir, args.out)
            agent = Agent(planner, runtime, args, lambda value: emit(trace, value), lambda value: emit(audit, value))
            result = agent.run()
            result["init_state_sha256"] = runtime.init_sha256
            if args.record_video:
                result["video"] = video.metadata()
    except Exception as exc:
        result = agent.result() if agent is not None and hasattr(agent, "started") else {}
        result.update(valid=False, success=False, reason="infra_error", error=f"{type(exc).__name__}: {exc}")
    result["worker_wall_s"] = round(time.monotonic()-started, 3)
    write_json(args.out / "result.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
