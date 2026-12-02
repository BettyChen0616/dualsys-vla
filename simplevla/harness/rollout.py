"""Run one SimpleVLA episode and save replayable planner requests and receipts."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import time

from simplevla.harness.planners import ChatPlanner, CodexPlanner
from simplevla.harness.protocol import ProtocolError, TOOLS, parse_call, update_goals, decision_metadata
from simplevla.harness.feedback import action_feedback
from simplevla.harness.runtime import BudgetExpired, Runtime


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def run_episode(runtime, planner, args, folder):
    frame_dir = folder / "frames"
    frame_dir.mkdir()
    history, snapshots = [], []
    plan = ""
    version = getattr(args, "harness_version", 1)
    goals, cached_sam, rejected_moves = {}, {}, {}
    goal_feedback = None
    decision_feedback = []
    decision_format_errors = goal_update_errors = 0
    last_sam_query = None
    consecutive_sam = repeated_sam = repeated_moves = 0
    started = time.monotonic()
    runtime.deadline = started + args.episode_seconds
    errors = 0
    protocol_errors = 0
    planner_elapsed = 0.0
    tool_calls = dict.fromkeys(TOOLS, 0)
    tool_elapsed = dict.fromkeys(TOOLS, 0.0)
    reason = "turn_limit"
    final_step_check = getattr(args, "final_step_check", False)
    external_limits = getattr(args, "external_limits", False)
    if final_step_check and external_limits:
        raise ValueError("choose either legacy prompted final checks or ordinary external limits")
    allow_final_decision = final_step_check or external_limits
    final_checks = 0
    terminal_reason = None
    with (folder / "trajectory.jsonl").open("x", encoding="utf-8", buffering=1) as trace:
        # The external limiter may inspect one ordinary decision without executing a tool.
        for turn in range(args.max_turns + int(allow_final_decision)):
            at_step_limit = runtime.steps >= runtime.max_steps
            at_turn_limit = turn >= args.max_turns
            terminal_check = allow_final_decision and final_checks == 0 and (
                at_step_limit or (external_limits and at_turn_limit))
            if runtime.remaining() <= 0 or (at_step_limit and not terminal_check):
                reason = "time_limit" if runtime.remaining() <= 0 else "step_limit"
                break
            if at_turn_limit and not terminal_check:
                break
            if terminal_check:
                final_checks += 1
                terminal_reason = "step_limit" if at_step_limit else "turn_limit"
            observed, paths = runtime.observation(frame_dir)
            if not snapshots or snapshots[-1][0]["observation_id"] != observed["observation_id"]:
                snapshots.append((observed, paths))
                snapshots = snapshots[-3:]
                cached_sam.clear()
                rejected_moves.clear()
            context = {
                "task": runtime.task, "current_observation": observed,
                "observation_history": [obs for obs, _ in snapshots],
                "recent_turns": history[-3:],
            }
            if version >= 2:
                context.update(
                    goal_state=goals.copy(),
                    assess_previous_action=bool(history and history[-1]["tool"] in {"move_to", "vla"}
                                                and history[-1]["arguments"] is not None),
                )
                if goal_feedback:
                    context["goal_state_feedback"] = goal_feedback
                if version == 3:
                    context["harness_version"] = 3
                    context["required_decision_lines"] = (
                        (["Action assessment: JSON with status and evidence"]
                         if context["assess_previous_action"] else [])
                        + (["Goal updates: JSON array initializing all final goals"] if not goals else [])
                        + ["Subtask: objective of the next tool call (required even after SAM)"]
                    )
                    if context["assess_previous_action"]:
                        previous = history[-1]
                        context["previous_action"] = {
                            "tool": previous["tool"], "subtask": previous.get("subtask"),
                            "arguments": previous["arguments"],
                        }
                    if decision_feedback:
                        context["decision_feedback"] = decision_feedback
            else:
                context = {"task": runtime.task, "previous_plan": plan, **context}
            if terminal_check and final_step_check:
                context["final_step_check"] = {
                    "read_only": True,
                    "instruction": (
                        "The control-step budget is exhausted. This is your only final observation "
                        "and decision; no further SAM, move_to or VLA calls will execute. "
                        "Assess the previous action using the final images and feedback. "
                        "Call stop only if every task goal is visibly complete. Otherwise explain "
                        "what remains incomplete or uncertain and request the next tool you would "
                        "need; it will be recorded but not executed, and the episode will end "
                        "as step_limit. Budget exhaustion is not evidence of task completion."
                    ),
                }
            images = [
                (f"observation {obs['observation_id']} {camera}", path)
                for obs, frame_paths in snapshots for camera, path in frame_paths.items()
            ]
            entry = {
                "turn": turn, "context": context, "images": [
                    {"label": label, "path": str(path.relative_to(folder))}
                    for label, path in images
                ],
            }
            if terminal_check:
                if external_limits:
                    # Private trace metadata; never included in the planner request.
                    entry["terminal_decision"] = True
                    entry["terminal_reason"] = terminal_reason
                else:
                    entry["final_step_check"] = True
            start = time.monotonic()
            name = None
            try:
                decision, name, raw_args = planner(
                    context, images, min(args.planner_timeout, runtime.remaining())
                )
                entry.update(decision=decision, tool=name, raw_arguments=raw_args)
                arguments = parse_call(name, raw_args)
            except ProtocolError as exc:
                entry["planner_elapsed_s"] = round(time.monotonic() - start, 3)
                entry["receipt"] = {"status": "protocol_error", "detail": str(exc)}
                errors += 1
                protocol_errors += 1
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                entry["planner_elapsed_s"] = round(time.monotonic() - start, 3)
                entry["receipt"] = {"status": "planner_timeout"}
                if runtime.remaining() > 0:
                    trace.write(_json(entry) + "\n")
                    raise RuntimeError("planner request timed out") from exc
                reason = "time_limit"
            else:
                errors = 0
                entry["planner_elapsed_s"] = round(time.monotonic() - start, 3)
                entry["arguments"] = arguments
                if version >= 2:
                    goal_feedback = update_goals(goals, decision, observed["observation_id"])
                    if version == 3:
                        metadata, decision_feedback = decision_metadata(
                            decision, context["assess_previous_action"])
                        entry.update(metadata)
                        entry["decision_feedback"] = list(decision_feedback)
                        entry["goal_state_feedback"] = goal_feedback
                        decision_format_errors += bool(decision_feedback)
                        goal_update_errors += bool(goal_feedback)
                else:
                    for line in decision.splitlines():
                        if line.lower().lstrip().startswith("plan:"):
                            plan = line.strip()[:1000]
                            break
                if runtime.remaining() <= 0:
                    reason = "time_limit"
                    entry["receipt"] = {"status": "budget"}
                elif name == "stop":
                    reason = "stop"
                    entry["receipt"] = {"status": "stopped"}
                    tool_calls[name] += 1
                    entry["tool_elapsed_s"] = 0.0
                elif terminal_check:
                    reason = terminal_reason
                    entry["receipt"] = {
                        "status": "budget", "executed": False,
                        "limit": terminal_reason,
                        "detail": "Tool request recorded but not executed by the external limiter.",
                    }
                    entry["tool_elapsed_s"] = 0.0
                else:
                    handlers = {
                        "sam": runtime.sam, "move_to": runtime.move_to, "vla": runtime.vla
                    }
                    tool_calls[name] += 1
                    tool_start = time.monotonic()
                    try:
                        key = (observed["observation_id"], _json(arguments))
                        if version >= 2 and name == "sam":
                            consecutive_sam = consecutive_sam + 1 if last_sam_query == key else 0
                            last_sam_query = key
                            cache_hit = key in cached_sam
                            if not cache_hit:
                                cached_sam[key] = runtime.sam(**arguments)
                            repeated_sam += cache_hit
                            entry["receipt"] = {
                                **cached_sam[key], "cache_hit": cache_hit,
                                "consecutive_repeats": consecutive_sam,
                            }
                        elif version >= 2 and name == "move_to":
                            if key in rejected_moves:
                                repeated_moves += 1
                                entry["receipt"] = {**rejected_moves[key], "repeated_rejection": True}
                            else:
                                receipt = runtime.move_to(**arguments)
                                entry["receipt"] = receipt
                                if receipt["steps"] == 0 and receipt["status"] in {
                                    "waypoint_required", "out_of_workspace", "stalled",
                                }:
                                    rejected_moves[key] = receipt
                        else:
                            entry["receipt"] = handlers[name](**arguments)
                    except BudgetExpired:
                        reason = "time_limit" if runtime.remaining() <= 0 else "step_limit"
                        entry["receipt"] = {"status": "budget"}
                    except Exception as exc:
                        entry["receipt"] = {"status": "tool_error", "type": type(exc).__name__}
                        trace.write(_json(entry) + "\n")
                        raise
                    finally:
                        duration = time.monotonic() - tool_start
                        entry["tool_elapsed_s"] = round(duration, 3)
                        tool_elapsed[name] += duration
                    if version == 3 and name in {"move_to", "vla"}:
                        after, after_paths = runtime.observation(frame_dir)
                        entry["receipt"]["action_feedback"] = action_feedback(
                            observed, after, paths, after_paths, entry["receipt"],
                            arguments, runtime.hz)
            planner_elapsed += entry["planner_elapsed_s"]
            if name != "sam" or "arguments" not in entry:
                last_sam_query = None
                consecutive_sam = 0
            entry["elapsed_s"] = round(time.monotonic() - start, 3)
            entry["result_observation_id"] = runtime.steps
            trace.write(_json(entry) + "\n")
            history.append({
                "observation_id": observed["observation_id"],
                "decision": entry.get("decision", "")[:2000],
                "tool": name, "arguments": entry.get("arguments"),
                "receipt": entry["receipt"],
                **({"subtask": entry.get("subtask")} if version == 3 else {}),
            })
            if reason in {"stop", "time_limit"}:
                break
            if terminal_check:
                reason = terminal_reason
                break
            if errors >= 3:
                reason = "protocol_error"
                break
            if runtime.remaining() <= 0 or (runtime.steps >= runtime.max_steps and not allow_final_decision):
                reason = "time_limit" if runtime.remaining() <= 0 else "step_limit"
                break

    final, paths = runtime.observation(frame_dir)
    solved = reason == "stop" and runtime.success
    ever = runtime.first_success_step is not None
    if solved:
        outcome = "success"
    elif ever and not runtime.success:
        outcome = "lost_after_success"
    elif reason == "stop":
        outcome = "premature_stop"
    elif runtime.success:
        outcome = "solved_at_timeout" if reason.endswith("_limit") else "solved_without_stop"
    else:
        outcome = "never_achieved"
    return {
        "valid": True, "reward": float(solved), "success": solved,
        "scoring": "success_at_stop", "success_at_stop": solved,
        "ever_success": ever, "success_at_end": runtime.success,
        "first_success_step": runtime.first_success_step,
        "last_success_step": runtime.last_success_step,
        "reason": reason, "outcome": outcome, "steps": runtime.steps, "turns": len(history),
        "elapsed_s": round(time.monotonic() - started, 3), "task_language": runtime.task,
        "simulated_s": round(runtime.steps / runtime.hz, 3),
        "planner_elapsed_s": round(planner_elapsed, 3),
        "protocol_errors": protocol_errors, "tool_calls": tool_calls,
        **({"sam_cache_hits": repeated_sam, "repeated_move_rejections": repeated_moves}
           if version >= 2 else {}),
        **({"harness_version": 3, "decision_format_errors": decision_format_errors,
            "goal_update_errors": goal_update_errors} if version == 3 else {}),
        "tool_elapsed_s": {name: round(seconds, 3) for name, seconds in tool_elapsed.items()},
        **({"final_step_check_enabled": True, "final_step_check_turns": final_checks,
            "normal_turns": len(history) - final_checks, "max_control_steps": runtime.max_steps}
           if final_step_check else {}),
        **({"termination_mode": "ordinary_external_limits", "terminal_decision_turns": final_checks,
            "terminal_decision_trigger": terminal_reason, "normal_turns": len(history) - final_checks,
            "max_control_steps": runtime.max_steps} if external_limits else {}),
        "final_observation": final,
        "final_images": {label: str(path.relative_to(folder)) for label, path in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero", "libero-pro"), default="libero")
    parser.add_argument("--suite")
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--init-id", type=int, default=0)
    parser.add_argument("--init-sha256")
    parser.add_argument("--initial-state-bank", type=Path,
                        help="verified CaPtain PRO frozen states and task instructions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strategy", choices=("harness", "pi05"), default="harness")
    parser.add_argument("--planner", choices=("chat", "codex"), default="chat")
    parser.add_argument("--harness-version", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--model")
    parser.add_argument("--planner-url", default=os.getenv("OPENAI_API_BASE", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=400)
    termination = parser.add_mutually_exclusive_group()
    termination.add_argument("--final-step-check", action="store_true",
                        help="allow one read-only planner decision after the control-step limit")
    termination.add_argument("--external-limits", action="store_true",
                             help="ordinary planner input with one read-only decision at step/turn limits")
    parser.add_argument("--episode-seconds", type=float, default=600)
    parser.add_argument("--planner-timeout", type=float, default=120)
    parser.add_argument("--sam-url", default="http://127.0.0.1:8114")
    parser.add_argument("--vla-backend", choices=("openpi", "rpent"), default="openpi")
    parser.add_argument("--openpi-host", default="127.0.0.1")
    parser.add_argument("--openpi-port", type=int, default=8221)
    parser.add_argument("--rpent-vla-url", default="http://127.0.0.1:8220")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in
               (args.max_turns, args.max_steps, args.episode_seconds, args.planner_timeout)):
        parser.error("budgets must be finite and positive")
    args.suite = args.suite or (
        "libero_spatial" if args.benchmark == "libero" else "libero_spatial_task"
    )
    args.model = args.model or ("gpt-6.2-sol" if args.planner == "codex" else "qwen3.5-4b")
    args.out = args.out.resolve()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("--out already exists; provide a new episode directory")
    config = {"protocol_version": args.harness_version}
    config.update({
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key != "out"
    })
    (args.out / "config.json").write_text(_json(config) + "\n", encoding="utf-8")
    worker_started = time.monotonic()
    try:
        with ExitStack() as resources:
            runtime = Runtime(args, resources)
            if args.harness_version == 3:
                state_log = resources.enter_context((args.out / "control_states.jsonl").open("x"))
                runtime.record_state = lambda state: state_log.write(_json(state) + "\n")
            if args.record_video:
                from simplevla.harness.video import EpisodeVideo

                video = EpisodeVideo(args.out / "episode.mp4", runtime.hz, runtime.raw)
                resources.callback(video.close)
                runtime.record_frame = video.append
                video.append(runtime.raw)
            if args.strategy == "pi05":
                from simplevla.eval.pi05 import run_baseline

                result = run_baseline(runtime, args, args.out)
            else:
                planner = (
                    CodexPlanner(args.model, args.harness_version, args.reasoning_effort)
                    if args.planner == "codex"
                    else ChatPlanner(args.model, args.planner_url, args.harness_version)
                )
                result = run_episode(runtime, planner, args, args.out)
            result["init_state_sha256"] = runtime.init_sha256
            if args.record_video:
                result["video"] = video.metadata()
    except Exception as exc:
        result = {"valid": False, "reason": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
    result["worker_wall_s"] = round(time.monotonic() - worker_started, 3)
    temporary = args.out / ".result.json.tmp"
    temporary.write_text(_json(result) + "\n", encoding="utf-8")
    temporary.replace(args.out / "result.json")
    print(_json(result))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
