"""Run the frozen π0.5 policy with the native task instruction."""

import json
import time

from simplevla.harness.runtime import BudgetExpired


def run_baseline(runtime, args, folder):
    images = folder / "frames"
    images.mkdir()
    runtime.observation(images)
    started = time.monotonic()
    runtime.deadline = started + args.episode_seconds
    chunks = 0
    with (folder / "trajectory.jsonl").open("x", encoding="utf-8") as trace:
        while not runtime.success and runtime.steps < runtime.max_steps:
            if runtime.remaining() <= 0:
                break
            start_step = runtime.steps
            start = time.monotonic()
            try:
                for action in runtime.policy_actions(runtime.task):
                    runtime._step(action)
                    if runtime.success:
                        break
            except BudgetExpired:
                pass
            chunks += 1
            trace.write(json.dumps({
                "chunk": chunks, "start_step": start_step, "end_step": runtime.steps,
                "elapsed_s": round(time.monotonic() - start, 3),
            }) + "\n")
    final, paths = runtime.observation(images)
    if runtime.success:
        reason = "native_success"
    elif runtime.steps >= runtime.max_steps:
        reason = "step_limit"
    else:
        reason = "time_limit"
    return {
        "valid": True, "success": runtime.success, "reward": float(runtime.success),
        "scoring": "native_success", "reason": reason, "ever_success": runtime.success,
        "first_success_step": runtime.first_success_step,
        "success_at_end": runtime.success, "steps": runtime.steps, "chunks": chunks,
        "turns": 0, "elapsed_s": round(time.monotonic() - started, 3),
        "task_language": runtime.task, "final_observation": final,
        "final_images": {label: str(p.relative_to(folder)) for label, p in paths.items()},
    }
