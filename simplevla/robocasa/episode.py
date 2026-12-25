"""Record a real RoboCasa episode with H1 decisions and native success-at-stop."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

from .configuration import ROOT, activate, load


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task-name", required=True)
    p.add_argument("--split", choices=["atomic", "composite_seen", "composite_unseen"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--render-gpu", type=int, required=True)
    p.add_argument("--planner-url", default="http://127.0.0.1:19800/v1")
    p.add_argument("--sam-url", default="http://127.0.0.1:19814")
    p.add_argument("--vla-url", default="http://127.0.0.1:19821")
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--episode-seconds", type=float)
    p.add_argument("--planner-timeout", type=float, default=120)
    p.add_argument("--expected-initial-state-sha256")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--probe", action="store_true", help="exercise SAM, release and RLDX on a non-collection seed")
    args = p.parse_args(argv)
    args.episode_seconds = args.episode_seconds or (1800 if args.split == "atomic" else 3600)
    args.behavior_profile, args.external_limits = "h1", False
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "frames").mkdir()
    activate()
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.pop("RLDX_RESET_SEED", None)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from rpent.utils.egl import cuda_to_egl_map
    egl_devices = cuda_to_egl_map()
    if args.render_gpu not in egl_devices:
        raise RuntimeError(f"No NVIDIA EGL device for GPU {args.render_gpu}: {egl_devices}")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_devices[args.render_gpu])
    from simplevla.harness_v4.agent import Agent
    from .planner import RoboCasaPlanner, tool_schemas
    from .prompts import system_prompt, task_prompt, RoboCasaMemory
    system = system_prompt(args.task_name, args.max_turns, args.episode_seconds)
    from .runtime import Runtime
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(framework_version=4, protocol_version=1, quality_policy="optional_decision_v1",
                  scene_seed_source="cli_seed_identity", use_reset_seed_override=False,
                  render_backend="egl", egl_device_id=egl_devices[args.render_gpu],
                  coordinate_frame="world", enable_thinking=False, temperature=0,
                  vla_instruction_policy="harness_vla_full_live_task", vla_action_steps_per_chunk=8,
                  rldx_sources=load(ROOT / "configs/robocasa/dependencies.lock.json"),
                  system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                  task_prompt_sha256=hashlib.sha256(task_prompt(args.task_name).encode()).hexdigest(),
                  source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for folder in (ROOT / "simplevla/robocasa", ROOT / "simplevla/harness_v4")
                                 for p in folder.glob("*.py")})
    write(args.out / "config.json", config)
    write(args.out / "tools.json", tool_schemas())
    (args.out / "system.txt").write_text(system)
    (args.out / "task_prompt.txt").write_text(task_prompt(args.task_name))
    start, agent = time.monotonic(), None
    try:
        with ExitStack() as resources:
            def sink(name):
                stream = resources.enter_context((args.out / name).open("x", buffering=1))
                return lambda value: stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            emit, audit, state = sink("trajectory.jsonl"), sink("audit.jsonl"), sink("control_states.jsonl")
            runtime = Runtime(args, resources, args.out / "frames", state, audit)
            config.update(task_language=runtime.task, control_hz=runtime.hz, initial_state_sha256=runtime.init_sha256)
            write(args.out / "config.json", config)
            import imageio.v2 as imageio
            video = imageio.get_writer(str(args.out / "episode.mp4"), fps=runtime.hz,
                                      codec="libx264", quality=6, macro_block_size=1,
                                      ffmpeg_params=["-threads", "1"])
            resources.callback(video.close)
            runtime.record_frame = video.append_data
            video.append_data(runtime.env.render_camera("agentview", height=256, width=256))
            if args.probe:
                import numpy as np
                initial = runtime.observe()
                grounding = runtime.sam(["drawer handle"], "front")
                release = runtime.move_to(*runtime.env.eef_pos.tolist(), gripper="open")
                assert release["data"]["gripper_phase_steps"] == 8, release
                first = runtime.vla(runtime.task, .4)
                second = runtime.vla(runtime.task, .4)
                assert first["data"]["policy_calls"] > 0 and second["data"]["policy_calls"] > 0
                assert runtime.primitives._pos_jac is None
                target = runtime.env.eef_pos + np.array([0., 0., .04])
                after_vla_move = runtime.move_to(*target.tolist(), gripper="keep")
                assert after_vla_move["status"] == "completed", after_vla_move
                assert np.isfinite(runtime.env.eef_pos).all()
                assert first["data"]["effective_instruction"] == runtime.task
                result = {"valid": True, "success": False, "reason": "tool_probe",
                          "steps": runtime.steps, "initial": initial, "final": runtime.observe(),
                          "grounding": grounding, "release": release, "vla_first": first, "vla_continuation": second,
                          "post_vla_move": after_vla_move}
            elif args.smoke:
                runtime.observe()
                result = {"valid": True, "success": False, "reason": "render_smoke",
                          "task_language": runtime.task, "initial_state_sha256": runtime.init_sha256,
                          "control_hz": runtime.hz, "eef_xyz_m": runtime.env.eef_pos.tolist()}
            else:
                planner = RoboCasaPlanner(args.model, args.planner_url, profile="h1", system=system)
                agent = Agent(planner, runtime, args, emit, audit)
                agent.memory = RoboCasaMemory("h1")
                result = agent.run()
                result["initial_state_sha256"] = runtime.init_sha256
            result["task_language"] = runtime.task
    except Exception as exc:
        result = agent.result() if agent is not None and hasattr(agent, "started") else {}
        result.update(valid=False, success=False, reason="infra_error", error=f"{type(exc).__name__}: {exc}")
        import traceback
        (args.out / "error.txt").write_text(traceback.format_exc())
    result.update(worker_wall_s=round(time.monotonic()-start, 3), benchmark="robocasa365",
                  task_name=args.task_name, split=args.split, seed=args.seed)
    write(args.out / "result.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
