"""DualSys-specific robot factory built on the pinned RPent LIBERO backend."""

from dataclasses import replace

from robots.libero import robot_spec as libero
from robots.libero.lento.motion import DynamicMotionConfig
from robots.libero.lento.prompts import code_system_prompt, stateless_code_prompt

from simplevla.lento.policy import OpenPiSession
from simplevla.lento.toolkit import LentoVlaToolkit


def _arguments(parser, use_dashboard):
    libero._add_cli_args(parser, use_dashboard)
    parser.set_defaults(code_api="lento")
    parser.add_argument("--pi-host", default="127.0.0.1")
    parser.add_argument("--pi-port", type=int, required=True)
    parser.add_argument("--pi-timeout-s", type=float, default=60.0)


def _config(args):
    if args.code_api != "lento":
        raise ValueError("libero_vla requires --code-api lento")
    config = libero._parse_config(args)
    config.task_desc["openpi"] = {
        "host": args.pi_host,
        "port": args.pi_port,
        "timeout_s": args.pi_timeout_s,
    }
    return config


def _guidance(variables=None):
    """Extend the robot instructions without changing history or context layout."""
    stateless = (variables or {}).get("planner") == "stateless"
    prompt = (stateless_code_prompt if stateless else code_system_prompt)(variables)
    sections = dict(prompt.sections if stateless else prompt)
    general = sections["GENERAL"]
    general = general.replace("ground,\nand finish.", "ground, vla, and finish.")
    general = general.replace(
        "Use move_pose/move_delta and set_gripper for grasping and articulated contacts.",
        "For manual control use move_pose/move_delta and set_gripper.",
    ).replace(
        "Automatic cuRobo pick is disabled. Use ground for visible surface points,",
        "For manual grasping use ground for visible surface points,",
    )
    general = general.replace(" No VLA or cuRobo place.", "")
    sections["GENERAL"] = (
        general
        + """
Choose between manual geometry and robo.vla(instruction="...", max_steps=40).
The frozen visual policy accepts a concrete language instruction and sees the
current scene. No ground call or coordinates are needed for vla. It runs up to
max_steps physical controls, predicting again every five steps. Prefer to end
the cell after vla and inspect the fresh images and robot state. Completed
means the call ran. Verify grasp and placement visually. Continue with vla,
correct with geometry, or finish according to the new evidence."""
    )
    sections["CAPABILITIES"] += ", vla"
    return replace(prompt, sections=sections) if stateless else sections


def _dashboard(args):
    result = libero._resolve_dashboard(args)
    return {**result, "primitives": (*result["primitives"], "vla")}


def get_robot_spec():
    base = libero.get_robot_spec()
    return replace(
        base,
        name="libero_vla",
        add_cli_args=_arguments,
        parse_config=_config,
        prompts=replace(base.prompts, code_system=_guidance),
        resolve_dashboard=_dashboard,
    )


def get_toolkit(
    *,
    runtime_kwargs,
    dashboard_events,
    config,
    mode="evaluation",
    attempts_per_session=0,
    state_output_dir=None,
):
    desc = config.task_desc
    return LentoVlaToolkit(
        policy=OpenPiSession(**desc["openpi"]),
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        pointing_mode=desc["pointing_mode"],
        dynamic_motion=DynamicMotionConfig(**desc["dynamic_motion"]),
        mode=mode,
        state_output_dir=state_output_dir,
    )
