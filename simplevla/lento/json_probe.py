"""Diagnostic JSON-only planner for a private LIBERO simulator. No code execution."""

import argparse
import base64
import json
import time
from contextlib import closing
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from robots.libero.env_client import LiberoEnvClient
from robots.libero.lento.surface import LentoLiberoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .policy import OpenPiSession
from .toolkit import LentoVlaToolkit

GEOMETRY = frozenset({"move_pose", "move_delta", "ground", "set_gripper", "finish"})
RULES = """Operate the simulated LIBERO robot. Choose one listed tool using JSON arguments.
The two current views are agentview and wrist. Ground uses the current observation_id.
Motion coordinates are world meters. Gripper -1 opens, +1 closes, hold preserves the target.
Check the new images after each action. Completed means the tool ran. The environment
verifies success. Never output code."""
VLA_RULES = """ The frozen vla policy takes the language task directly and sees current RGB and
proprioception. Choose it freely or use manual tools to prepare or recover. No prior ground
is required. A normal 40-step window may only partly complete an instruction."""


def parse_action(message, allowed):
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("type") != "function":
        raise ValueError("Expected exactly one function call")
    function = calls[0]["function"]
    name = function["name"]
    if name not in allowed:
        raise ValueError("Unexpected tool")
    args = json.loads(function["arguments"])
    if not isinstance(args, dict):
        raise TypeError("Expected an argument object")
    # Qwen's XML tool parser may return nested JSON as a string. Decode once
    # for structured fields only, then rely on the native strict tool schema.
    for key in (
        "target",
        "dxyz",
        "xyz",
        "pixel_xy",
        "quaternion_xyzw",
        "rotation_vector_world",
    ):
        if isinstance(args.get(key), str):
            args[key] = json.loads(args[key])
    json.dumps(args, allow_nan=False)
    for key in ("steps", "max_steps"):
        if key in args and (type(args[key]) is not int or not 1 <= args[key] <= 400):
            raise ValueError("Invalid motion budget")
    return name, args


def run(tk, args):
    allowed = GEOMETRY if args.geometry_only else GEOMETRY | {"vla"}
    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.args_schema.model_json_schema(),
            },
        }
        for t in tk.list_tools()
        if t.name in allowed
    ]
    assert len(tools) == len(allowed)
    history = []
    opener = build_opener(ProxyHandler({}))
    start = time.monotonic()
    initial = tk._control_steps
    trace = args.output / "calls.jsonl"
    for turn in range(1, args.turns + 1):
        observation = tk.execute_tool("observe", {})
        state = observation.data["state"]
        context = {
            key: state[key]
            for key in ("task", "observation_id", "robot", "measurements")
        }
        context["history"] = history[-6:]
        context["remaining_steps"] = args.horizon - (tk._control_steps - initial)
        content = [{"type": "text", "text": json.dumps(context, allow_nan=False)}]
        for i, image in enumerate(observation.images):
            (args.output / f"{turn:02d}-{i}.png").write_bytes(image)
            url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
        payload = {
            "model": args.model,
            "messages": [
                {
                    "role": "system",
                    "content": RULES + ("" if args.geometry_only else VLA_RULES),
                },
                {"role": "user", "content": content},
            ],
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = Request(
            f"http://127.0.0.1:{args.qwen_port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=120) as resp:
            message = json.load(resp)["choices"][0]["message"]
        name, kw = parse_action(message, allowed)
        data = tk.execute_tool(name, kw).data
        result = data["result"]
        history.append({"tool": name, "args": kw, "result": result})
        record = {
            "turn": turn,
            **history[-1],
            "observation_id": state["observation_id"],
            "total_steps": tk._control_steps - initial,
            "elapsed": time.monotonic() - start,
            "stop_reason": data.get("stop_reason"),
            "terminal": data.get("_finish", False),
        }
        with trace.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            turn,
            name,
            kw,
            result["status"],
            record["total_steps"],
            record["stop_reason"],
            flush=True,
        )
        if record["terminal"]:
            break
    summary = {
        "mode": "json_tools",
        "task": state["task"],
        "suite": args.suite,
        "seed": args.seed,
        "task_id": args.task,
        "geometry_only": args.geometry_only,
        "turns": turn,
        "steps": tk._control_steps - initial,
        "elapsed": time.monotonic() - start,
        "stop_reason": data.get("stop_reason") or "turn_limit",
        "success": data.get("stop_reason") == "native_task_success"
        or (data.get("status") == "success" and tk.solved()),
    }
    print(summary)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env-port", required=True, type=int)
    p.add_argument("--pi-port", type=int)
    p.add_argument("--qwen-port", required=True, type=int)
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--turns", type=int, default=12)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not args.geometry_only and not args.pi_port:
        p.error("--pi-port is required with vla")
    if not 1 <= args.turns <= 100:
        p.error("--turns must be in [1, 100]")
    args.output.mkdir(parents=True, exist_ok=False)
    init_output_dir(args.output)
    env = LiberoEnvClient(
        HttpRpcClient(f"http://127.0.0.1:{args.env_port}"),
        expected_meta={
            "suite": args.suite,
            "task": args.task,
            "seed": args.seed,
            "max_episode_steps": args.horizon,
        },
        required_reset_protocol="xr3_v3_reset_seed_v1",
        reset_on_connect=False,
    )
    kwargs = {
        "runtime_kwargs": {"env": env},
        "dashboard_events": NullDashboardEventSink(),
        "state_output_dir": args.output / "state",
    }
    if args.geometry_only:
        tk = LentoLiberoToolkit(**kwargs)
    else:
        tk = LentoVlaToolkit(policy=OpenPiSession("127.0.0.1", args.pi_port), **kwargs)
    with closing(tk):
        run(tk, args)


if __name__ == "__main__":
    main()
