"""Exercise the Lento/π0.5 boundary against a dedicated LIBERO simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
from robots.libero.env_client import LiberoEnvClient
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.rpc.http_rpc import HttpRpcClient

from .policy import OpenPiSession
from .toolkit import LentoVlaToolkit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--pi-port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--horizon", type=int, default=400)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = LiberoEnvClient(
        HttpRpcClient(args.env_url),
        expected_meta={
            "suite": args.suite,
            "task": args.task,
            "seed": args.seed,
            "max_episode_steps": args.horizon,
        },
        required_reset_protocol="xr3_v3_reset_seed_v1",
        reset_on_connect=False,
    )
    model = OpenPiSession("127.0.0.1", args.pi_port, timeout_s=120)
    tk = LentoVlaToolkit(
        policy=model,
        runtime_kwargs={"env": env},
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=args.output / "state",
    )
    task = env.get_task_language()
    results = []

    def call(name, **kw):
        before = tk._observations.get().observation_id
        start = tk._control_steps
        data = tk.execute_tool(name, kw).data
        if "result" not in data:
            raise RuntimeError(str(data)[:1000])
        result = data["result"]
        after = data["state"]["observation_id"]
        record = {
            "tool": name,
            "args": kw,
            "steps": tk._control_steps - start,
            "before": before,
            "after": after,
            "status": result["status"],
            "terminal": data.get("_finish", False),
            "stop_reason": data.get("stop_reason"),
            "execution": result.get("execution"),
        }
        results.append(record)
        print(json.dumps(record), flush=True)
        if result["status"] not in {"completed", "task_not_complete"}:
            raise RuntimeError(result.get("error", result))
        if record["steps"] and after == before:
            raise RuntimeError("Stale boundary observation")
        if name == "vla" and record["execution"]["executed_steps"] != record["steps"]:
            raise RuntimeError("Inconsistent physical step count")
        return record

    try:
        assert "vla" in tk._snapshot_state()["available_primitives"]
        early = call("finish", status="success", summary="Check native validation")
        assert early["status"] == "task_not_complete" and not early["terminal"]
        call("ground", pixel_xy=[256, 256], observation_id=early["after"])
        first = call("vla", instruction=task, max_steps=23)
        assert first["steps"] == 23 and first["execution"]["policy_calls"] == 5
        delta = call("move_delta", dxyz=[0, 0, 0.02], gripper="hold")
        assert delta["steps"] > 0 and delta["execution"]["gripper_preserved"]
        call("set_gripper", gripper=-1, steps=2)
        raw = env.raw_obs()
        target = np.asarray(raw["robot0_eef_pos"]) + [0.03, 0, 0]
        pose = call("move_pose", xyz=target.tolist(), gripper="hold")
        assert pose["steps"] > 0 and pose["execution"]["ok"]
        last = call("vla", instruction=task, max_steps=7)
        assert last["steps"] == 7 and last["execution"]["policy_calls"] == 2
        print("Boundary smoke passed")
    finally:
        tk.close()
        (args.output / "trace.json").write_text(
            json.dumps(
                {"env": env.server_meta, "task": task, "calls": results}, indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
