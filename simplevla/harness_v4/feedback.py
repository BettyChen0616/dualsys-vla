"""Unified physical receipts; no task predicates or image-difference heuristics."""
import math
import numpy as np


def receipt(call_id, tool, arguments, before, after, outcome, hz, wall_s=0.0):
    step0, step1 = before["observation_id"], after["observation_id"]
    if step1 < step0:
        raise ValueError("observation time moved backwards")
    left, right = np.asarray(before["eef_xyz_m"]), np.asarray(after["eef_xyz_m"])
    delta = right - left
    grip0, grip1 = before.get("gripper_opening_m"), after.get("gripper_opening_m")
    state = {"frame": after.get("frame", "table"), "eef_xyz_m": after["eef_xyz_m"],
             "eef_quat_xyzw": after.get("eef_quat_xyzw"),
             "gripper_opening_m": grip1, "gripper_qpos": after.get("gripper_qpos"),
             "gripper_measurement": "finger_joint_separation" if grip1 is not None else None}
    missing = ["gripper_opening_m"] if grip0 is None or grip1 is None else []
    requested = arguments.get("step") if tool == "vla" else (None if tool == "move_to" else 0)
    if tool == "vla" and "duration_s" in arguments:
        requested = math.ceil(arguments["duration_s"] * hz / 5) * 5
        requested = outcome.get("data", {}).get("requested_steps", requested)
    return {
        "schema_version": "receipt.v1", "call_id": call_id, "tool": tool,
        "status": outcome["status"], "code": outcome["code"],
        "observation_before": step0, "observation_after": step1,
        "execution": {"requested_steps": requested, "executed_steps": step1-step0,
                      **({"requested_duration_s": arguments["duration_s"]} if "duration_s" in arguments else {}),
                      "env_step_before": step0, "env_step_after": step1,
                      "advances_sim": step1 > step0, "truncated": outcome.get("truncated", False),
                      "control_hz": hz, "wall_time_s": round(wall_s, 4)},
        "robot_state": state,
        "motion": {"eef_delta_m": delta.round(5).tolist(),
                   "eef_displacement_m": round(float(np.linalg.norm(delta)), 5),
                   "gripper_opening_delta_m": round(grip1-grip0, 5) if not missing else None,
                   "target_error_m": outcome.get("data", {}).get("remaining_m")},
        "data": outcome.get("data", {}),
        "cache": outcome.get("cache", {"hit": False, "source_call_id": None, "consecutive_repeats": 0}),
        "missing_fields": missing,
    }
