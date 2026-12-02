"""Observable endpoint evidence shared by live execution and offline backfill."""

from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_METHOD = "saved_jpeg_rgb64_bilinear_mae_0_1"


def action_feedback(before, after, before_images, after_images, receipt, arguments, hz):
    feedback = {
        "before_observation_id": before.get("observation_id"),
        "after_observation_id": after.get("observation_id"),
        "image_change_method": IMAGE_METHOD,
        "image_change_mae": {}, "missing_fields": [],
    }
    for field, name in (("eef_xyz_m", "eef_delta_m"), ("gripper_qpos", "gripper_delta")):
        if field not in before or field not in after:
            feedback["missing_fields"].append(field)
            continue
        left, right = np.asarray(before[field]), np.asarray(after[field])
        if left.shape != right.shape or not np.isfinite([left, right]).all():
            raise ValueError(f"invalid endpoint field: {field}")
        delta = right - left
        feedback[name] = delta.round(5).tolist()
        if field == "eef_xyz_m":
            feedback["eef_displacement_m"] = round(float(np.linalg.norm(delta)), 5)
        else:
            feedback["gripper_before"] = left.tolist()
            feedback["gripper_after"] = right.tolist()
    for camera in ("front", "wrist"):
        left, right = before_images.get(camera), after_images.get(camera)
        if not left or not right or not Path(left).is_file() or not Path(right).is_file():
            feedback["image_change_mae"][camera] = None
            feedback["missing_fields"].append(f"{camera}_images")
            continue
        arrays = []
        for path in (left, right):
            with Image.open(path) as image:
                arrays.append(np.asarray(image.convert("RGB").resize(
                    (64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255)
        feedback["image_change_mae"][camera] = round(float(np.abs(arrays[1] - arrays[0]).mean()), 5)
    steps = after.get("observation_id", 0) - before.get("observation_id", 0)
    if steps < 0:
        raise ValueError("action feedback goes backwards in time")
    feedback["execution"] = {
        "steps": steps, "executed_s": round(steps / hz, 4),
        "truncated": receipt.get("status") in {"budget", "step_limit"},
    }
    if "duration_s" in arguments:
        feedback["execution"]["requested_s"] = arguments["duration_s"]
        for key in ("requested_chunks", "executed_chunks"):
            feedback["execution"][key] = receipt.get(key)
    return feedback


def frame_paths(folder, observation_id):
    return {camera: Path(folder) / "frames" / f"{observation_id:05d}_{camera}.jpg"
            for camera in ("front", "wrist")}
