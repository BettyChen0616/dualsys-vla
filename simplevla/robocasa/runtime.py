"""H1's four tools over the pinned Harness-VLA RoboCasa environment and RLDX."""
import base64
import hashlib
import io
import math
import time

import numpy as np
from PIL import Image

from simplevla.harness.runtime import BudgetExpired
from x_harness.core.errors import InfrastructureError


CAMERAS = {"front": "robot0_agentview_left", "wrist": "robot0_eye_in_hand"}


class LocalEnvironmentRPC:
    """Run the unmodified upstream facade on this episode's EGL-owning thread."""
    def __init__(self, facade):
        self.facade = facade
        self.before_step = self.after_step = None

    def call(self, method, args=(), kwargs=None, timeout_s=None):
        if method == "env.step" and self.before_step:
            self.before_step()
        result = self.facade._rpc[method](*args, **(kwargs or {}))
        if method == "env.step" and self.after_step:
            self.after_step(args[0], result[0])
        return result


class Runtime:
    def __init__(self, args, resources, frame_dir, emit_state, emit_audit):
        from robots.robocasa.env_server import RoboCasaEnvFacade
        from robots.robocasa.env_client import RoboCasaEnvClient
        from robots.robocasa.vla_client import RoboCasaVLAClient
        from robots.robocasa.primitives import RoboCasaPrimitives
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        from rpent.utils.rpc.client_utils import wait_for_ready

        self.args, self.frame_dir = args, frame_dir
        self.steps, self.stopped, self.frame_paths = 0, False, {}
        self.max_steps, self.deadline = args.max_steps, time.monotonic() + args.episode_seconds
        self.record_state, self.record_audit, self.record_frame = emit_state, emit_audit, None
        self.facade = RoboCasaEnvFacade(args.task_name, split="target", seed=args.seed)
        resources.callback(self.facade.close)
        self.rpc = LocalEnvironmentRPC(self.facade)
        self.env = RoboCasaEnvClient(self.rpc, expected_meta=self.facade.get_env_meta())
        self.vla_rpc = HttpRpcClient(args.vla_url, enable_sessions=True)
        resources.callback(self.vla_rpc.close)
        wait_for_ready(self.vla_rpc, timeout_s=30)
        self.policy = RoboCasaVLAClient(self.vla_rpc)
        self.sam_client = HttpRpcClient(args.sam_url)
        self.primitives = RoboCasaPrimitives(self.env, str(args.out / "primitives"), 256,
                                            self.policy, check_cancelled=self.check_budget, allow_reset=False)
        resources.callback(self.primitives._rldx.reset_session)
        self.task = self.env.current_raw_obs.get("language") or self.env.get_task_language()
        if not self.task:
            raise InfrastructureError("RoboCasa returned no live task language")
        self.hz = float(self.facade.env.control_freq)
        self.raw = self.env.current_raw_obs
        self.success = self.env.check_success()
        self.first_success_step = 0 if self.success else None
        self.last_success_step = self.first_success_step
        self.init_sha256 = hashlib.sha256(np.asarray(self.facade.env.sim.get_state().flatten()).tobytes()).hexdigest()
        expected = getattr(args, "expected_initial_state_sha256", None)
        if expected and self.init_sha256 != expected:
            raise InfrastructureError(f"Initial state mismatch before policy: expected {expected}, got {self.init_sha256}")
        self.rpc.before_step, self.rpc.after_step = self.check_budget, self.after_step
        self.instruction, self.budget, self.split = self.task, self.max_steps, "target"

    @property
    def over(self):
        return self.stopped

    def remaining(self):
        return self.deadline - time.monotonic()

    def check_budget(self):
        if self.steps >= self.max_steps or self.remaining() <= 0:
            raise BudgetExpired()

    def budget_code(self):
        return "episode_step_limit" if self.steps >= self.max_steps else "wall_time_limit"

    def after_step(self, action, raw):
        self.steps += 1
        self.raw = raw
        self.success = self.facade.check_success()
        if self.success:
            self.first_success_step = self.steps if self.first_success_step is None else self.first_success_step
            self.last_success_step = self.steps
        self.record_state({"observation_id": self.steps, "frame": "world",
                           "eef_xyz_m": np.asarray(raw["robot0_eef_pos"]).round(5).tolist(),
                           "gripper_qpos": np.asarray(raw["robot0_gripper_qpos"]).round(5).tolist(),
                           "action": np.asarray(action).round(6).tolist()})
        self.record_audit({"kind": "control_step", "env_step": self.steps, "env_success": self.success})
        if self.record_frame:
            self.record_frame(self.env.render_camera("agentview", height=256, width=256))

    def observe(self):
        for label, camera in CAMERAS.items():
            path = self.frame_dir / f"{self.steps:05d}_{label}.jpg"
            if not path.exists():
                Image.fromarray(self.env.render_camera(camera, height=256, width=256)).save(path, quality=90)
            self.frame_paths[label] = path
        q = self.env.gripper_qpos
        return {"observation_id": self.steps, "frame": "world",
                "base_xyz_m": np.asarray(self.env.current_raw_obs["robot0_base_pos"]).round(4).tolist(),
                "base_quat_xyzw": np.asarray(self.env.current_raw_obs["robot0_base_quat"]).round(4).tolist(),
                "vla_history_reseed_required": bool(self.primitives._vla_desync),
                "eef_xyz_m": self.env.eef_pos.round(4).tolist(),
                "eef_quat_xyzw": self.env.eef_quat.round(4).tolist(),
                "gripper_qpos": q.round(4).tolist(),
                "gripper_opening_m": round(float(abs(q[0] - q[1])), 5) if len(q) >= 2 else None}

    def execute(self, decision):
        tool, arguments = decision["tool"], decision["arguments"]
        if tool == "stop":
            self.stopped = True
            return {"status": "completed", "code": "stopped", "data": {"status": "stopped"}}
        try:
            self.check_budget()
            return {"sam": self.sam, "move_to": self.move_to, "vla": self.vla}[tool](**arguments)
        except (BudgetExpired, InfrastructureError):
            raise
        except Exception as exc:
            raise InfrastructureError(f"{tool} failed: {type(exc).__name__}: {exc}") from exc

    def sam(self, targets, camera):
        name = CAMERAS[camera]
        rgb = self.env.render_camera(name, height=256, width=256)
        world = self.env.world_map(name, height=256, width=256)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        groups = self.sam_client.call("sam3.segment_all", kwargs={
            "image_base64": base64.b64encode(buffer.getvalue()).decode(), "targets": targets},
            timeout_s=max(.01, min(45., self.remaining())))
        matches, masks = [], []
        for rank in range(max(map(len, groups), default=0)):
            for target, group in zip(targets, groups, strict=True):
                if rank >= len(group):
                    continue
                item = group[rank]
                with Image.open(io.BytesIO(base64.b64decode(item["mask"]))) as mask_image:
                    mask = np.asarray(mask_image) > 0
                if mask.shape != world.shape[:2]:
                    raise InfrastructureError("SAM mask is not aligned with RoboCasa world map")
                duplicate = next((i for i, old in enumerate(masks)
                                  if (old & mask).sum() > .6 * (old | mask).sum()), None)
                if duplicate is not None:
                    matches[duplicate]["scores_by_target"][target] = float(item["score"])
                    continue
                if len(matches) >= 3:
                    continue
                points = world[mask]
                points = points[np.isfinite(points).all(axis=1)]
                if not len(points):
                    continue
                xyz = np.median(points, axis=0)
                yy, xx = mask.nonzero()
                masks.append(mask)
                matches.append({"scores_by_target": {target: round(float(item["score"]), 4)},
                                "xyz_m": xyz.round(4).tolist(), "box_xyxy":
                                [float(xx.min()/256), float(yy.min()/256), float((xx.max()+1)/256), float((yy.max()+1)/256)]})
        for item in matches:
            item["low_confidence_targets"] = [t for t, s in item["scores_by_target"].items() if s < .3]
        data = {"observation_id": self.steps, "camera": camera, "frame": "world", "candidates": matches,
                "unmatched": [t for t in targets if not any(t in x["scores_by_target"] for x in matches)]}
        return {"status": "completed", "code": "candidates_found" if matches else "no_match", "data": data}

    def move_to(self, x, y, z, gripper):
        target = np.asarray([x, y, z], dtype=float)
        before = self.steps
        distance = float(np.linalg.norm((target - self.env.eef_pos)[:2]))
        if not np.isfinite(target).all() or distance > .30 or not 0 <= z <= 2.5:
            return {"status": "rejected", "code": "waypoint_required" if distance > .30 else "out_of_workspace",
                    "data": {"status": "rejected", "horizontal_limit_m": .30, "frame": "world"}}
        # Keep the original carry-safe servo. Opening is a separate post-arrival phase.
        result = self.primitives.move_to(target.tolist(), gripper="hold", max_steps=80, tol=.012).data
        reached = bool(result["ok"])
        grip_steps = 0
        if reached and gripper != "keep":
            start = self.steps
            self.primitives.set_gripper(-1.0 if gripper == "open" else 1.0, steps=8)
            grip_steps = self.steps - start
        complete = reached and (gripper == "keep" or grip_steps == 8)
        data = {"status": "reached" if complete else "step_limit", "target_xyz_m": target.tolist(),
                "eef_xyz_m": self.env.eef_pos.round(4).tolist(), "steps": self.steps-before,
                "remaining_m": round(float(np.linalg.norm(target-self.env.eef_pos)), 5),
                "gripper_requested": gripper, "gripper_complete": complete, "gripper_phase_steps": grip_steps,
                "frame": "world"}
        return {"status": "completed" if complete else "partial", "code": "target_reached" if complete else "tool_step_limit", "data": data}

    def vla(self, instruction, duration_s):
        chunks = min(40, math.ceil(duration_s * self.hz / 8))
        before = self.steps
        manual = self.primitives._vla_desync
        self.primitives._vla_desync = False
        try:
            result = self.primitives._rldx.run(self.task, max_chunks=chunks, n_action_steps=8,
                                              base_clip=None, settle_patience=999, force_reset=manual)
        finally:
            # Whole-body VLA can rotate the base/controller frame. Recalibrate the
            # next analytic arm move without interrupting consecutive VLA history.
            self.primitives._pos_jac = None
            self.primitives._fwd_offset = None
        # Keep native success in audit, not as an oracle in the planner's receipt.
        data = {"status": "executed", "instruction": instruction, "effective_instruction": self.task,
                "instruction_policy": "harness_vla_full_live_task", "duration_s": duration_s,
                "requested_steps": chunks*8, "steps": self.steps-before, "policy_calls": result["chunks"],
                "gripper_qpos": self.env.gripper_qpos.round(4).tolist(), "frame": "world"}
        return {"status": "completed", "code": "requested_steps_executed" if self.steps-before == chunks*8 else "policy_returned",
                "data": data}
