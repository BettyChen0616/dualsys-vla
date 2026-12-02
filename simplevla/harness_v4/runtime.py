"""H1 native controllers or H4 primitives over shared LIBERO/PRO initialization.

The primitive kernel's Episode pose interface is expressed directly in the table
frame (world axes, translated origin). Native VLA inputs remain in world coordinates.
"""
import math
import time
import numpy as np
from x_harness.benchmarks.base import Episode
from x_harness.benchmarks.libero import primitives as P
from x_harness.core.errors import InfrastructureError
from simplevla.harness.runtime import Runtime as NativeRuntime, BudgetExpired


class PolicyBridge:
    def __init__(self, runtime):
        self.runtime = runtime

    def act(self, images, state, instruction):
        # Preserve official OpenPI image/state preprocessing and bounded transport.
        return self.runtime.policy_actions(instruction)


class PrimitiveEpisode:
    def __init__(self, runtime):
        self.runtime = runtime
        self.vla = PolicyBridge(runtime)

    def tcp_pose(self):
        robot = self.runtime.env.env.robots[0]
        site_id = robot.eef_site_id
        # robosuite 1.5 names arm sites; the upstream 1.4 adapter uses an integer.
        if isinstance(site_id, dict):
            if len(site_id) != 1:
                raise InfrastructureError("H4 requires one arm's TCP site")
            site_id = next(iter(site_id.values()))
        R = self.runtime.env.sim.data.site_xmat[site_id].reshape(3, 3) @ P.SITE_TO_TCP
        return self.runtime._position(), R.copy()

    def origin_rot(self):
        return np.eye(3)  # table and world axes agree, only origins differ

    def finger_values(self):
        return self.runtime.raw["robot0_gripper_qpos"]

    def vla_observation(self):
        # PolicyBridge uses the native runtime's exact OpenPI preprocessing.
        return None, None


class BoundedMove(P.PrimitiveRun):
    def _start(self, seg):
        super()._start(seg)
        if seg[0] == "osc":
            self.current[1]["cap"] = 80
            self.current[2]["cap"] = 80


class Runtime(NativeRuntime, Episode):
    def __init__(self, args, resources, frame_dir):
        super().__init__(args, resources)
        self.profile = getattr(args, "behavior_profile", "h1")
        self.harness_version = 1 if self.profile == "h1" else 4
        self.policy_call_count = 0
        self.instruction, self.budget = self.task, self.max_steps
        self.split = getattr(args, "split", "test")
        self.frame_dir, self.frame_paths = frame_dir, {}
        self.stopped, self.record_audit = False, None
        self.primitive_episode = PrimitiveEpisode(self)

    @property
    def over(self):
        # Budget/terminal read-only decision are owned by Agent, not native success.
        return self.stopped

    def observe(self):
        observation, self.frame_paths = self.observation(self.frame_dir)
        q = observation.get("gripper_qpos")
        observation["gripper_opening_m"] = round(P.gripper_opening(q), 5) if q is not None and len(q) >= 2 else None
        observation["frame"] = "table"
        return observation

    def _step(self, action):
        super()._step(action)
        if self.record_audit:
            self.record_audit({"kind": "control_step", "env_step": self.steps,
                               "env_success": self.success})

    def execute(self, decision):
        tool, args = decision["tool"], decision["arguments"]
        if tool == "stop":
            self.stopped = True
            return {"status": "completed", "code": "stopped", "data":
                    {"status": "stopped"} if self.profile == "h1" else {"stop_accepted": True}}
        try:
            if self.profile == "h1":
                return self.execute_h1(tool, args)
            if tool == "sam":
                data = self.sam(**args)
                if data.get("status") == "depth_unavailable":
                    raise InfrastructureError("SAM requires camera depth")
                for item in data.get("candidates", []):
                    x0, y0, x1, y1 = item.pop("box_xyxy")
                    item["box_rc_normalized"] = [y0, x0, y1, x1]
                data["targets"] = args["targets"]
                return {"status": "completed", "code": "candidates_found" if data.get("candidates") else "no_match",
                        "data": data}
            if tool == "vla":
                return self.execute_vla(**args)
            if tool == "move_to":
                return self.execute_move(**args)
            raise ValueError(f"unknown tool {tool}")
        except (BudgetExpired, InfrastructureError):
            raise
        except Exception as exc:
            raise InfrastructureError(f"{tool} backend failed: {type(exc).__name__}: {exc}") from exc

    def policy_actions(self, instruction):
        actions = super().policy_actions(instruction)
        self.policy_call_count += 1
        return actions

    def execute_h1(self, tool, arguments):
        """Use H1 controllers, wrapping their unchanged planner feedback for logging."""
        before_calls = self.policy_call_count
        data = {"sam": self.sam, "move_to": self.move_to, "vla": self.vla}[tool](**arguments)
        if tool == "sam":
            if data.get("status") == "depth_unavailable":
                raise InfrastructureError("SAM requires camera depth")
            return {"status": "completed", "code": "candidates_found" if data.get("candidates") else "no_match",
                    "data": data}
        if tool == "vla":
            data["policy_calls"] = self.policy_call_count - before_calls
            complete = data["status"] == "executed"
            return {"status": "completed" if complete else "partial",
                    "code": "requested_steps_executed" if complete else self.budget_code(),
                    "truncated": not complete, "data": data}
        code = {"reached": "target_reached", "stalled": "motion_stalled",
                "step_limit": "tool_step_limit", "budget": self.budget_code()}.get(data["status"], data["status"])
        complete = data["status"] == "reached" and data["gripper_complete"]
        if data["status"] == "reached" and not complete:
            code = self.budget_code()
        return {"status": "completed" if complete else "partial" if data["steps"] else "rejected",
                "code": code, "truncated": code in {"episode_step_limit", "wall_time_limit", "tool_step_limit"},
                "data": data}

    def budget_code(self):
        return "episode_step_limit" if self.steps >= self.max_steps else "wall_time_limit"

    def can_step(self):
        return self.steps < self.max_steps and self.remaining() > 0

    def execute_vla(self, instruction, step):
        run = P.PrimitiveRun(self.primitive_episode,
                             {"control": "policy", "instruction": instruction, "steps": step},
                             -self.last_gripper)
        start = self.steps
        while self.steps - start < step and self.can_step():
            row = run.next_row()
            if row is None:
                break
            try:
                self._step(row)
            except BudgetExpired:
                break
        complete = self.steps-start == step
        return {"status": "completed" if complete else "partial",
                "code": "requested_steps_executed" if complete else self.budget_code(),
                "truncated": not complete,
                "data": {"policy_calls": run.vla_calls, "replan_steps": P.VLA_EXEC_STEPS}}

    def execute_move(self, x, y, z, gripper):
        target, start = np.asarray([x, y, z]), self.steps
        dist = lambda: float(np.linalg.norm(target - self._position()))
        horizontal = float(np.linalg.norm((target - self._position())[:2]))
        data = {"target_xyz_m": target.tolist(), "horizontal_limit_m": 0.30,
                "requested_horizontal_m": horizontal, "gripper_requested": gripper,
                "gripper_phase_complete": gripper == "keep", "segments": []}
        rejection = "out_of_workspace" if np.any(np.abs(target[:2]) > .8) or not 0 <= z <= .65 else (
            "waypoint_required" if horizontal > .30 else None)
        if rejection:
            data.update(target_reached=False, remaining_m=round(dist(), 5))
            return {"status": "rejected", "code": rejection, "data": data}
        run = BoundedMove(self.primitive_episode, {"control": "move", "xyz": target.tolist()}, -self.last_gripper)
        while dist() > .012 and self.steps-start < 80 and self.can_step():
            row = run.next_row()
            if row is None:
                break
            try:
                self._step(row)
            except BudgetExpired:
                break
        reached = dist() <= .012
        code = "target_reached" if reached else (self.budget_code() if not self.can_step() else
                                                  "motion_stalled" if run.status == "unreachable" else "tool_step_limit")
        data["segments"].append({"kind": "move", "steps": self.steps-start, "code": code,
                                 "remaining_m": round(dist(), 5)})
        grip_steps = 0
        if reached and gripper != "keep":
            command = 1.0 if gripper == "open" else -1.0
            grip_run = P.PrimitiveRun(self.primitive_episode, {"control": "gripper", "value": command},
                                     -self.last_gripper)
            while grip_steps < 8 and self.can_step():
                try:
                    self._step(grip_run.next_row())
                except BudgetExpired:
                    break
                grip_steps += 1
            data["gripper_phase_complete"] = grip_steps == 8
            data["segments"].append({"kind": "gripper_after_reach", "steps": grip_steps,
                                     "command": gripper})
            if grip_steps < 8:
                code = self.budget_code()
        data.update(target_reached=reached, remaining_m=round(dist(), 5))
        complete = reached and data["gripper_phase_complete"]
        return {"status": "completed" if complete else "partial" if self.steps > start else "rejected",
                "code": code, "truncated": code in {"episode_step_limit", "wall_time_limit", "tool_step_limit"},
                "data": data}
