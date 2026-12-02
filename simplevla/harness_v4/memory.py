"""Bounded observations with H1 plan memory or the earlier H4 goal memory."""
from copy import deepcopy
from x_harness.core.errors import ProgramError


class Memory:
    def __init__(self, profile="h1"):
        self.profile, self.plan = profile, ""
        self.goals, self.history, self.observations = {}, [], []
        self.sam_cache, self.rejected_cache = {}, {}
        self.last_sam, self.repeats = None, 0
        self.format_feedback = None

    def observe(self, observation, paths):
        if not self.observations or self.observations[-1][0]["observation_id"] != observation["observation_id"]:
            self.observations.append((deepcopy(observation), dict(paths)))
            self.observations = self.observations[-3:]
            self.sam_cache.clear()
            self.rejected_cache.clear()
            self.last_sam, self.repeats = None, 0

    def context(self, task):
        previous = self.history[-1] if self.history else None
        assess = bool(self.profile == "h4" and previous and previous["tool"] in {"move_to", "vla"}
                      and previous["receipt"]["execution"]["executed_steps"] > 0)
        ctx = {"harness_version": 4, "task": task,
               "current_observation": deepcopy(self.observations[-1][0]),
               "observation_history": [deepcopy(o) for o, _ in self.observations],
               "recent_turns": deepcopy(self.history[-3:]), "goal_state": deepcopy(self.goals),
               "assess_previous_action": assess}
        if self.profile == "h1":
            keys = ("observation_id", "eef_xyz_m", "eef_quat_xyzw", "gripper_qpos")
            observed = [{k: deepcopy(o[k]) for k in keys if k in o} for o, _ in self.observations]
            ctx = {"task": task, "previous_plan": self.plan,
                   "current_observation": observed[-1], "observation_history": observed,
                   "recent_turns": deepcopy(self.history[-3:])}
        elif self.format_feedback:
            ctx["decision_feedback"] = self.format_feedback
        images = [(f"observation {o['observation_id']} {cam}", path)
                  for o, paths in self.observations for cam, path in paths.items()]
        return ctx, images

    def update_goals(self, decision, observation_id):
        if self.profile == "h1":
            return
        updates, changes = decision["goal_updates"], {}
        if not self.goals and not updates:
            raise ProgramError("Initialize final task conditions in goal_updates on the first valid turn")
        for item in updates:
            name = item["goal"].strip()
            if not name or name in changes or (self.goals and name not in self.goals):
                raise ProgramError("Use unique, exact existing final goal names")
            if item["status"] != "pending" and not item["evidence"].strip():
                raise ProgramError("Non-pending goal updates require visible evidence")
            changes[name] = {k: item[k] for k in ("status", "evidence")}
            changes[name]["observation_id"] = observation_id
        self.goals.update(changes)

    def append(self, decision, receipt):
        if self.profile == "h1":
            for line in decision["decision"].splitlines():
                if line.lower().lstrip().startswith("plan:"):
                    self.plan = line.strip()[:1000]
                    break
            self.history.append({"observation_id": receipt["observation_before"],
                                 "decision": decision["decision"][:2000], "tool": decision["tool"],
                                 "arguments": deepcopy(decision["arguments"]),
                                 "receipt": self.h1_receipt(receipt)})
            self.history = self.history[-3:]
            return
        self.history.append({"tool": decision["tool"], "arguments": deepcopy(decision["arguments"]),
                             "decision": deepcopy(decision), "receipt": deepcopy(receipt)})
        self.history = self.history[-3:]
        self.format_feedback = None

    @staticmethod
    def h1_receipt(receipt):
        """Project the unified log to the exact compact receipt visible in H1."""
        data = deepcopy(receipt["data"])
        data.pop("policy_calls", None)
        if data and receipt["status"] != "error":
            return data
        if receipt["code"] == "invalid_decision":
            return {"status": "protocol_error", "detail": data.get("detail", "Invalid tool call")}
        return {"status": "budget"}

    def append_error(self, receipt):
        if self.profile == "h1":
            self.history.append({"observation_id": receipt["observation_before"], "decision": "",
                                 "tool": None, "arguments": None, "receipt": self.h1_receipt(receipt)})
            self.history = self.history[-3:]
