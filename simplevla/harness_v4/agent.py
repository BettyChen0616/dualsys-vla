# Portions derived from X-Harness harness/rescue.py and harness/runner.py.
# Copyright 2026 Google LLC. Licensed under the Apache License, Version 2.0.
"""Full-online loop: causal memory, bounded calls, four tools, ordinary final decision.

Derived from Rescue.take_over at the commit in __init__.py. H1 is the default
behavior profile; H4 goal/progress behavior remains selectable for comparisons.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import time
from x_harness.harness.rescue import Rescue, ONLINE_TRIGGER
from x_harness.core.errors import ProgramError, InfrastructureError
from simplevla.harness.runtime import BudgetExpired
from . import protocol
from .memory import Memory
from .feedback import receipt


class Agent(Rescue):
    def __init__(self, planner, runtime, args, emit, audit):
        super().__init__(getattr(planner, "client", planner), no_program=True,
                         instruction=runtime.task, max_turns=args.max_turns, episode_s=args.episode_seconds)
        # Keep the upstream full_online event format without running watchdog hooks.
        self.watching, self.wd = False, None
        self.planner, self.runtime, self.args = planner, runtime, args
        self.profile = getattr(args, "behavior_profile", "h1")
        self.external_limits = getattr(args, "external_limits", self.profile == "h4")
        self.emit, self.audit, self.memory = emit, audit, Memory(self.profile)
        self.tool_calls = dict.fromkeys(protocol.TOOLS, 0)
        self.tool_requests = dict.fromkeys(protocol.TOOLS, 0)
        self.tool_elapsed = dict.fromkeys(protocol.TOOLS, 0.0)
        self.protocol_errors = self.cache_hits = self.terminal_decisions = 0
        self.policy_calls = 0
        self.planner_elapsed = self.input_tokens = self.output_tokens = 0
        self.reason = "turn_limit"

    def cached_execute(self, decision, call_id, observation):
        if self.profile == "h1":
            return self.runtime.execute(decision)
        tool, arguments = decision["tool"], decision["arguments"]
        key = (observation["observation_id"], json.dumps(arguments, sort_keys=True))
        cache = self.memory.sam_cache if tool == "sam" else self.memory.rejected_cache if tool == "move_to" else {}
        if tool == "sam":
            self.memory.repeats = self.memory.repeats + 1 if key == self.memory.last_sam else 0
            self.memory.last_sam = key
        if key in cache:
            old, source = cache[key]
            outcome = deepcopy(old)
            outcome["cache"] = {"hit": True, "source_call_id": source,
                                "consecutive_repeats": self.memory.repeats if tool == "sam" else 0}
            self.cache_hits += tool == "sam"
            return outcome
        outcome = self.runtime.execute(decision)
        if tool == "sam" or (tool == "move_to" and outcome["status"] == "rejected"
                             and self.runtime.steps == observation["observation_id"]):
            cache[key] = (deepcopy(outcome), call_id)
        return outcome

    def run(self):
        r = self.runtime
        self.started = time.monotonic()
        r.deadline = self.started + self.args.episode_seconds
        self._rec("trigger", trigger=ONLINE_TRIGGER, outcome=f"{self.profile}: one planner action per turn")
        observation = r.observe()
        self.memory.observe(observation, r.frame_paths)
        failures = 0
        for turn in range(self.args.max_turns + int(self.external_limits)):
            at_step_limit, at_turn_limit = r.steps >= r.max_steps, turn >= self.args.max_turns
            terminal = at_step_limit or at_turn_limit
            terminal_reason = "step_limit" if at_step_limit else "turn_limit"
            if r.remaining() <= 0:
                self.reason = "time_limit"
                break
            if terminal:
                if not self.external_limits:
                    self.reason = terminal_reason
                    break
                self.terminal_decisions += 1
            self.see(observation, r.steps, r.max_steps)
            context, images = self.memory.context(r.task)
            call_id = f"turn-{turn:04d}"
            entry = {"turn": turn, "context": context,
                     "images": [{"label": label, "path": str(path.relative_to(self.args.out))}
                                for label, path in images]}
            start = time.monotonic()
            self.vlm_calls += 1
            self.turns += 1
            decision = None
            fatal = None
            try:
                reply = self.planner.generate(context, images, min(self.args.planner_timeout, r.remaining()))
                entry.update(raw_response=reply.text, decision=reply.text, planner=asdict(reply))
                self.input_tokens += reply.input_tokens
                self.output_tokens += reply.output_tokens
                decision = protocol.parse(reply.text, context.get("assess_previous_action", False), self.profile)
                self.memory.update_goals(decision, observation["observation_id"])
                if self.profile == "h1":
                    entry["decision"] = decision["decision"]
                    entry["raw_arguments"] = json.loads(reply.text)["arguments_json"]
                entry.update(parsed_decision=decision, tool=decision["tool"], arguments=decision["arguments"])
                self.tool_requests[decision["tool"]] += 1
                failures = 0
            except ProgramError as exc:
                self.protocol_errors += 1
                failures += 1
                self.memory.format_feedback = str(exc)
                outcome = {"status": "error", "code": "invalid_decision", "data": {"detail": str(exc)}}
                decision = None
            except InfrastructureError as exc:
                if r.remaining() <= 0:
                    self.reason = "time_limit"
                    outcome = {"status": "rejected", "code": "wall_time_limit", "truncated": True}
                else:
                    fatal = exc
                    outcome = {"status": "error", "code": "infrastructure_error", "data": {"error_type": type(exc).__name__}}
            self.planner_elapsed += time.monotonic()-start
            entry["planner_elapsed_s"] = round(time.monotonic()-start, 4)
            tool_start = time.monotonic()
            if decision is not None:
                if r.remaining() <= 0:
                    self.reason = "time_limit"
                    outcome = {"status": "rejected", "code": "wall_time_limit", "truncated": True}
                elif terminal and decision["tool"] != "stop":
                    outcome = {"status": "rejected", "code": "external_"+terminal_reason, "truncated": True}
                else:
                    self.tool_calls[decision["tool"]] += 1
                    try:
                        outcome = self.cached_execute(decision, call_id, observation)
                    except BudgetExpired:
                        outcome = {"status": "partial", "code": r.budget_code(), "truncated": True}
                    except InfrastructureError as exc:
                        if r.remaining() <= 0:
                            outcome = {"status": "partial", "code": "wall_time_limit", "truncated": True}
                        else:
                            fatal = exc
                            outcome = {"status": "error", "code": "infrastructure_error",
                                       "data": {"error_type": type(exc).__name__}}
                self.tool_elapsed[decision["tool"]] += time.monotonic()-tool_start
                self.policy_calls += outcome.get("data", {}).get("policy_calls", 0)
            after = r.observe()
            rec = receipt(call_id, decision["tool"] if decision else None,
                          decision["arguments"] if decision else {}, observation, after, outcome, r.hz,
                          time.monotonic()-tool_start)
            entry["receipt"] = rec
            self.emit(entry)
            self.audit({"kind": "turn", "turn": turn, "terminal_decision": terminal,
                        "terminal_reason": terminal_reason if terminal else None,
                        "env_success": r.success, "env_step": r.steps})
            self._rec("turn", trigger=ONLINE_TRIGGER, turn=self.turns, outcome=rec["code"])
            if fatal:
                raise fatal
            if decision is not None:
                self.memory.append(decision, rec)
            else:
                self.memory.append_error(rec)
            observation = after
            self.memory.observe(observation, r.frame_paths)
            if r.stopped:
                self.reason = "stop"
                break
            if r.remaining() <= 0:
                self.reason = "time_limit"
                break
            if not self.external_limits and r.steps >= r.max_steps:
                self.reason = "step_limit"
                break
            if terminal:
                self.reason = terminal_reason
                break
            if failures >= 3:
                self.reason = "protocol_error"
                break
        return self.result()

    def result(self):
        r = self.runtime
        solved = self.reason == "stop" and r.success
        ever = r.first_success_step is not None
        outcome = ("success" if solved else "lost_after_success" if ever and not r.success else
                   "premature_stop" if self.reason == "stop" else "solved_without_stop" if r.success else "never_achieved")
        return {"valid": True, "harness_version": 4, "behavior_profile": self.profile,
                "protocol_version": 1 if self.profile == "h1" else 4,
                "scoring": "success_at_stop", "reward": float(solved),
                "success": solved, "success_at_stop": solved, "ever_success": ever,
                "final_env_success": r.success, "first_success_step": r.first_success_step,
                "reason": self.reason, "outcome": outcome, "steps": r.steps, "turns": self.turns,
                "simulated_s": round(r.steps/r.hz, 3), "elapsed_s": round(time.monotonic()-self.started, 3),
                "planner_elapsed_s": round(self.planner_elapsed, 3), "vlm_calls": self.vlm_calls,
                "tool_calls": self.tool_calls, "tool_requests": self.tool_requests,
                "tool_elapsed_s": {k: round(v, 3) for k, v in self.tool_elapsed.items()},
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "vla_policy_calls": self.policy_calls,
                "protocol_errors": self.protocol_errors, "sam_cache_hits": self.cache_hits,
                "termination_mode": "ordinary_external_limits" if self.external_limits else "hard_limits",
                "terminal_decision_turns": self.terminal_decisions,
                "max_control_steps": r.max_steps, "max_turns": self.args.max_turns}
