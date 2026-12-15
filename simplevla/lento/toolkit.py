"""The opt-in sixth primitive shares all robot state with upstream Lento."""

from __future__ import annotations

import time
from typing import Annotated

from pydantic import Field
from robots.libero.lento.surface import ExplanationText, LentoLiberoToolkit
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled

from .policy import execute_window


class LentoVlaToolkit(LentoLiberoToolkit):
    def __init__(self, *, policy, **kwargs):
        self.policy = policy
        super().__init__(**kwargs)
        self._action_model_available = True
        self.add_tool(self.vla)

    def close(self):
        try:
            super().close()
        finally:
            self.policy.close()

    def _snapshot_state(self):
        state = super()._snapshot_state()
        state["available_primitives"].append("vla")
        return state

    def execute_tool(self, name, input_dict):
        result = super().execute_tool(name, input_dict)
        if name == "vla" and result.data.get("error") == "bad arguments for vla":
            return self._argument_error_serialized(
                f"bad arguments for vla: {result.data['errors']}"
            )
        return result

    @tool(requires_action_model=True)
    def vla(
        self,
        instruction: Annotated[str, Field(min_length=1)],
        max_steps: Annotated[int, Field(gt=0, le=1000)] = 40,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Run frozen π0.5 from fresh images and proprioception. Inspect the new scene before choosing the next action. Completed describes execution, not task success.

        Args:
            instruction: Concrete natural-language manipulation instruction.
            max_steps: Maximum physical controls in this call. Replan every five steps.
            explanation: Optional brief action intent for the log.
        """
        del explanation
        if not instruction.strip():
            return self._argument_error_result("vla instruction must be nonempty")
        started = time.perf_counter()
        if early := self._check_already_terminal_before_motion(started):
            return early
        before = self._observations.get()
        stats = {
            "requested_steps": max_steps,
            "executed_steps": 0,
            "policy_calls": 0,
            "yield_reason": "execution_error",
        }
        result = {
            "native_tool": "vla",
            "native_arguments": {"instruction": instruction, "max_steps": max_steps},
            "execution": stats,
        }
        self._acts_since_observe = True
        cancelled = False
        try:
            execute_window(
                self._primitives,
                self.policy,
                instruction,
                stats,
                self.raise_if_cancelled,
                self._make_step_callback(),
            )
            result["status"] = "completed"
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - fail closed through Lento's terminal receipt
            result.update(
                status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=stats["executed_steps"] > 0,
                cancelled=cancelled,
            )
        return self._finalize_motion_response(
            action_name="vla",
            result=result,
            started=started,
            fallback_observation_id=before.observation_id,
        )
