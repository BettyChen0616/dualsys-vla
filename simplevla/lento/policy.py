"""Bounded execution of the official OpenPI LIBERO policy inside a Lento tool."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from simplevla.harness.runtime import CHUNK, policy_inputs


def policy_request(raw: dict, instruction: str) -> dict:
    """Use the H1 codec on native RGB, never on Lento's display frames."""
    from openpi_client import image_tools

    front, wrist, state = policy_inputs(raw)

    def resize(image):
        return image_tools.convert_to_uint8(
            image_tools.resize_with_pad(image, 224, 224)
        )

    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite LIBERO state [8]")
    return {
        "prompt": instruction,
        "observation/state": state,
        "observation/image": resize(front),
        "observation/wrist_image": resize(wrist),
    }


class OpenPiSession:
    """One outstanding request per environment, with cancellation-aware receives."""

    def __init__(self, host: str, port: int, timeout_s: float = 60.0):
        if not 0 < port < 65536 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Invalid OpenPI port or timeout")
        self.uri = f"ws://{host}:{port}"
        self.timeout_s = timeout_s
        self._ws = None

    def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()

    def predict(self, raw: dict, instruction: str, check: Callable[[], None]):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        deadline = time.monotonic() + self.timeout_s

        def receive() -> dict:
            while True:
                check()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("OpenPI response timed out")
                try:
                    frame = self._ws.recv(timeout=min(left, 0.1))
                except TimeoutError:
                    continue
                check()
                if not isinstance(frame, bytes):
                    raise TypeError("OpenPI returned a non-binary response")
                value = msgpack_numpy.unpackb(frame)
                if not isinstance(value, dict):
                    raise TypeError("Invalid OpenPI response")
                return value

        try:
            check()
            if self._ws is None:
                self._ws = connect(
                    self.uri,
                    compression=None,
                    max_size=None,
                    proxy=None,
                    open_timeout=min(self.timeout_s, 5.0),
                    close_timeout=0.5,
                )
                receive()  # Official server metadata arrives before the first request.
            payload = msgpack_numpy.packb(policy_request(raw, instruction))
            check()
            self._ws.send(payload)
            return receive()["actions"]
        except BaseException:
            # An old response must never be consumed by the next tool invocation.
            self.close()
            raise


def execute_window(
    primitives,
    policy,
    instruction: str,
    stats: dict[str, Any],
    check: Callable[[], None],
    on_step: Callable[[], None],
) -> None:
    """The native env owns the episode horizon, including geometric actions."""
    env = primitives.env
    while stats["executed_steps"] < stats["requested_steps"]:
        check()
        if env.terminated or env.truncated:
            break
        raw = env.raw_obs()
        check()
        stats["policy_calls"] += 1
        actions = np.asarray(policy.predict(raw, instruction, check))
        check()
        if (
            actions.ndim != 2
            or actions.shape[1] != 7
            or not len(actions)
            or actions.dtype.kind not in "fiu"
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Expected finite LIBERO actions [N, 7], N > 0")
        count = min(CHUNK, stats["requested_steps"] - stats["executed_steps"])
        for action in actions[:count]:
            check()
            if env.terminated or env.truncated:
                break
            primitives._step_env(action)
            stats["executed_steps"] += 1
            on_step()
    stats["yield_reason"] = (
        "terminated"
        if env.terminated
        else "truncated"
        if env.truncated
        else "requested_steps_executed"
    )
