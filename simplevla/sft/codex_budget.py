"""Subscription budget policy, including explicitly authorized unlimited collection."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import time
from zoneinfo import ZoneInfo

from simplevla.eval.contract import write_json


class BudgetStop(RuntimeError):
    pass


class QuotaUnavailable(BudgetStop):
    """Temporary transport failure: do not authorize a model call."""


def read_limits(timeout=20):
    process = subprocess.Popen(["codex", "app-server", "--listen", "stdio://"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    buffer = b""
    deadline = time.monotonic() + timeout

    def send(message):
        process.stdin.write(json.dumps(message).encode() + b"\n")
        process.stdin.flush()

    def receive(identity):
        nonlocal buffer
        while time.monotonic() < deadline:
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                value = json.loads(line)
                if value.get("id") == identity:
                    if "error" in value:
                        raise QuotaUnavailable("quota RPC returned an error")
                    return value["result"]
            if not selector.select(max(0, deadline-time.monotonic())):
                break
            data = os.read(process.stdout.fileno(), 65536)
            if not data:
                raise QuotaUnavailable("quota RPC exited")
            buffer += data
        raise QuotaUnavailable("quota RPC timed out")

    try:
        send(dict(id=1, method="initialize", params=dict(
            clientInfo=dict(name="simplevla_quota_guard", version="1.0"),
            capabilities=dict(experimentalApi=True))))
        receive(1)
        send(dict(method="initialized"))
        send(dict(id=2, method="account/rateLimits/read", params={}))
        return receive(2)
    finally:
        selector.close()
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def read_limits_retry():
    """Retry reads only. No paid inference or cached-quota authorization occurs here."""
    for attempt in range(3):
        try:
            return read_limits()
        except (QuotaUnavailable, OSError, TimeoutError) as exc:
            if attempt == 2:
                raise QuotaUnavailable(str(exc)) from exc
            time.sleep(attempt + 1)


def weekly_snapshot(payload):
    meters = payload.get("rateLimitsByLimitId") or {}
    meter = meters.get("codex") or payload.get("rateLimits") or {}
    windows = [meter.get(k) for k in ("primary", "secondary")]
    weekly = [w for w in windows if isinstance(w, dict) and w.get("windowDurationMins") == 10080]
    if len(weekly) != 1 or not payload.get("accountId"):
        raise BudgetStop("weekly window or account identity unavailable")
    used, reset = weekly[0].get("usedPercent"), weekly[0].get("resetsAt")
    if type(used) not in (float, int) or not 0 <= used <= 100 or type(reset) is not int:
        raise BudgetStop("invalid weekly quota fields")
    if payload.get("ordinaryUsageAllowed") is False or meter.get("spendControlReached"):
        raise BudgetStop("ordinary subscription usage unavailable")
    if any(w.get("usedPercent", 0) >= 100 for w in windows if isinstance(w, dict)):
        raise BudgetStop("subscription rate limit reached")
    return dict(used_percent=used, resets_at=reset,
                account_fingerprint=hashlib.sha256(payload["accountId"].encode()).hexdigest(),
                plan_type=meter.get("planType"))


def check_snapshot(state, current, now=None):
    if state.get("stopped"):
        raise BudgetStop(state["stopped"])
    if current["account_fingerprint"] != state["account_fingerprint"]:
        raise BudgetStop("account_changed")
    if (time.time() if now is None else now) >= state["resets_at"]:
        raise BudgetStop("weekly_window_expired; no new budget authorized")
    if current["resets_at"] != state["resets_at"]:
        raise BudgetStop(f"weekly_reset_timestamp_changed: saved={state['resets_at']}, "
                         f"observed={current['resets_at']}; no new budget authorized")
    if current["used_percent"] < state["baseline_used_percent"]:
        raise BudgetStop("quota_counter_decreased")
    if current["used_percent"] >= state["stop_at_used_percent"]:
        raise BudgetStop("authorized_weekly_budget_reserve_reached")


@contextmanager
def locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".quota.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def initialize(folder, baseline_used=58, budget_points=30, reserve_points=2, unlimited=False):
    with locked(folder):
        path = folder / "quota.json"
        existing = json.loads(path.read_text()) if path.exists() else None
        if unlimited:
            if existing and existing.get("budget_mode") == "unlimited":
                return existing
            state = dict(budget_mode="unlimited", stopped=None,
                         authorized_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                         authorization="explicit --no-weekly-budget",
                         previous_budget=existing)
            with (folder / "quota-events.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event="weekly_budget_removed",
                    time_beijing=state["authorized_beijing"],
                    previous_budget=existing)) + "\n")
            write_json(path, state)
            return state
        if path.exists():
            return existing
        current = weekly_snapshot(read_limits_retry())
        state = dict(**current, baseline_used_percent=baseline_used,
                     authorized_percentage_points=budget_points, reserve_percentage_points=reserve_points,
                     authorized_stop_at_used_percent=min(100, baseline_used+budget_points),
                     minimum_remaining_percent=100-min(100, baseline_used+budget_points),
                     stop_at_used_percent=min(100, baseline_used+budget_points)-reserve_points,
                     created_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                     accounting="whole account; includes concurrent sessions", stopped=None)
        check_snapshot(state, current)
        write_json(path, state)
        return state


def guard(folder):
    with locked(folder):
        path = folder / "quota.json"
        state = json.loads(path.read_text())
        if state.get("stopped"):
            error = QuotaUnavailable if state.get("stop_kind") == "quota_query_unavailable" else BudgetStop
            raise error(state["stopped"])
        if state.get("budget_mode") == "unlimited":
            # No quota RPC, weekly reserve, or reset deadline in this explicit mode.
            # Platform limits still apply to Codex requests themselves.
            return dict(budget_mode="unlimited", authorized_beijing=state["authorized_beijing"])
        current = None
        observations = []

        def observe():
            value = weekly_snapshot(read_limits_retry())
            observations.append(value)
            # Persist rejected readings too, so future stops can be diagnosed.
            with (folder / "quota-history.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(**value,
                    time_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())) + "\n")
            return value

        try:
            current = observe()
            try:
                check_snapshot(state, current)
            except BudgetStop:
                timestamp_only = (
                    time.time() < state["resets_at"]
                    and current["account_fingerprint"] == state["account_fingerprint"]
                    and state["baseline_used_percent"] <= current["used_percent"] < state["stop_at_used_percent"]
                    and current["resets_at"] != state["resets_at"])
                if not timestamp_only:
                    raise
                # No model request is allowed while verifying a changed timestamp.
                # Require TWO fresh readings matching the ORIGINAL window; never
                # adopt a new deadline, account, baseline, or allowance automatically.
                for _ in range(2):
                    current = observe()
                    check_snapshot(state, current)
                with (folder / "quota-events.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(event="transient_reset_timestamp_rechecked",
                        time_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                        observations=observations)) + "\n")
        except Exception as exc:
            state["stopped"] = str(exc) if isinstance(exc, BudgetStop) else f"{type(exc).__name__}: {exc}"
            state["stop_kind"] = "quota_query_unavailable" if isinstance(exc, QuotaUnavailable) else "budget_or_account"
            state["stopped_observation"] = current
            state["stopped_time_beijing"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
            write_json(path, state)
            error = QuotaUnavailable if isinstance(exc, QuotaUnavailable) else BudgetStop
            raise error(state["stopped"]) from exc
        return current


def recover_query_outage(folder):
    """Resume only a transport outage after TWO fresh checks of the original allowance."""
    with locked(folder):
        path = folder / "quota.json"
        state = json.loads(path.read_text())
        if state.get("stop_kind") != "quota_query_unavailable":
            raise BudgetStop(state.get("stopped") or "no recoverable quota-query outage")
        observations = []
        try:
            if time.time() >= state["resets_at"]:
                raise BudgetStop("weekly_window_expired; no new budget authorized")
            for _ in range(2):
                value = weekly_snapshot(read_limits())
                observations.append(value)
                with (folder / "quota-history.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(**value,
                        time_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())) + "\n")
                check_snapshot({**state, "stopped": None}, value)
        except (QuotaUnavailable, OSError, TimeoutError) as exc:
            raise QuotaUnavailable(str(exc)) from exc
        except BudgetStop as exc:
            state.update(stopped=str(exc), stop_kind="budget_or_account",
                         stopped_observation=observations[-1] if observations else None)
            write_json(path, state)
            raise
        with (folder / "quota-events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(event="quota_query_recovered",
                time_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                previous_error=state["stopped"], observations=observations,
                allowance_unchanged=True)) + "\n")
        state.update(stopped=None, stop_kind=None, stopped_observation=None)
        write_json(path, state)
        return observations[-1]
