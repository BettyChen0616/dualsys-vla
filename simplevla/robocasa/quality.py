"""H1 optional_decision_v1: real success at stop and intact execution artifacts."""
import json
from pathlib import Path


def check(folder):
    folder = Path(folder)
    result = json.loads((folder / "result.json").read_text())
    reasons = []
    if not result.get("valid"):
        reasons.append("infra_error")
    if not result.get("success_at_stop") or result.get("reason") != "stop":
        reasons.append(result.get("outcome", result.get("reason", "not_success_at_stop")))
    if result.get("protocol_errors", 0):
        reasons.append("protocol_errors")
    if result.get("first_success_step") == 0:
        reasons.append("already_successful_initial_state")
    for name in ("trajectory.jsonl", "control_states.jsonl", "episode.mp4", "config.json", "system.txt"):
        p = folder / name
        if not p.is_file() or p.stat().st_size == 0:
            reasons.append("missing_artifact:" + name)
    if (folder / "trajectory.jsonl").is_file():
        from simplevla.harness.protocol import parse_call
        rows = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
        if len(rows) != result.get("turns"):
            reasons.append("incomplete_trajectory")
        for row in rows:
            if row.get("decision") is not None and not isinstance(row["decision"], str):
                reasons.append("invalid_decision_type")
            if not row.get("images"):
                reasons.append("missing_observation")
            for image in row.get("images", []):
                path = (folder / image["path"]).resolve()
                if not path.is_relative_to(folder.resolve()) or not path.is_file() or path.stat().st_size == 0:
                    reasons.append("missing_image")
            if row.get("tool") is None:
                continue
            try:
                parse_call(row["tool"], json.dumps(row["arguments"]))
            except (ValueError, TypeError, KeyError):
                reasons.append("invalid_tool_call")
                break
        if not rows or rows[-1].get("tool") != "stop":
            reasons.append("missing_terminal_stop")
    return not reasons, sorted(set(reasons)), result
