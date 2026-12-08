"""Score the manifest and retain the distinction between failures and missing cells."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from simplevla.eval.contract import latest_attempt, latest_result, read_cells, write_json


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "count": len(ordered), "mean": round(mean(ordered), 3),
        "p50": median(ordered), "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
    }


def score(rows):
    valid = [row for row in rows if row.get("valid") is True]
    successes = sum(row.get("success") is True for row in valid)
    host_rows = [row for row in valid if "final_env_success" in row or "success_at_end" in row]
    host_successes = sum(
        row.get("final_env_success", row.get("success_at_end")) is True for row in host_rows
    )
    tool_rows = [row["tool_calls"] for row in valid if "tool_calls" in row]
    tool_types = sorted({name for row in tool_rows for name in row})
    tool_totals = {name: sum(row.get(name, 0) for row in tool_rows) for name in tool_types}
    tool_count = sum(tool_totals.values())
    return {
        "planned": len(rows), "valid": len(valid), "successes": successes,
        "infra_errors": sum(row.get("valid") is False for row in rows),
        "missing": sum(not row for row in rows),
        "success_rate": successes / len(valid) if valid else None,
        "ever_success": sum(row.get("ever_success") is True for row in valid),
        "host_final_observed": len(host_rows),
        "host_final_successes": host_successes,
        "host_final_success_rate": host_successes / len(valid)
        if valid and len(host_rows) == len(valid) else None,
        "outcomes": dict(Counter(row.get("outcome", row.get("reason")) for row in valid)),
        "mean_steps": mean(row["steps"] for row in valid) if valid else None,
        "mean_episode_s": mean(row["elapsed_s"] for row in valid) if valid else None,
        "distributions": {
            field: stats
            for field in ("steps", "turns", "elapsed_s", "worker_wall_s",
                          "simulated_s", "planner_elapsed_s", "protocol_errors")
            if (stats := distribution(row[field] for row in valid if field in row)) is not None
        },
        "tool_call_totals": tool_totals,
        "tool_call_share": {name: value / tool_count for name, value in tool_totals.items()}
        if tool_count else {},
        "tool_calls_per_episode": {
            name: dict(sorted(Counter(row.get(name, 0) for row in tool_rows).items()))
            for name in tool_types
        },
    }


def write_episode_index(root, cells):
    path = root / "episodes.jsonl"
    temporary = path.with_name(".episodes.jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for cell in cells:
            directory, result = latest_attempt(root, cell)
            folder = str(directory.relative_to(root)) if directory else None
            row = {
                **vars(cell), "cell": cell.key, "episode_dir": folder,
                "trajectory": f"{folder}/trajectory.jsonl"
                if directory and (directory / "trajectory.jsonl").is_file() else None,
                **{
                    key: result[key]
                    for key in ("valid", "success", "success_at_stop", "success_at_end", "final_env_success", "ever_success", "reason",
                                "outcome", "steps", "turns", "elapsed_s", "worker_wall_s",
                                "sam_cache_hits", "repeated_move_rejections",
                                "simulated_s", "planner_elapsed_s", "tool_calls", "tool_elapsed_s",
                                "protocol_errors", "init_state_sha256", "video", "normal_turns",
                                "max_control_steps", "termination_mode", "terminal_decision_turns",
                                "terminal_decision_trigger", "final_step_check_enabled", "final_step_check_turns")
                    if key in result
                },
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def summarize(cells, root):
    grouped = defaultdict(list)
    all_rows = []
    for cell in cells:
        row = latest_result(root, cell)
        grouped[f"{cell.benchmark}/{cell.suite}"].append(row)
        all_rows.append(row)
    report = score(all_rows)
    report["by_suite"] = {name: score(rows) for name, rows in sorted(grouped.items())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = summarize(read_cells(args.manifest), args.run_dir)
    write_json(args.run_dir / "summary.json", report)
    write_episode_index(args.run_dir, read_cells(args.manifest))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
