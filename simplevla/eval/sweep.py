"""Measure evaluation throughput across parallel worker counts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from simplevla.eval.contract import read_result, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--levels", default="1,2,4,8,12,16")
    args, forwarded = parser.parse_known_args()
    try:
        levels = [int(part) for part in args.levels.split(",")]
        if not levels or len(set(levels)) != len(levels) or min(levels) <= 0:
            raise ValueError("choose distinct positive parallel levels")
        args.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    results = {}
    for level in levels:
        folder = args.out / f"p{level:02d}"
        status = subprocess.run([
            sys.executable, "-m", "simplevla.eval.run_jobs", str(args.manifest),
            "--out", str(folder), "--parallel", str(level), *forwarded,
        ], check=False).returncode
        results[str(level)] = {"exit_code": status, **read_result(folder / "summary.json")}
        write_json(args.out / "sweep.json", results)
        if status == 2:
            break
    print(json.dumps(results, indent=2))
    return int(any(row["exit_code"] for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
