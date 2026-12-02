"""Build a TSV manifest from the installed LIBERO or LIBERO-PRO suite."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
from importlib import import_module
from io import StringIO
from pathlib import Path
import sys

import numpy as np

from simplevla.eval.contract import COLUMNS, Cell
from simplevla.harness.runtime import configure_assets

STANDARD = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def selection(text):
    values = []
    for item in text.split(","):
        start, dash, end = item.partition("-")
        lo, hi = int(start), int(end) if dash else int(start)
        if not 0 <= lo <= hi:
            raise ValueError(f"invalid range: {item}")
        values.extend(range(lo, hi + 1))
    return sorted(set(values))


def build_cells(benchmark, suites=None, tasks=None, init_ids="0-9", seed=0,
                *, skip_unavailable=False):
    suites = suites or (
        STANDARD if benchmark == "libero"
        else tuple(f"{name}_{variant}" for name in STANDARD for variant in ("task", "swap"))
    )
    starts = selection(init_ids)
    chosen_tasks = selection(tasks) if tasks is not None else None
    rows, skipped = [], []
    with ExitStack() as resources:
        package = configure_assets(benchmark, None, resources)
        module = import_module(f"{package}.benchmark")
        for name in dict.fromkeys(suites):
            suite = module.get_benchmark(name)()
            for task in chosen_tasks if chosen_tasks is not None else range(suite.n_tasks):
                if not 0 <= task < suite.n_tasks:
                    raise ValueError(f"{name} does not contain task {task}")
                states = suite.get_task_init_states(task)
                for init in starts:
                    if init >= len(states):
                        detail = f"{name} task {task} does not contain init {init}"
                        if not skip_unavailable:
                            raise ValueError(detail)
                        skipped.append(detail)
                        continue
                    array = np.ascontiguousarray(states[init])
                    digest = hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()
                    rows.append(Cell(benchmark, name, task, init, seed, digest))
    if not rows:
        raise ValueError("no requested cells have usable initial states")
    return rows, skipped


def manifest_bytes(cells):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, COLUMNS, delimiter="\t")
    writer.writeheader()
    writer.writerows(vars(cell) for cell in cells)
    return output.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero", "libero-pro"), required=True)
    parser.add_argument("--suite", action="append", help="repeat for multiple suites")
    parser.add_argument("--tasks", help="comma-separated task IDs and inclusive ranges")
    parser.add_argument("--init-ids", default="0-9")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-unavailable", action="store_true",
                        help="report and omit missing init IDs, including empty PRO tasks")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        rows, skipped = build_cells(
            args.benchmark, args.suite, args.tasks, args.init_ids, args.seed,
            skip_unavailable=args.skip_unavailable,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as output:
            output.write(manifest_bytes(rows))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    for detail in skipped:
        print(f"omitted: {detail}", file=sys.stderr)
    print(f"{len(rows)} cells, {len(skipped)} unavailable → {args.out}")


if __name__ == "__main__":
    main()
