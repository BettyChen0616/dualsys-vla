"""Select a dataset and policy, then evaluate a frozen manifest."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from simplevla.eval.contract import read_cells
from simplevla.eval.prepare_eval_data import build_cells, manifest_bytes
from simplevla.eval.run_jobs import add_run_options, run_manifest, validate_run_options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("libero", "libero-pro"), required=True)
    parser.add_argument("--manifest", type=Path, help="reuse a fixed CaPtain-style TSV manifest")
    parser.add_argument("--suite", action="append", help="repeat to select multiple suites")
    parser.add_argument("--tasks", help="task IDs, e.g. 0-3,7")
    parser.add_argument("--init-ids", help="initial state IDs, default 0-9")
    parser.add_argument("--seed", type=int, help="environment seed, default 0")
    parser.add_argument("--strict-inits", action="store_true",
                        help="reject absent initial states instead of reporting and omitting them on PRO")
    parser.add_argument("--dry-run", action="store_true", help="validate and print the plan")
    add_run_options(parser)
    args = parser.parse_args(argv)
    try:
        validate_run_options(args)
        if args.manifest:
            if any(value is not None for value in (args.suite, args.tasks, args.init_ids, args.seed)) or args.strict_inits:
                raise ValueError("--manifest already fixes suites, tasks and initial states")
            data = args.manifest.read_bytes()
            cells = read_cells(args.manifest, data)
            if any(cell.benchmark != args.dataset for cell in cells):
                raise ValueError(f"manifest contains cells outside --dataset {args.dataset}")
            skipped = []
        else:
            with redirect_stdout(sys.stderr):
                cells, skipped = build_cells(
                    args.dataset, args.suite, args.tasks,
                    args.init_ids if args.init_ids is not None else "0-9",
                    args.seed if args.seed is not None else 0,
                    skip_unavailable=args.dataset == "libero-pro" and not args.strict_inits,
                )
            data = manifest_bytes(cells)
        for item in skipped:
            print(f"omitted: {item}", file=sys.stderr)
        print(json.dumps({
            "dataset": args.dataset, "policy": args.strategy, "model": args.model,
            **({"framework_version": 4, "behavior_profile": args.behavior_profile}
               if args.harness_version == 4 else {}),
            "vla_backend": args.vla_backend, "planned": len(cells), "omitted": len(skipped),
            "by_suite": dict(Counter(cell.suite for cell in cells)),
            "out": str(args.out), "dry_run": args.dry_run,
        }, indent=2), flush=True)
        if args.dry_run:
            return 0
        return run_manifest(args, cells, data)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
