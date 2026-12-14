"""Freeze the 160-task LIBERO-PRO seed split without changing installed assets."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from simplevla.eval.contract import Cell, write_json
from simplevla.eval.prepare_eval_data import manifest_bytes

SUITES = tuple(f"libero_{base}_{variant}" for base in ("spatial", "object", "goal", "10")
               for variant in ("swap", "object", "lan", "task"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(bank, previous_eval=None, exclusion_manifest=None):
    bank = bank.resolve()
    source = bank / "source"
    checks = dict((name, sha) for sha, name in
                  (line.split(maxsplit=1) for line in (bank / "source-checksums.sha256").read_text().splitlines()))
    for name, sha in checks.items():
        if digest(source / name) != sha:
            raise ValueError(f"source checksum mismatch: {name}")
    installed = Path(next(iter(find_spec("liberopro").submodule_search_locations)))
    package = bank / "packages/liberopro"
    inner = package / "liberopro"
    inner.mkdir(parents=True, exist_ok=True)
    shutil.copy2(installed / "__init__.py", package / "__init__.py")
    shutil.copy2(installed / "liberopro/__init__.py", inner / "__init__.py")
    for child in (installed / "liberopro").iterdir():
        if child.name in ("__init__.py", "__pycache__", "bddl_files", "init_files"):
            continue
        dest = inner / child.name
        if not dest.exists():
            dest.symlink_to(child.resolve(), target_is_directory=child.is_dir())
    shutil.copytree(source / "bddl_files", inner / "bddl_files", dirs_exist_ok=True)
    if not (inner / "init_files").exists():
        (inner / "init_files").symlink_to(source / "init_files", target_is_directory=True)
    sys.path.insert(0, str(bank / "packages"))
    from simplevla.harness.runtime import configure_assets
    from simplevla.eval.captain_pro import state_hash
    if exclusion_manifest:
        previous = json.loads(exclusion_manifest.read_text())
        excluded_hashes = set(previous["state_hashes"])
        if previous.get("schema") != "captain-pro800-exclusion-hashes/v1" or len(excluded_hashes) != 800:
            raise ValueError("Expected the complete 800-state CaPtain exclusion manifest")
    else:
        previous = json.loads((previous_eval / "contract.json").read_text())
        excluded_hashes = {row["state_sha256"] for row in previous["cells"].values()}
    entries, tasks, eval_cells, candidates, excluded = {}, [], [], [], []
    repairs = []
    with ExitStack() as resources:
        name = configure_assets("libero-pro", None, resources)
        benchmarks = import_module(name + ".benchmark")
        utils = import_module(name + ".envs.bddl_utils")
        strict_parse = utils._core_robosuite_parse_problem
        for suite_name in SUITES:
            suite = benchmarks.get_benchmark(suite_name)()
            if suite.n_tasks != 10:
                raise ValueError(f"expected ten tasks: {suite_name}")
            for task_id in range(10):
                task = suite.get_task(task_id)
                bddl = inner / "bddl_files" / task.problem_folder / task.bddl_file
                # Strict parsing is mandatory: the installed fork otherwise silently
                # replaces malformed tasks. Only documented punctuation repairs apply.
                try:
                    parsed = strict_parse(str(bddl))
                except Exception:
                    text = bddl.read_text()
                    if (suite_name, task_id) in {("libero_spatial_task", 3), ("libero_spatial_task", 7)}:
                        if text.count(")") != text.count("(") + 1:
                            raise
                        text = text.rstrip()[:-1] + "\n"
                    elif (suite_name, task_id) == ("libero_10_task", 2) and text.count("And (Turnon") == 1:
                        text = text.replace("And (Turnon", "(And (Turnon", 1)
                    else:
                        raise
                    before = digest(bddl)
                    bddl.write_text(text)
                    parsed = strict_parse(str(bddl))
                    repairs.append(dict(suite=suite_name, task_id=task_id, before=before, after=digest(bddl)))
                if not parsed.get("goal_state"):
                    raise ValueError(f"empty goal: {suite_name}/{task_id}")
                words = parsed["language_instruction"]
                instruction = " ".join(words) if isinstance(words, list) else words
                states = suite.get_task_init_states(task_id)
                if len(states) < 50:
                    raise ValueError(f"missing states: {suite_name}/{task_id}: {len(states)}")
                task_cells = []
                for seed in range(1, 50):
                    state = np.ascontiguousarray(states[seed], dtype=np.float64).reshape(-1)
                    if not np.isfinite(state).all():
                        raise ValueError("nonfinite initial state")
                    cell = Cell("libero-pro", suite_name, task_id, seed, seed, state_hash(state))
                    dest = bank / "states" / suite_name / f"t{task_id:03d}_s{seed:02d}.npy"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    np.save(dest, state, allow_pickle=False)
                    entries[cell.key] = dict(file=str(dest.relative_to(bank)), file_sha256=digest(dest),
                                             state_sha256=cell.init_sha256, task_name=task.name,
                                             instruction=instruction, source_index=seed,
                                             bddl_sha256=digest(bddl))
                    task_cells.append(cell)
                eval_cells.extend(task_cells[:10])
                tasks.append(dict(suite=suite_name, task_id=task_id, task_name=task.name,
                                  instruction=instruction, target_successes=10,
                                  bddl_sha256=digest(bddl), initial_states=len(states)))
                candidates.extend(task_cells[10:])
    excluded_hashes.update(c.init_sha256 for c in eval_cells)
    allowed, seen = [], set()
    for cell in candidates:
        identity = (cell.suite, cell.task_id, cell.init_sha256)
        reason = "evaluation_state_overlap" if cell.init_sha256 in excluded_hashes else (
            "duplicate_state_for_task" if identity in seen else None)
        if reason:
            excluded.append(dict(cell=cell.key, reason=reason, init_sha256=cell.init_sha256))
        else:
            allowed.append(cell)
            seen.add(identity)
    if len(tasks) != 160 or len(eval_cells) != 1600:
        raise ValueError("incomplete task split")
    for task in tasks:
        eligible = [c.seed for c in allowed if (c.suite, c.task_id) == (task["suite"], task["task_id"])]
        task["eligible_seeds"] = eligible
        if len(eligible) < 10:
            raise ValueError(f"fewer than ten non-evaluation states: {task}")
    write_json(bank / "contract.json", dict(schema="libero-pro-160-seed-split/v1",
               source=json.loads((bank / "source.json").read_text()),
               seed_semantics="init_id == environment seed == native state index; zero-based indices",
               settling_steps=5, settling_gripper="preserve_initial_fraction", cells=entries))
    (bank / "eval-seeds1-10.tsv").write_bytes(manifest_bytes(eval_cells))
    (bank / "collect-seeds11-49.tsv").write_bytes(manifest_bytes(allowed))
    write_json(bank / "tasks.json", tasks)
    write_json(bank / "preflight.json", dict(tasks=160, target_successes=1600,
               evaluation_cells=1600, eligible_candidates=len(allowed), excluded=excluded,
               evaluation_overlap=0, strict_bddl_parse_passed=160, syntax_repairs=repairs,
               contract_sha256=digest(bank / "contract.json")))
    print(json.dumps(dict(tasks=160, evaluation_cells=1600, eligible_candidates=len(allowed),
                         excluded=len(excluded), syntax_repairs=len(repairs))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    exclusion = parser.add_mutually_exclusive_group(required=True)
    exclusion.add_argument("--previous-eval", type=Path)
    exclusion.add_argument("--exclusion-manifest", type=Path)
    opts = parser.parse_args()
    prepare(opts.bank, opts.previous_eval, opts.exclusion_manifest)
