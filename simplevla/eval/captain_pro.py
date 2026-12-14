"""Import CaPtain's published 800 frozen PRO starts, without pruning cells."""

import argparse
from contextlib import ExitStack, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import time
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from simplevla.eval.contract import COLUMNS, Cell, read_cells, write_json
from simplevla.eval.prepare_eval_data import manifest_bytes

HARNESS_REVISION = "de38d6d63b710caf356320a3c046b72b6d299514"
ARTIFACT_REVISION = "1d79c2d4647fcb7ba254df10f302643cd5b86a4c"
ARTIFACT_URL = f"https://huggingface.co/datasets/YijiaFan/CaPtain-artifacts/resolve/{ARTIFACT_REVISION}/eval"
FIELDS = ("id benchmark cell variant suite task_id seed init_index init_state_file "
          "init_state_sha256 max_case max_arm instruction").split()

# The installed RLinf PRO release has three malformed BDDL files. Its parser
# silently substitutes an unrelated task on parse failure. Repair syntax only,
# under exact source hashes; never substitute a scene, object, or goal.
BDDL_FIXES = {
    ("libero_spatial_task", 3): ("ef1a87899afcf9b4553aff37a8f7bfc8fd5c433c7784c14f930e9512cb85a2e4", "extra_close"),
    ("libero_spatial_task", 7): ("d4ab21078f033fc1dbda7c4e3128172787a4b907bb263b5370e02153d6e07085", "extra_close"),
    ("libero_10_task", 2): ("41e17c41f4c807f34f1997c4f157a7f659efb3f16d96e579b1915785bfd9f340", "and_open"),
}


def scene_file(source, suite, task, resources):
    fix = BDDL_FIXES.get((suite, task))
    if fix is None:
        return source
    data = source.read_bytes()
    if sha256(data) != fix[0]:
        raise ValueError(f"BDDL source changed; revalidate syntax repair: {source}")
    text = data.decode()
    if fix[1] == "extra_close":
        text = text.rstrip()[:-1] + "\n"
    else:
        if text.count("And (Turnon") != 1:
            raise ValueError("unexpected PRO conjunction syntax")
        text = text.replace("And (Turnon", "(And (Turnon", 1)
    folder = Path(resources.enter_context(TemporaryDirectory(prefix="simplevla-pro-bddl-")))
    target = folder / source.name
    target.write_text(text)
    return target


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def state_hash(state):
    state = np.ascontiguousarray(state)
    return sha256(str(state.shape).encode() + state.tobytes())


def download(url, path, expected=None):
    if path.is_file() and (expected is None or sha256(path.read_bytes()) == expected):
        return
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if expected and sha256(data) != expected:
                raise ValueError(f"checksum mismatch: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def load_start(bank, cell):
    """Verify both published file hash and runtime array hash; no fallback."""
    bank = Path(bank).resolve()
    contract = json.loads((bank / "contract.json").read_text())
    row = contract["cells"][cell.key]
    path = (bank / row["file"]).resolve()
    if not path.is_relative_to(bank):
        raise ValueError("frozen state escaped its artifact directory")
    data = path.read_bytes()
    if sha256(data) != row["file_sha256"]:
        raise ValueError(f"frozen state file checksum mismatch: {path}")
    state = np.ascontiguousarray(np.load(io.BytesIO(data), allow_pickle=False), dtype=np.float64).reshape(-1)
    if state_hash(state) != row["state_sha256"] or (
        cell.init_sha256 and cell.init_sha256 != row["state_sha256"]
    ):
        raise ValueError(f"frozen state array checksum mismatch: {path}")
    if not np.isfinite(state).all():
        raise ValueError(f"nonfinite frozen state: {path}")
    return state, row


def reference_rows(reference, data, task_metadata):
    """Accept the original CaPtain TSV and the frozen six-column RL840 manifest."""
    if data.splitlines()[0:1] != ["\t".join(COLUMNS).encode()]:
        return list(csv.DictReader(
            (line for line in data.decode().splitlines() if line and not line.startswith("#")),
            fieldnames=FIELDS, delimiter="\t",
        ))
    cells = read_cells(reference, data)
    if sha256(manifest_bytes(cells)) != "22b986ac33ca64f7ece100ef2c9f73bbd53023fd9e2723d164eacbf45294150f":
        raise ValueError("Expected the frozen RL840 evaluation/libero_pro800.tsv")
    rows = []
    for cell in cells:
        meta = task_metadata[cell.suite, cell.task_id]
        state = meta["states"][str(cell.seed)]
        rows.append(dict(suite=cell.suite, task_id=cell.task_id, seed=cell.seed,
                         init_state_file=state["file"], init_state_sha256=state["sha256"],
                         init_sha256=cell.init_sha256, instruction=meta["instruction"]))
    return rows


def prepare(out, reference_tsv):
    out.mkdir(parents=True, exist_ok=True)
    reference = out / "captain_800.tsv"
    data = reference_tsv.read_bytes()
    if reference.exists() and reference.read_bytes() != data:
        raise ValueError("existing reference TSV differs")
    reference.write_bytes(data)
    manifest = out / "captain_manifest.json"
    download(f"{ARTIFACT_URL}/libero_pro_postask/manifest.json", manifest)
    if sha256(manifest.read_bytes()) != "fc4056097b7938b5cc16e928fcef9bec3888f0e0ef32855b169701f8a7fde5cf":
        raise ValueError("CaPtain manifest checksum mismatch")
    selected = json.loads(manifest.read_text())["selected"]
    task_metadata = {(item["suite"], item["task_id"]): item for item in selected}
    rows = reference_rows(reference, data, task_metadata)
    if len(rows) != 800:
        raise ValueError(f"expected 800 official rows, received {len(rows)}")

    def acquire(row):
        relative = row["init_state_file"]
        path = (out / relative).resolve()
        if not path.is_relative_to(out.resolve()):
            raise ValueError("invalid artifact path")
        download(f"{ARTIFACT_URL}/{relative}", path, row["init_state_sha256"])
        state = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(-1)
        suite, task, seed = row["suite"], int(row["task_id"]), int(row["seed"])
        meta = task_metadata[suite, task]
        published = meta["states"][str(seed)]
        if published["sha256"] != row["init_state_sha256"] or seed not in meta["seeds"]:
            raise ValueError("task list and published manifest disagree")
        requested_seed = next((r["dropped"] for r in meta["replaced"] if r["replacement"] == seed), seed)
        cell = Cell("libero-pro", suite, task, seed, seed, state_hash(state))
        if row.get("init_sha256") and cell.init_sha256 != row["init_sha256"]:
            raise ValueError(f"RL840 and CaPtain initial state differ: {cell.key}")
        return cell, {
            "file": relative, "file_sha256": row["init_state_sha256"],
            "state_sha256": cell.init_sha256, "instruction": row["instruction"],
            "task_name": meta["task"], "requested_seed": requested_seed,
            "actual_seed": seed, "source_index": published["index"],
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        entries = []
        for index, entry in enumerate(pool.map(acquire, rows), 1):
            entries.append(entry)
            if index % 100 == 0:
                print(f"verified {index}/800 frozen starts", flush=True)
    cells = [cell for cell, _ in entries]
    if len({cell.key for cell in cells}) != 800:
        raise ValueError("duplicate official cells")
    contract = {
        "schema": "captain-pro-postask-800/v1", "harness_revision": HARNESS_REVISION,
        "artifact_revision": ARTIFACT_REVISION, "official_tsv_sha256": sha256(data),
        "official_manifest_sha256": sha256(manifest.read_bytes()),
        "settling_steps": 5, "settling_gripper": "preserve_initial_fraction",
        "cells": {cell.key: row for cell, row in entries},
    }
    saved = out / "contract.json"
    if saved.exists() and json.loads(saved.read_text()) != contract:
        raise ValueError("existing frozen contract differs")
    write_json(saved, contract)
    (out / "manifest.tsv").write_bytes(manifest_bytes(cells))
    print(f"800 frozen starts ready: {out}", flush=True)


def check_environments(bank):
    """One real simulator reset per task, plus all five replacement starts; no policy/GPU server."""
    from importlib import import_module
    from simplevla.harness.runtime import configure_assets

    # LIBERO caches its config path at import time. Keep that first config alive
    # across these resets; production evaluates each episode in a new process.
    with ExitStack() as resources, redirect_stdout(io.StringIO()):
        package = configure_assets("libero-pro", None, resources)
        import_module(package)
        return _check_environments(bank)


def _check_environments(bank):
    from simplevla.harness.runtime import Runtime

    report = {"checked": [], "failures": []}
    seen = set()
    for cell in read_cells(bank / "manifest.tsv"):
        if (cell.suite, cell.task_id) in seen and cell.seed <= 10:
            continue
        seen.add((cell.suite, cell.task_id))
        args = SimpleNamespace(
            benchmark=cell.benchmark, suite=cell.suite, task=cell.task_id,
            init_id=cell.init_id, seed=cell.seed, init_sha256=cell.init_sha256,
            initial_state_bank=bank, assets_dir=None, max_steps=600,
            sam_url="http://127.0.0.1:18114", vla_backend="openpi",
            openpi_host="127.0.0.1", openpi_port=18221, harness_version=3,
        )
        try:
            with ExitStack() as resources, redirect_stdout(io.StringIO()):
                runtime = Runtime(args, resources)
                shape = list(runtime.raw["agentview_image"].shape)
                if shape != [256, 256, 3]:
                    raise ValueError(f"unexpected camera shape {shape}")
                report["checked"].append({"cell": cell.key, "initial_success": runtime.success,
                                          "state_sha256": runtime.init_sha256, "camera_shape": shape})
        except Exception as exc:
            report["failures"].append({"cell": cell.key, "error": str(exc)})
        write_json(bank / "environment_preflight.json", report)
        print(f"environment preflight: {len(report['checked'])} passed, {len(report['failures'])} failed", flush=True)
    if report["failures"]:
        raise RuntimeError("frozen PRO state preflight failed; see environment_preflight.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference-tsv", type=Path)
    parser.add_argument("--check-environments", action="store_true")
    args = parser.parse_args()
    if args.check_environments:
        check_environments(args.out.resolve())
    elif args.reference_tsv:
        prepare(args.out.resolve(), args.reference_tsv)
    else:
        parser.error("provide --reference-tsv or --check-environments")


if __name__ == "__main__":
    main()
