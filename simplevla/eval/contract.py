"""Stable TSV cells and atomic JSON artifacts."""

import csv
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Cell:
    benchmark: str
    suite: str
    task_id: int
    init_id: int
    seed: int
    init_sha256: str = ""

    def __post_init__(self):
        if self.benchmark not in {"libero", "libero-pro"}:
            raise ValueError(f"unknown benchmark: {self.benchmark}")
        if not re.fullmatch(r"libero_[a-z0-9_]+", self.suite):
            raise ValueError(f"invalid suite: {self.suite}")
        if min(self.task_id, self.init_id, self.seed) < 0 or self.seed >= 2**32:
            raise ValueError("task_id, init_id and seed must be non-negative, seed below 2^32")
        if self.init_sha256 and not re.fullmatch(r"[a-f0-9]{64}", self.init_sha256):
            raise ValueError("init_sha256 must be a lowercase SHA-256 hex digest")

    @property
    def key(self):
        return (
            f"{self.benchmark}/{self.suite}/"
            f"t{self.task_id:03d}_i{self.init_id:03d}_s{self.seed}"
        )


COLUMNS = ("benchmark", "suite", "task_id", "init_id", "seed", "init_sha256")


def read_cells(path: Path, data: bytes | None = None):
    contents = path.read_bytes() if data is None else data
    with StringIO(contents.decode("utf-8"), newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if tuple(reader.fieldnames or ()) not in (COLUMNS, COLUMNS[:-1]):
            raise ValueError(f"{path}: expected TSV columns {', '.join(COLUMNS[:-1])} [init_sha256]")
        cells = []
        keys = set()
        for row in reader:
            try:
                if None in row:
                    raise ValueError("extra columns")
                cell = Cell(
                    row["benchmark"], row["suite"], int(row["task_id"]),
                    int(row["init_id"]), int(row["seed"]), row.get("init_sha256") or "",
                )
                if cell.key in keys:
                    raise ValueError(f"duplicate cell {cell.key}")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
            keys.add(cell.key)
            cells.append(cell)
    if not cells:
        raise ValueError(f"{path}: manifest is empty")
    return cells


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_result(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return result if isinstance(result, dict) else {}


def attempts(root, cell):
    return sorted(
        path for path in (root / cell.key).glob("attempt-*")
        if path.is_dir() and re.fullmatch(r"attempt-\d{6}", path.name)
    )


def latest_result(root, cell):
    return latest_attempt(root, cell)[1]


def latest_attempt(root, cell):
    last = (None, {})
    for directory in reversed(attempts(root, cell)):
        result = read_result(directory / "result.json")
        if result.get("valid") is True:
            return directory, result
        if last[0] is None and result:
            last = (directory, result)
    return last
