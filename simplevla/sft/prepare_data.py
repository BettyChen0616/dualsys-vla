"""Export one supervised Qwen3.5 tool decision per successful rollout turn."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import re

from simplevla.eval.contract import latest_attempt, read_cells
from simplevla.eval.prepare_eval_data import selection
from simplevla.harness.protocol import parse_call
from simplevla.sft.data import reserved_task


VALIDATION = Path(__file__).with_name("data") / "libero160.tsv"


def samples(path, cell, digest, *, excluded_turns=()):
    trajectory = path / "trajectory.jsonl"
    rows = []
    for line in trajectory.read_text(encoding="utf-8").splitlines():
        turn = json.loads(line)
        if "arguments" not in turn or turn["turn"] in excluded_turns:
            continue
        if turn.get("receipt", {}).get("status") == "tool_error":
            raise ValueError("failed tool execution")
        name = turn["tool"]
        if parse_call(name, turn["raw_arguments"]) != turn["arguments"]:
            raise ValueError(f"trace arguments disagree on turn {turn['turn']}")
        pictures = []
        for image in turn["images"]:
            picture = (path / image["path"]).resolve()
            if not picture.is_relative_to(path) or not picture.is_file():
                raise ValueError(f"missing or invalid frame {picture}")
            pictures.append({"label": image["label"], "path": str(picture)})
        if not 1 <= len(pictures) <= 6:
            raise ValueError(f"unexpected image count on turn {turn['turn']}")
        rows.append({
            "harness_version": turn["context"].get("harness_version", 2 if "goal_state" in turn["context"] else 1),
            "context": turn["context"], "images": pictures, "decision": turn["decision"],
            "tool": name, "arguments": json.loads(turn["raw_arguments"]),
            "source": {"cell": cell.key, "init_sha256": digest, "turn": turn["turn"],
                       "episode_dir": str(path)},
        })
    if not rows or rows[-1]["tool"] != "stop":
        raise ValueError("successful trajectory has no final stop target")
    return rows


def export(sources, out, init_ids, max_episodes, validation, max_turns=None):
    held_out = read_cells(validation)
    reserved = {cell.init_sha256 for cell in held_out}
    held_keys = {(c.benchmark, c.suite, c.task_id, c.init_id) for c in held_out}
    buckets = defaultdict(deque)
    seen = set()
    for source in sources:
        source = source.resolve()
        evaluation = source / "evaluation" if (source / "evaluation").is_dir() else source
        for cell in read_cells(evaluation / "manifest.tsv"):
            key = (cell.benchmark, cell.suite, cell.task_id, cell.init_id)
            if init_ids is not None and cell.init_id not in init_ids:
                continue
            if reserved_task(*key[:3]) or key in held_keys:
                continue
            path, result = latest_attempt(evaluation, cell)
            if not result.get("valid") or not result.get("success_at_stop"):
                continue
            if max_turns is not None and result["turns"] > max_turns:
                continue
            digest = result.get("init_state_sha256")
            if not digest or digest in reserved or digest in seen:
                continue
            if not re.fullmatch(r"[a-f0-9]{64}", digest) or (cell.init_sha256 and cell.init_sha256 != digest):
                raise ValueError(f"invalid initial-state digest for {cell.key}")
            try:
                rows = samples(path.resolve(), cell, digest)
            except (KeyError, ValueError, OSError) as exc:
                print(f"skip {cell.key}: {exc}")
                continue
            seen.add(digest)
            buckets[cell.benchmark, cell.suite, cell.task_id].append(rows)
    if not buckets:
        raise ValueError("no successful eligible episodes with complete trajectories")
    out.parent.mkdir(parents=True, exist_ok=True)
    episodes = turns = 0
    with out.open("x", encoding="utf-8") as target:
        while buckets and (max_episodes is None or episodes < max_episodes):
            for task in tuple(sorted(buckets)):
                rows = buckets[task].popleft()
                if not buckets[task]:
                    del buckets[task]
                for row in rows:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                episodes += 1
                turns += len(rows)
                if max_episodes is not None and episodes >= max_episodes:
                    break
    return episodes, turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path,
                        help="evaluation directories, or their parent run directories")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--train-init-ids", help="optional init-ID restriction, such as 4-9")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-turns", type=int, help="maximum rollout turns, including stop")
    args = parser.parse_args()
    try:
        if args.max_episodes is not None and args.max_episodes < 1:
            raise ValueError("--max-episodes must be positive")
        if args.max_turns is not None and args.max_turns < 1:
            raise ValueError("--max-turns must be positive")
        ids = set(selection(args.train_init_ids)) if args.train_init_ids else None
        episodes, turns = export(args.sources, args.out, ids, args.max_episodes, args.validation,
                                 max_turns=args.max_turns)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{episodes} episodes, {turns} supervised turns → {args.out}")


if __name__ == "__main__":
    main()
