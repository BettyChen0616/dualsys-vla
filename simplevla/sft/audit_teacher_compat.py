"""Audit accepted H1 episodes and compare teacher distributions before SFT mixing."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

from simplevla.eval.contract import Cell, write_json
from simplevla.harness.protocol import SYSTEM, tool_schemas
from simplevla.sft.collect_pro import quality
from simplevla.sft.prepare_data import samples


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return dict(n=len(values), mean=round(statistics.mean(values), 3),
                median=statistics.median(values), min=values[0], max=values[-1],
                p90=values[min(len(values)-1, int((len(values)-1)*.90))])


def summarize(episodes):
    turns = [turn for episode in episodes for turn in episode["turns"]]
    counts = Counter(t.get("tool", "invalid") for t in turns)
    vla = [t for t in turns if t.get("tool") == "vla"]
    return dict(
        episodes=len(episodes), supervised_turns=len(turns),
        turn_distribution=distribution([len(e["turns"]) for e in episodes]),
        decision_words=distribution([len(t["decision"].split()) for t in turns]),
        decision_characters=distribution([len(t["decision"]) for t in turns]),
        image_count=distribution([len(t["images"]) for t in turns]),
        tool_counts=dict(counts),
        tool_proportions={k: round(v / len(turns), 4) for k, v in counts.items()},
        vla_duration_s=distribution([t["arguments"]["duration_s"] for t in vla]),
        vla_instruction_words=distribution([len(t["arguments"]["instruction"].split()) for t in vla]),
        by_suite=dict(Counter(e["suite"] for e in episodes)),
        single_vla_episodes=sum(sum(t["tool"] == "vla" for t in e["turns"]) == 1 for e in episodes),
    )


def audit(index, processor=None, eval_hashes=()):
    entries = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    checked, problems, rows = [], [], []
    seen = set()
    for entry in entries:
        cell = Cell(**{k: entry[k] for k in Cell.__dataclass_fields__})
        folder = Path(entry["episode_dir"]).resolve()
        errors = []
        try:
            ok, reasons, result = quality(folder, cell)
            errors.extend(reasons if not ok else [])
            cfg = json.loads((folder / "config.json").read_text())
            expected = dict(behavior_profile="h1", protocol_version=1, framework_version=4,
                            max_turns=20, episode_seconds=600, external_limits=False,
                            max_steps=600 if cell.suite.startswith("libero_10_") else 400)
            for key, value in expected.items():
                if cfg.get(key) != value:
                    errors.append(f"config.{key}: {cfg.get(key)!r} != {value!r}")
            if (folder / "system.txt").read_text() != SYSTEM:
                errors.append("system_mismatch")
            if json.loads((folder / "tools.json").read_text()) != tool_schemas(1):
                errors.append("tool_schema_mismatch")
            if not 11 <= cell.seed <= 49 or cell.seed != cell.init_id:
                errors.append("wrong_collection_seed")
            if cell.init_sha256 in eval_hashes:
                errors.append("evaluation_state_leakage")
            if cell.init_sha256 in seen:
                errors.append("duplicate_initial_state")
            seen.add(cell.init_sha256)
            trace = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
            exported = samples(folder, cell, cell.init_sha256)
            if len(exported) != len(trace):
                errors.append("export_dropped_turns")
            for t, row in zip(trace, exported):
                if row["harness_version"] != 1:
                    errors.append("wrong_training_protocol")
                if t["receipt"].get("schema_version") != "receipt.v1":
                    errors.append("receipt_schema_mismatch")
                if "goal_state" in t["context"] or "progress" in t["context"]:
                    errors.append("non_h1_context")
                if any(key in t["context"] for key in ("success", "success_at_stop", "reward")):
                    errors.append("privileged_context")
                if processor is not None:
                    from simplevla.sft.data import render_pair
                    prompt, full = render_pair(processor, row)
                    if not full.startswith(prompt) or full == prompt:
                        errors.append("training_template_boundary")
            if not errors:
                checked.append(dict(suite=cell.suite, turns=exported, cell=cell.key))
                rows.extend(exported)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        if errors:
            problems.append(dict(cell=cell.key, episode_dir=str(folder), errors=sorted(set(errors))))
    return dict(index=str(index), checked_episodes=len(entries), passed_episodes=len(checked),
                failed_episodes=len(problems), problems=problems,
                actual_processor_template_checked=processor is not None,
                all=summarize(checked),
                long=summarize([e for e in checked if e["suite"].startswith("libero_10_")]),
                initial_hashes=sorted(seen)), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qwen-index", type=Path, required=True)
    p.add_argument("--astra-index", type=Path)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--processor", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    processor = None
    if args.processor:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(str(args.processor), local_files_only=True)
    from simplevla.eval.contract import read_cells
    eval_hashes = {c.init_sha256 for c in read_cells(args.bank / "eval-seeds1-10.tsv")}
    args.out.mkdir(parents=True, exist_ok=True)
    qwen, _ = audit(args.qwen_index, processor, eval_hashes)
    result = dict(time_beijing=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  system_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(), qwen=qwen,
                  astra_status="not_collected; empirical comparison pending",
                  semantic_review="Not certified by schema checks; inspect visual evidence and recovery.")
    if args.astra_index:
        astra, rows = audit(args.astra_index, processor, eval_hashes)
        overlap = set(astra["initial_hashes"]) & set(qwen["initial_hashes"])
        result.update(astra=astra, astra_status="audited", duplicate_states_between_teachers=sorted(overlap))
        # A preview only: never silently add candidates to a frozen training set.
        with (args.out / "astra_sft_preview.jsonl").open("w") as out:
            for row in rows:
                if row["source"]["init_sha256"] not in overlap:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.out / "compatibility.json", result)
    print(json.dumps({"report": str(args.out / "compatibility.json"),
                      "qwen_checked": qwen["checked_episodes"], "qwen_failed": qwen["failed_episodes"],
                      "qwen_long": qwen["long"], "astra_status": result["astra_status"]}))
    if qwen["failed_episodes"] or result.get("astra", {}).get("failed_episodes"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
