"""Evidence-preserving preparation; candidates require visual review before training."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from simplevla.eval.contract import latest_attempt, read_cells, write_json
from simplevla.harness.feedback import action_feedback, frame_paths
from simplevla.harness.protocol import decision_metadata, update_goals
from simplevla.sft.data import reserved_task
from simplevla.sft.review_turns import annotate, sam_link, same_images


def read_turns(folder):
    return [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines() if line]


def backfill(folder, turns, result):
    """Add only receipts available at each decision; never transplant future assessments."""
    history, enriched = [], []
    hz = result.get("steps", 0) / result["simulated_s"] if result.get("simulated_s") else 20.0
    for index, original in enumerate(turns):
        turn = deepcopy(original)
        turn["context"]["recent_turns"] = deepcopy(history[-3:])
        before = turn["context"]["current_observation"]
        if turn.get("tool") in {"move_to", "vla"} and turn.get("arguments") is not None:
            after = (turns[index + 1]["context"]["current_observation"]
                     if index + 1 < len(turns) else result.get("final_observation", {}))
            if after.get("observation_id") != turn.get("result_observation_id"):
                raise ValueError(f"cannot align action endpoint on turn {turn['turn']}")
            turn["receipt"]["action_feedback"] = action_feedback(
                before, after, frame_paths(folder, before["observation_id"]),
                frame_paths(folder, after["observation_id"]), turn["receipt"], turn["arguments"], hz)
        history.append({
            "observation_id": before["observation_id"], "decision": turn.get("decision", "")[:2000],
            "tool": turn.get("tool"), "arguments": turn.get("arguments"),
            "receipt": deepcopy(turn.get("receipt", {})),
        })
        enriched.append(turn)
    return enriched


def review(folder, turns):
    notes, sam_queries, sam_candidates = [], {}, {}
    previous_vla = None
    for turn in turns:
        ctx, tool = turn["context"], turn.get("tool")
        before = ctx["current_observation"]["observation_id"]
        after = turn.get("result_observation_id", before)
        args, receipt = turn.get("arguments"), turn.get("receipt", {})
        note = {"turn": turn["turn"], "tool": tool, "before": before, "after": after,
                "label": "candidate", "visual_review": "pending", "flags": []}
        if receipt.get("executed") is False:
            note.update(label="mask", reason="missing_or_unexecuted_tool")
        elif args is None or receipt.get("status") in {"protocol_error", "tool_error", "planner_timeout"}:
            note.update(label="mask", reason="missing_or_unexecuted_tool")
        elif tool == "sam":
            key = (before, args.get("camera", "front"), tuple(sorted(args["targets"])))
            if key in sam_queries and sam_queries[key] == receipt.get("candidates", []):
                note.update(label="mask", reason="same_query_same_observation_same_result")
            elif not receipt.get("candidates"):
                note["flags"].append("unmatched_sam_check_next_adjustment")
            sam_queries[key] = receipt.get("candidates", [])
            sam_candidates[turn["turn"]] = receipt.get("candidates", [])
        elif tool in {"move_to", "vla"}:
            steps = receipt.get("steps", after - before)
            if steps == 0:
                note.update(label="mask", reason="unexecuted_action")
            elif receipt.get("status") in {"budget", "stalled", "step_limit"}:
                note["flags"].append("partial_execution_check_object_progress")
            if tool == "move_to":
                link = sam_link([args[k] for k in ("x", "y", "z")], sam_candidates, turn["turn"])
                if link:
                    note["sam_coordinate_match"] = link
                if steps and same_images(folder, before, after):
                    note["flags"].append("unchanged_images_check_motion")
            else:
                # Instruction equality alone is never a mask criterion. Changed words can also loop.
                if steps and same_images(folder, before, after):
                    feedback = receipt.get("action_feedback", {})
                    if (feedback.get("eef_displacement_m", float("inf")) <= 1e-5
                            and "gripper_delta" in feedback
                            and all(abs(v) <= 1e-5 for v in feedback["gripper_delta"])):
                        note.update(label="mask", reason="vla_no_observable_change")
                    else:
                        note["flags"].append("unchanged_images_check_robot_and_object_state")
                if previous_vla:
                    note["instruction_changed"] = args["instruction"].strip() != previous_vla["instruction"].strip()
                    note["previous_vla_turn"] = previous_vla["turn"]
                    note["flags"].append("check_target_state_and_progress_before_calling_retry")
                previous_vla = {"instruction": args["instruction"], "turn": turn["turn"]}
            note["action_feedback"] = receipt.get("action_feedback")
        if ctx.get("harness_version") == 3:
            meta, errors = decision_metadata(turn.get("decision", ""), ctx["assess_previous_action"])
            note.update(metadata=meta, decision_errors=errors)
            if meta["ignored_assessment_without_action"]:
                note["flags"].append("remove_redundant_assessment_after_sam")
        if "goal_state" in ctx:
            goals = deepcopy(ctx["goal_state"])
            error = update_goals(goals, turn.get("decision", ""), before)
            if error:
                note["goal_update_error"] = error
            if tool == "stop" and (not goals or any(g["status"] != "confirmed" for g in goals.values())):
                note["flags"].append("stop_goal_state_inconsistent")
        if not turn.get("decision", "").strip():
            note["flags"].append("empty_decision")
        notes.append(note)
    return notes


def prepare_legacy(source, out):
    out.mkdir(parents=True, exist_ok=True)
    episodes = [json.loads(s) for s in (source / "episodes.jsonl").read_text().splitlines()]
    selected = {(r["source"]["cell"], r["source"]["turn"]) for r in
                map(json.loads, (source / "train.jsonl").read_text().splitlines())}
    tallies, prior = Counter(), Counter()
    with (out / "backfilled_turns.jsonl.tmp").open("w") as data, (out / "turn_review.jsonl.tmp").open("w") as audit:
        for ep in episodes:
            folder = source / ep["episode_dir"]
            original = read_turns(folder)
            result_path = folder / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            turns = backfill(folder, original, result)
            notes = review(folder, turns)
            old_notes = {n["turn"]: n for n in annotate(folder, result)} if result else {}
            for turn, note in zip(turns, notes, strict=True):
                was_selected = (ep["cell"], turn["turn"]) in selected
                note["previously_supervised"] = was_selected
                old = old_notes.get(turn["turn"], {})
                if was_selected and old.get("label") in {"mask", "review"}:
                    note["legacy_rule_flag"] = {"label": old["label"], "reason": old["reason"]}
                    prior[old["label"]] += 1
                for image in turn["images"]:
                    image["path"] = str((folder / image["path"]).resolve())
                record = {"cell": ep["cell"], "init_sha256": ep["init_sha256"],
                          "original_episode_dir": str(folder), "target_harness_version": 3,
                          "source_harness_version": original[0]["context"].get(
                              "harness_version", 2 if "goal_state" in original[0]["context"] else 1),
                          "migration_status": "feedback_backfilled_pending_visual_review_and_context_rebuild",
                          "stop_repair_only": ep.get("original_dataset_source") == "stop_repair",
                          "turn": turn, "review": note}
                data.write(json.dumps(record, ensure_ascii=False) + "\n")
                tallies[note["label"]] += 1
            audit.write(json.dumps({"cell": ep["cell"], "annotations": notes}, ensure_ascii=False) + "\n")
    for name in ("backfilled_turns.jsonl", "turn_review.jsonl"):
        (out / (name + ".tmp")).replace(out / name)
    write_json(out / "summary.json", {
        "status": "feedback_backfilled_not_training_ready", "source": str(source),
        "episodes": len(episodes), "turns": sum(tallies.values()), "rule_labels": dict(tallies),
        "previously_supervised_legacy_flags": dict(prior),
        "next": "User selection, visual verification, causal decision/goal-state/history rebuild; then export.",
    })


def collection_review(root, cells):
    tasks, totals = {}, Counter()
    with (root / "candidate_episodes.jsonl.tmp").open("w") as index, (root / "turn_review.jsonl.tmp").open("w") as audit:
        for cell in cells:
            folder, result = latest_attempt(root / "qwen", cell)
            if not result.get("valid"):
                continue
            turns = read_turns(folder)
            notes = review(folder, turns)
            tally = tasks.setdefault((cell.suite, cell.task_id), Counter())
            tally["rollouts"] += 1
            eligible = not reserved_task(cell.benchmark, cell.suite, cell.task_id)
            strict = result.get("success_at_stop") is True
            for counts in (tally, totals):
                counts["strict_success"] += strict
                counts["eligible_strict_success"] += strict and eligible
                counts["ever_success_without_stop_success"] += bool(result.get("ever_success")) and not strict
            record = {"cell": cell.key, "init_sha256": cell.init_sha256,
                      "eligible_for_sft": eligible, "success_at_stop": strict,
                      "ever_success": result.get("ever_success"), "outcome": result.get("outcome"),
                      "turns": result["turns"], "tool_calls": result.get("tool_calls"),
                      "normal_turns": result.get("normal_turns", result["turns"]),
                      "final_step_check_enabled": result.get("final_step_check_enabled", False),
                      "final_step_check_turns": result.get("final_step_check_turns", 0),
                      "termination_mode": result.get("termination_mode", "prompted_step_check"
                          if result.get("final_step_check_enabled") else "hard_cutoff"),
                      "terminal_decision_turns": result.get("terminal_decision_turns", 0),
                      "terminal_decision_trigger": result.get("terminal_decision_trigger"),
                      "config_path": str(folder / "config.json"),
                      "elapsed_s": result.get("elapsed_s"), "episode_dir": str(folder),
                      "video": str(folder / "episode.mp4"),
                      "masked_turns": [n["turn"] for n in notes if n["label"] == "mask"],
                      "review_status": "awaiting_user_selection_and_visual_review"}
            index.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit.write(json.dumps({"cell": cell.key, "annotations": notes}, ensure_ascii=False) + "\n")
    for name in ("candidate_episodes.jsonl", "turn_review.jsonl"):
        (root / (name + ".tmp")).replace(root / name)
    write_json(root / "candidate_summary.json", {
        "status": "awaiting_user_selection", "totals": dict(totals),
        "by_task": [{"suite": s, "task_id": t, **c} for (s, t), c in sorted(tasks.items())],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare_legacy(args.source.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
