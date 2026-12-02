"""Flag rollout turns for SFT while keeping the raw decisions and observations."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from math import dist
import re

from simplevla.eval.contract import latest_attempt, write_json
from simplevla.sft.data import reserved_task
from simplevla.sft.prepare_data import samples


PROGRESS = re.compile(r"(?mi)^\s*Progress:\s*(completed|incomplete|uncertain)\b[^\n]*")


def observation(turn):
    return turn["context"]["current_observation"]


def same_images(folder, before, after):
    if before == after:
        return True
    return all(
        (left := folder / "frames" / f"{before:05d}_{camera}.jpg").is_file()
        and (right := folder / "frames" / f"{after:05d}_{camera}.jpg").is_file()
        and left.read_bytes() == right.read_bytes()
        for camera in ("front", "wrist")
    )


def sam_link(xyz, earlier, turn_id):
    matches = [
        (dist(xyz[:2], candidate["xyz_m"][:2]), sam_id, candidate)
        for sam_id, candidates in earlier.items() if 0 < turn_id - sam_id <= 3
        for candidate in candidates
        if abs(xyz[2] - candidate["xyz_m"][2]) <= 0.25
    ]
    if matches:
        xy_offset, sam_id, candidate = min(matches, key=lambda item: (item[0], -item[1]))
        if xy_offset <= 0.02:
            return {"sam_turn": sam_id, "target_xyz_m": list(xyz), "candidate": candidate,
                    "xy_offset_m": round(xy_offset, 4)}
    return None


def annotate(folder, result):
    with (folder / "trajectory.jsonl").open() as source:
        turns = [json.loads(line) for line in source if line.strip()]
    notes, useful_sam = [], {}
    seen_sam, vla_instructions = set(), set()
    for index, turn in enumerate(turns):
        turn_id, tool = turn["turn"], turn.get("tool")
        before = observation(turn)
        after_id = turn.get("result_observation_id", before["observation_id"])
        following = turns[index + 1] if index + 1 < len(turns) else None
        after = observation(following) if following else result["final_observation"]
        if after["observation_id"] != after_id:
            after = {}
        progress = PROGRESS.search(following.get("decision", "")) if following and after else None
        receipt = turn.get("receipt", {})
        args = turn.get("arguments")
        note = {"turn": turn_id, "tool": tool, "before": before["observation_id"],
                "after": after_id, "label": "keep"}
        if tool in {"move_to", "vla"} and progress:
            note["next_observation_assessment"] = progress.group().strip()
            note["planner_progress"] = progress[1].lower()
        reason = None
        if args is None or receipt.get("status") in {"budget", "tool_error", "planner_timeout"} and (
            receipt.get("steps", 0) == 0
        ):
            reason = "missing_or_unexecuted_tool"
        elif tool == "sam":
            key = (before["observation_id"], args["camera"], tuple(sorted(args["targets"])))
            if key in seen_sam or receipt.get("cache_hit"):
                reason = "repeated_sam"
            else:
                useful_sam[turn_id] = receipt.get("candidates", [])
            seen_sam.add(key)
        elif tool == "move_to":
            xyz = [args[axis] for axis in ("x", "y", "z")]
            moved_toward_target = (
                dist(before["eef_xyz_m"], xyz) - receipt.get("remaining_m", float("inf")) >= 0.01
            )
            if (receipt.get("repeated_rejection") or receipt["steps"] == 0
                    or receipt["status"] == "stalled" and not moved_toward_target):
                reason = "ineffective_move"
            elif receipt["status"] == "reached" and (link := sam_link(xyz, useful_sam, turn_id)):
                note["sam_coordinate_match"] = link
        elif tool == "vla":
            instruction = " ".join(re.findall(r"\w+", args["instruction"].casefold()))
            if receipt["steps"] == 0:
                reason = "zero_step_vla"
            elif instruction in vla_instructions:
                if same_images(folder, before["observation_id"], after_id):
                    reason = "vla_retry_unchanged_images"
                elif not progress or progress[1].lower() != "completed":
                    # A moving arm does not establish that the manipulated object made progress.
                    note.update(label="review", reason="vla_retry_progress_needs_visual_check")
            vla_instructions.add(instruction)
        elif tool == "stop":
            note["stop_decision"] = turn.get("decision", "")
        if reason:
            note.update(label="mask", reason=reason)
        notes.append(note)
    return notes


def write_review(qwen, cells, existing, existing_train, out):
    task_counts = defaultdict(Counter)
    suites = defaultdict(Counter)
    for row in existing:
        task_counts[row["suite"], row["task_id"]]["existing_independent_successes"] += 1
        suites[row["suite"]]["existing_independent_successes"] += 1
    with existing_train.open() as source:
        for line in source:
            if line.strip():
                suite = json.loads(line)["source"]["cell"].split("/")[1]
                suites[suite]["existing_supervised_turns"] += 1

    review = out / "turn_review.jsonl"
    candidates = out / "candidate_turns.jsonl"
    review_tmp, candidate_tmp = [path.with_suffix(".tmp") for path in (review, candidates)]
    with ExitStack() as stack:
        reviews = stack.enter_context(review_tmp.open("w", encoding="utf-8"))
        train = stack.enter_context(candidate_tmp.open("w", encoding="utf-8"))
        for cell in cells:
            task = task_counts[cell.suite, cell.task_id]
            suite = suites[cell.suite]
            task["rollouts"] += 1
            suite["rollouts"] += 1
            folder, result = latest_attempt(qwen, cell)
            if result.get("success_at_stop") is not True or result.get("valid") is not True:
                continue
            suite["new_strict_successes"] += 1
            task["new_strict_successes"] += 1
            eligible = not reserved_task(cell.benchmark, cell.suite, cell.task_id)
            record = {
                "cell": cell.key, "init_sha256": cell.init_sha256, "eligible_for_sft": eligible,
                "episode_dir": str(folder), "turns": result["turns"],
                "final_images": result.get("final_images"), "video": result.get("video"),
            }
            try:
                if result.get("init_state_sha256") != cell.init_sha256:
                    raise ValueError("initial-state digest disagrees with manifest")
                notes = annotate(folder, result)
                record["annotations"] = notes
                action_notes = [note for note in notes if note["tool"] in {"move_to", "vla"}]
                record["planner_reported_progress_turns"] = [
                    note["turn"] for note in action_notes if note.get("planner_progress") == "completed"
                ]
                record["possible_recovery_pairs"] = [
                    [first["turn"], second["turn"]]
                    for first, second in zip(action_notes, action_notes[1:])
                    if (first.get("planner_progress") == "incomplete" or first["label"] == "mask")
                    and second.get("planner_progress") == "completed" and second["label"] == "keep"
                ]
                if eligible:
                    excluded = {note["turn"] for note in notes if note["label"] != "keep"}
                    rows = samples(folder.resolve(), cell, cell.init_sha256, excluded_turns=excluded)
                    for row in rows:
                        train.write(json.dumps(row, ensure_ascii=False) + "\n")
                    for tally in (suite, task):
                        tally["candidate_independent_successes"] += 1
                        tally["candidate_supervised_turns"] += len(rows)
                        tally["masked_turns"] += sum(note["label"] == "mask" for note in notes)
                        tally["turns_pending_visual_review"] += sum(note["label"] == "review" for note in notes)
                        tally["sam_coordinate_matches"] += sum("sam_coordinate_match" in note for note in notes)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                record["review_error"] = str(exc)
                suite["review_errors"] += 1
            reviews.write(json.dumps(record, ensure_ascii=False) + "\n")
    review_tmp.replace(review)
    candidate_tmp.replace(candidates)
    total_turns = sum(count["existing_supervised_turns"] + count["candidate_supervised_turns"]
                      for count in suites.values())
    for count in suites.values():
        count["combined_supervised_turns"] = (count["existing_supervised_turns"]
                                              + count["candidate_supervised_turns"])
        count["combined_supervised_turn_share"] = (
            round(count["combined_supervised_turns"] / total_turns, 4) if total_turns else 0
        )
    write_json(out / "candidate_summary.json", {
        "review_status": "candidates_for_manual_selection",
        "by_suite": dict(sorted(suites.items())),
        "by_task": [
            {"suite": suite, "task_id": task, **count}
            for (suite, task), count in sorted(task_counts.items())
        ],
    })
