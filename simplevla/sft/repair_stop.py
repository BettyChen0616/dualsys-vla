"""Review successful decision frames and export corrected stop demonstrations."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from openai import OpenAI

from simplevla.eval.contract import Cell, latest_attempt, read_cells, write_json
from simplevla.harness.protocol import update_goals
from simplevla.sft.data import load_training_rows, reserved_task
from simplevla.sft.prepare_data import VALIDATION, samples


REVIEW_PROMPT = """Review a LIBERO manipulation task from actual planner images
and the actions and observations available at a single turn. Determine whether
the robot should stop now. Use clear evidence for every original task condition.
For a placement, check that the object is supported at the target and no longer
held. For a drawer, earlier visible placement can support the contents of a
now-closed drawer if subsequent actions were consistent. Check real object
identity in multi-object tasks. Gripper motion and a successful tool receipt
alone do not prove completion. Printed planner decisions may be mistaken.

Output a JSON object with verdict ("confirmed", "uncertain", or "incomplete"),
summary (one or two short sentences with visible evidence), and updates (a list
of objects with goal and evidence strings). Use exact existing goal names in
updates, or initialize concise goals if the context has none. Include only
confirmed goal updates. Evidence should say which attached observation
supports the condition. Use "uncertain" when the images and recent history
do not establish completion. Do not refer to a simulator flag, label, or future
observations. Reviewer observations, when present, identify details in the
actual images. Respect their view-specific limits. An object's relocation
establishes a change of position, not the precise grasp used. Express the
resulting decision in the planner's voice.
Do not output a tool call."""


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(path, rows):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def collect(run, validation):
    held_out = read_cells(validation)
    held_digests = {c.init_sha256 for c in held_out}
    held_keys = {(c.benchmark, c.suite, c.task_id, c.init_id) for c in held_out}
    decisions, terminals = [], []
    excluded = Counter()
    seen = set()
    for teacher in ("qwen", "sol"):
        for cell in read_cells(run / f"{teacher}.tsv"):
            episode, result = latest_attempt(run / teacher, cell)
            if not (result.get("valid") and result.get("ever_success")) or result.get("success_at_stop"):
                continue
            key = (cell.benchmark, cell.suite, cell.task_id, cell.init_id)
            held = cell.init_id in range(40, 44) or key in held_keys or reserved_task(*key[:3])
            if held or cell.init_sha256 in held_digests:
                excluded["held_out"] += 1
                continue
            if not cell.init_sha256 or cell.init_sha256 != result.get("init_state_sha256"):
                raise ValueError(f"initial-state digest mismatch for {cell.key}")
            if cell.init_sha256 in seen:
                excluded["duplicate_init"] += 1
                continue
            seen.add(cell.init_sha256)
            original = read_rows(episode / "trajectory.jsonl")
            success_steps = {result.get("first_success_step"), result.get("last_success_step")}
            if result.get("success_at_end"):
                success_steps.add(result["steps"])
            source = {
                "id": f"{teacher}/{cell.key}",
                "cell": vars(cell),
                "original_episode_dir": str(episode),
                "original_outcome": result["outcome"],
                "original_reason": result["reason"],
                "first_success_step": result["first_success_step"],
                "last_success_step": result["last_success_step"],
            }
            for index, turn in enumerate(original):
                observation = turn["context"]["current_observation"]["observation_id"]
                images = [
                    {"label": image["label"], "path": str(episode / image["path"])}
                    for image in turn["images"]
                ]
                expected = {f"observation {observation} {camera}" for camera in ("front", "wrist")}
                if observation in success_steps and expected <= {image["label"] for image in images
                                                                 if Path(image["path"]).is_file()}:
                    decisions.append({
                        "source": source, "observation_id": observation, "turn_index": index,
                        "context": turn["context"], "images": images,
                    })
                    break
            else:
                final_images = result.get("final_images", {})
                if result.get("success_at_end") and all(
                    camera in final_images and (episode / final_images[camera]).is_file()
                    for camera in ("front", "wrist")
                ):
                    terminals.append({
                        "task": result["task_language"], "target": "native_task_complete",
                        "label": True, "observation": result["final_observation"],
                        "images": [{"label": f"terminal {camera}", "path": str(episode / rel)}
                                   for camera, rel in final_images.items()],
                        "source": source,
                    })
                else:
                    excluded["no_verified_observation"] += 1
    return decisions, terminals, excluded


def review(client, model, candidate, visible_notes=None):
    context = {"planner_context": candidate["context"]}
    if visible_notes:
        context["reviewer_observations"] = visible_notes
    content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False)}]
    for picture in candidate["images"]:
        encoded = base64.b64encode(Path(picture["path"]).read_bytes()).decode("ascii")
        content.extend((
            {"type": "text", "text": picture["label"]},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
        ))
    answer = client.chat.completions.create(
        model=model, temperature=0, max_tokens=768, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": REVIEW_PROMPT}, {"role": "user", "content": content}],
    ).choices[0].message.content
    row = json.loads(answer)
    if row.get("verdict") not in {"confirmed", "uncertain", "incomplete"} or not isinstance(
        row.get("summary"), str
    ) or not isinstance(row.get("updates"), list):
        raise ValueError(f"malformed review for {candidate['source']['id']}")
    return row


def compose_stop(candidate, review_row):
    if review_row["verdict"] != "confirmed":
        raise ValueError("confirmed visual evidence is required")
    context = candidate["context"]
    summary = " ".join(review_row["summary"].split())
    if not summary:
        raise ValueError("missing visible evidence")
    updates = []
    for item in review_row["updates"]:
        evidence = " ".join(item["evidence"].split())
        updates.append({"goal": item["goal"], "status": "confirmed", "evidence": evidence[:160]})
    prefix = "Progress: completed. " if context["assess_previous_action"] else ""
    decision = f"{prefix}{summary}"
    if updates:
        decision += "\nGoal updates: " + json.dumps(updates, ensure_ascii=False)
    goals = dict(context["goal_state"])
    if feedback := update_goals(goals, decision, candidate["observation_id"]):
        raise ValueError(feedback)
    if not goals or any(row["status"] != "confirmed" for row in goals.values()):
        raise ValueError("some recorded goals remain unconfirmed")
    return decision


def export_stop(out, candidate, review_row, decision):
    source = candidate["source"]
    cell = Cell(**source["cell"])
    episode = Path(source["original_episode_dir"])
    raw = read_rows(episode / "trajectory.jsonl")
    turns = raw[:candidate["turn_index"]]
    stop = raw[candidate["turn_index"]]
    turns.append({
        "turn": stop["turn"], "context": stop["context"], "images": stop["images"],
        "decision": decision, "tool": "stop",
        "raw_arguments": "{}", "arguments": {}, "receipt": {"status": "stopped", "synthetic": True},
        "result_observation_id": candidate["observation_id"],
    })
    folder = out / "trajectories" / source["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for image in {x["path"] for row in turns for x in row["images"]}:
        relative = Path(image)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid frame path: {image}")
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(episode / relative, folder / relative)
    write_rows(folder / "trajectory.jsonl", turns)
    rows = samples(folder, cell, cell.init_sha256)
    target = rows[-1]
    target["source"].update(
        synthetic_stop=True, original_episode_dir=str(episode),
        stop_observation_id=candidate["observation_id"],
    )
    write_json(folder / "repair.json", {
        **source, "stop_observation_id": candidate["observation_id"], "stop_turn": stop["turn"],
        "review": review_row, "label": "synthesized_stop_from_native_success_observation",
    })
    return target, len(turns) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--planner-url", default="http://127.0.0.1:18030/v1")
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--selection", type=Path, help="export only candidates approved in this review JSON")
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    candidates, terminals, excluded = collect(run, args.validation)
    write_rows(out / "candidates.jsonl", candidates)
    write_rows(out / "terminal_success.jsonl", terminals)
    report = {
        "decision_candidates": len(candidates), "terminal_completion_examples": len(terminals),
        "excluded": excluded, "review_model": args.model,
    }
    client = OpenAI(base_url=args.planner_url, api_key="EMPTY", timeout=180, max_retries=1)
    if not args.selection:
        with ThreadPoolExecutor(max_workers=4) as pool:
            reviews = list(pool.map(lambda c: review(client, args.model, c), candidates))
        write_rows(out / "qwen_reviews.jsonl",
                   [{"id": c["source"]["id"], **r} for c, r in zip(candidates, reviews, strict=True)])
        report["qwen_verdicts"] = Counter(r["verdict"] for r in reviews)
    else:
        selected = json.loads(args.selection.read_text(encoding="utf-8"))["approved"]
        candidates_by_id = {c["source"]["id"]: c for c in candidates}
        rows = []
        exported = []
        disagreements = []
        prefix_turns = 0
        for item in selected:
            candidate = candidates_by_id[item["id"]]
            result = review(client, args.model, candidate, item["visible_evidence"])
            try:
                decision = compose_stop(candidate, result)
            except (ValueError, KeyError, TypeError) as exc:
                disagreements.append({"id": item["id"], "error": str(exc), "review": result})
                continue
            target, prefix_count = export_stop(out, candidate, result, decision)
            rows.append(target)
            prefix_turns += prefix_count
            exported.append({"id": item["id"], **result})
        write_rows(out / "accepted_reviews.jsonl", exported)
        write_rows(out / "rewrite_disagreements.jsonl", disagreements)
        write_rows(out / "train.jsonl", rows)
        if rows and len(load_training_rows(out / "train.jsonl", args.validation)) != len(rows):
            raise ValueError("SFT row validation changed the sample count")
        report.update(
            accepted_episodes=len(exported), training_turns=len(rows),
            preserved_prefix_turns=prefix_turns,
            disagreements=len(disagreements),
            accepted_by_suite=Counter(candidates_by_id[r["id"]]["source"]["cell"]["suite"]
                                     for r in exported),
        )
        if (out / "qwen_reviews.jsonl").is_file():
            report["qwen_verdicts_before_visual_review"] = Counter(
                row["verdict"] for row in read_rows(out / "qwen_reviews.jsonl")
            )
    write_json(out / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
