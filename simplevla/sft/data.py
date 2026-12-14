"""Render and mask the exact Qwen3.5 multimodal tool-call prompt."""

import json
from pathlib import Path
import re

from simplevla.eval.contract import read_cells
from simplevla.harness.protocol import parse_call, system_prompt, tool_schemas


def reserved_task(benchmark, suite, task):
    return benchmark == "libero" and suite == "libero_90" and (
        0 <= task <= 5 or 55 <= task <= 64 or 86 <= task <= 89
    )


def load_training_rows(path, validation, *, allow_legacy_task_holdout=False):
    cells = read_cells(validation)
    val_hashes = {cell.init_sha256 for cell in cells}
    if len(cells) != 160 or len(val_hashes) != 160 or any(
        cell.benchmark != "libero" or not cell.init_sha256 for cell in cells
    ):
        raise ValueError("epoch evaluation requires 160 unique LIBERO initial-state hashes")
    val_keys = {(cell.benchmark, cell.suite, cell.task_id, cell.init_id) for cell in cells}
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            digest = row["source"]["init_sha256"]
            match = re.fullmatch(r"(libero|libero-pro)/(libero_[a-z0-9_]+)/t(\d+)_i(\d+)_s\d+",
                                 row["source"]["cell"])
            if not match or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("source must identify the task and its state hash")
            benchmark, suite, task, init = match.groups()
            key = (benchmark, suite, int(task), int(init))
            if (reserved_task(*key[:3]) and not allow_legacy_task_holdout) or digest in val_hashes or key in val_keys:
                raise ValueError("validation/test initial state in SFT data")
            parse_call(row["tool"], json.dumps(row["arguments"], ensure_ascii=False))
            if not isinstance(row["context"], dict) or not isinstance(row["decision"], str):
                raise ValueError("invalid planner context or decision")
            if not 1 <= len(row["images"]) <= 6 or not all(
                isinstance(image["label"], str) and Path(image["path"]).is_absolute()
                and Path(image["path"]).is_file() for image in row["images"]
            ):
                raise ValueError("all planner frames must exist and have absolute paths")
            rows.append(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError("SFT dataset is empty")
    return rows


def render_pair(processor, row):
    parts = [{"type": "text", "text": json.dumps(row["context"], ensure_ascii=False)}]
    for image in row["images"]:
        parts += [{"type": "text", "text": image["label"]}, {"type": "image"}]
    version = row.get("harness_version", row["context"].get(
        "harness_version", 2 if "goal_state" in row["context"] else 1))
    messages = [{"role": "system", "content": system_prompt(version)}, {"role": "user", "content": parts}]
    tools = tool_schemas(version)
    prompt = processor.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    answer = {
        "role": "assistant", "content": row["decision"],
        "tool_calls": [{"type": "function", "function": {
            "name": row["tool"], "arguments": row["arguments"],
        }}],
    }
    full = processor.apply_chat_template(
        [*messages, answer], tools=tools, tokenize=False, add_generation_prompt=False,
        enable_thinking=False,
    )
    if not full.startswith(prompt):
        raise ValueError("Qwen3.5 train–inference chat template prefix differs")
    return prompt, full


class Collator:
    def __init__(self, processor, cutoff_len):
        self.processor = processor
        self.cutoff_len = cutoff_len
        processor.tokenizer.padding_side = "right"

    def __call__(self, rows):
        from PIL import Image

        pairs = [render_pair(self.processor, row) for row in rows]
        images = []
        for row in rows:
            for item in row["images"]:
                with Image.open(item["path"]) as image:
                    images.append(image.convert("RGB"))
        prompts, full = zip(*pairs)
        features = self.processor(text=list(full), images=images, padding=True, return_tensors="pt",
                                  add_special_tokens=False)
        prefixes = self.processor(text=list(prompts), images=images, padding=True, return_tensors="pt",
                                  add_special_tokens=False)
        if features["input_ids"].shape[1] > self.cutoff_len:
            raise ValueError(f"example exceeds cutoff {self.cutoff_len}; there is no target truncation")
        labels = features["input_ids"].clone()
        labels.masked_fill_(features["attention_mask"] == 0, -100)
        prefix_lengths = prefixes["attention_mask"].sum(dim=1).tolist()
        for index, length in enumerate(prefix_lengths):
            if not prefixes["input_ids"][index, :length].equal(features["input_ids"][index, :length]):
                raise ValueError("encoded prefix differs at the assistant boundary")
            labels[index, :length] = -100
        # The last prompt token predicts the first answer token after the causal shift.
        first_prediction = min(prefix_lengths) - 1
        features["labels"] = labels[:, first_prediction:].contiguous()
        features["logits_to_keep"] = labels.shape[1] - first_prediction
        return dict(features)
