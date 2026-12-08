"""Continue an immutable checkpoint while changing only orchestration settings."""
import hashlib
import json
from pathlib import Path
from omegaconf import OmegaConf
from ..configuration import STORAGE, WORK, validate
from ..contracts import digest, write_json

DEFAULT_PARENT = "qwen35-fa2-32x8-six-step-20261207"
DEFAULT_RUN = "qwen35-fa2-32x8-step6-to30-20261207"


def build(run_id=DEFAULT_RUN, parent=DEFAULT_PARENT):
    if any("/" in value or value in (".", "..") for value in (run_id, parent)):
        raise ValueError("Invalid run identity")
    source = STORAGE / "runs" / parent
    data = json.loads((source / "resolved_config.json").read_text())
    c = OmegaConf.create(data)
    c.trainer.total_training_steps = 30
    c.trainer.total_epochs = max(2, c.trainer.total_epochs)
    c.trainer.save_freq = 10
    c.trainer.default_local_dir = str(WORK / "ckpt/rl-verl" / run_id)
    c.trainer.experiment_name = run_id
    c.simplevla.run_id = run_id
    c.simplevla.run_dir = str(STORAGE / "runs" / run_id)
    c.simplevla.min_free_gib = 10
    c.simplevla.project_budget_bytes = 300_000_000_000
    c.simplevla.checkpoint_estimated_bytes = 51 * 2**30
    c.simplevla.inference_estimated_bytes = 9 * 2**30
    c.simplevla.parent_run = parent
    c.simplevla.resume_from_checkpoint = str(WORK / "ckpt/rl-verl" / parent / "global_step_6")
    c.simplevla.evaluation_steps = [10, 20, 30]
    c.simplevla.checkpoint_policy = "evaluation_boundaries"
    c.simplevla.evaluation_ports = [19500, 19514, 19521]
    validate(c)
    validate_config(c)
    return c


def validate_config(c):
    parent = json.loads((STORAGE / "runs" / c.simplevla.parent_run / "resolved_config.json").read_text())
    current = OmegaConf.to_container(c, resolve=True)
    # TaskRunner resolves these runtime values; the constant LR has no horizon dependence.
    for data in (parent, current):
        for role in (data["actor_rollout_ref"]["actor"], data["critic"]):
            role["optim"]["total_training_steps"] = -1
        data["reward"]["reward_model"]["n_gpus_per_node"] = 4
        data["reward"]["reward_model"]["nnodes"] = 1
    for key in ("actor_rollout_ref", "algorithm", "data", "critic", "reward"):
        if current[key] != parent[key]:
            raise RuntimeError(f"Continuation changes the accepted numerical/data contract: {key}")
    optim = current["actor_rollout_ref"]["actor"]["optim"]
    assert optim["lr_scheduler_type"] == "constant" and optim["lr_warmup_steps"] == 0
    assert c.trainer.total_training_steps == 30 and c.trainer.save_freq == 10
    assert list(c.simplevla.evaluation_steps) == [10, 20, 30]
    assert list(c.simplevla.gpus) == [0, 1, 2, 3]
    assert c.simplevla.project_budget_bytes <= 300_000_000_000


def validate_parent(c):
    folder = Path(c.simplevla.resume_from_checkpoint)
    run = STORAGE / "runs" / c.simplevla.parent_run
    commit = json.loads((folder / "commit.json").read_text())
    gates = json.loads((run / "acceptance/gates.json").read_text())
    if commit["outer_step"] != 6 or commit["optimizer_steps"] != 61 or commit["world_size"] != 4:
        raise RuntimeError("Unexpected source checkpoint counters/topology")
    if commit["source_fingerprint"] != gates["source_fingerprint"]:
        raise RuntimeError("Parent checkpoint differs from the accepted training source")
    runtime = json.loads((run / "resolved_config.json").read_text())
    runtime["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] = 6
    runtime["critic"]["optim"]["total_training_steps"] = 6
    runtime["reward"]["reward_model"]["n_gpus_per_node"] = 4
    runtime["reward"]["reward_model"]["nnodes"] = 1
    fingerprint = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
    if commit["config_fingerprint"] != fingerprint:
        raise RuntimeError("Parent checkpoint configuration mismatch")
    for item in commit["files"]:
        if (folder / item["path"]).stat().st_size != item["bytes"]:
            raise RuntimeError(f"Truncated parent checkpoint: {item['path']}")
    for name in ("data.pt", "driver_rng.pt", "metrics.json"):
        if not (folder / name).is_file():
            raise RuntimeError(f"Missing continuation state: {name}")
    return dict(checkpoint=str(folder), outer_step=6, optimizer_steps=61,
                commit_sha256=digest(folder / "commit.json"),
                data_sha256=digest(folder / "data.pt"),
                driver_rng_sha256=digest(folder / "driver_rng.pt"),
                parent_source_fingerprint=commit["source_fingerprint"],
                parent_config_fingerprint=commit["config_fingerprint"])
