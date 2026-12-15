"""One isolated stochastic H1 episode. Environment RNG and policy RNG are separate."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time
from types import SimpleNamespace

from simplevla.eval.contract import write_json
from simplevla.harness_v4.agent import Agent
from simplevla.harness_v4.runtime import Runtime
from simplevla.harness_v4.protocol import system_prompt, tool_schemas
from simplevla.rl.planner import SamplingPlanner


def control_step_limit(suite, config):
    long_task = suite in {"libero_10", "libero_90"} or suite.startswith("libero_10_")
    return config["long_max_steps"] if long_task else config["max_steps"]


def run(job, config, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    frames = out / "frames"
    frames.mkdir()
    c = job["cell"]
    bank = config.get("initial_state_bank")
    if c["benchmark"] == "libero-pro":
        if not bank:
            raise ValueError("PRO screening requires a frozen initial-state bank")
        from simplevla.sft.pro_episode import install_scene_guard
        install_scene_guard(Path(bank))
    args = SimpleNamespace(benchmark=c["benchmark"], suite=c["suite"], task=c["task_id"],
        init_id=c["init_id"], seed=c["seed"], init_sha256=c["init_sha256"], assets_dir=None,
        initial_state_bank=bank, max_steps=control_step_limit(c["suite"], config),
        max_turns=config["max_turns"], episode_seconds=config["episode_seconds"], planner_timeout=120,
        sam_url=config["sam_url"], vla_backend="openpi", openpi_host="127.0.0.1",
        openpi_port=config["pi_port"], rpent_vla_url="", harness_version=4,
        behavior_profile="h1", external_limits=False, out=out)
    write_json(out / "config.json", {**config, "job": job, "protocol_version": 1})
    (out / "system.txt").write_text(system_prompt("h1"))
    write_json(out / "tools.json", tool_schemas(1))
    started, agent = time.monotonic(), None
    try:
        with ExitStack() as resources:
            trace = resources.enter_context(gzip.open(out / "trajectory.jsonl.gz", "wt"))
            audit = resources.enter_context(gzip.open(out / "audit.jsonl.gz", "wt"))
            def emit(stream, value):
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            runtime = Runtime(args, resources, frames)
            runtime.record_audit = lambda value: emit(audit, value)
            planner = SamplingPlanner(config["model"], config["planner_url"],
                {"temperature": config["temperature"], "sample_seed": job["sample_seed"],
                 "policy_version": config["policy_version"]}, out, resources)
            agent = Agent(planner, runtime, args, lambda value: emit(trace, value), lambda value: emit(audit, value))
            result = agent.run()
            result["init_state_sha256"] = runtime.init_sha256
    except Exception as exc:
        result = {"valid": False, "success_at_stop": False, "reason": "infra_error", "error": repr(exc)}
    result.update(group_id=job["group_id"], sample_index=job["sample_index"],
                  sample_seed=job["sample_seed"], environment_seed=c["seed"],
                  policy_version=config["policy_version"], worker_wall_s=round(time.monotonic()-started, 3))
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)
    return 0 if result["valid"] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    return run(json.loads(a.job.read_text()), json.loads(a.config.read_text()), a.out)


if __name__ == "__main__":
    raise SystemExit(main())
