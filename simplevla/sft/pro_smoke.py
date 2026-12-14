"""Real PRO camera / tool / video checks, isolated from training attempts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tools", action="store_true")
    p.add_argument("--sam-url", default="http://127.0.0.1:19614")
    p.add_argument("--openpi-port", type=int, default=19621)
    a = p.parse_args()
    from simplevla.sft.pro_episode import install_scene_guard
    install_scene_guard(a.bank)
    from simplevla.harness_v4.rollout import parse_args
    from simplevla.harness_v4.runtime import Runtime
    from simplevla.harness.video import EpisodeVideo
    from simplevla.eval.contract import read_cells, write_json
    cell = read_cells(a.bank / "collect-seeds11-49.tsv")[0]
    args = parse_args(["--benchmark", "libero-pro", "--suite", cell.suite, "--task", str(cell.task_id),
                       "--seed", str(cell.seed), "--init-id", str(cell.init_id), "--init-sha256", cell.init_sha256,
                       "--initial-state-bank", str(a.bank), "--sam-url", a.sam_url,
                       "--openpi-port", str(a.openpi_port), "--out", str(a.out)])
    a.out.mkdir(parents=True, exist_ok=True)
    report = dict(cell=cell.key, training_candidate=False, receipts={})
    with ExitStack() as resources:
        runtime = Runtime(args, resources, a.out)
        report["observation"] = runtime.observe()
        report["instruction"] = runtime.task
        if a.tools:
            video = EpisodeVideo(a.out / "episode.mp4", runtime.hz, runtime.raw)
            resources.callback(video.close)
            runtime.record_frame = video.append
            video.append(runtime.raw)
            for camera in ("front", "wrist"):
                receipt = runtime.execute(dict(tool="sam", arguments=dict(targets=["black bowl"], camera=camera)))
                report["receipts"]["sam_" + camera] = receipt
                if receipt["status"] != "completed":
                    raise RuntimeError(f"SAM transport/depth failed: {receipt}")
            x, y, z = runtime._position()
            report["receipts"]["move_to"] = runtime.execute(dict(tool="move_to", arguments=dict(
                x=float(x), y=float(y), z=float(z + .02), gripper="keep")))
            if report["receipts"]["move_to"]["data"]["steps"] <= 0:
                raise RuntimeError("Movement smoke did not advance simulation")
            report["receipts"]["vla"] = runtime.execute(dict(tool="vla", arguments=dict(
                instruction="pick up the black bowl", duration_s=.5)))
            if report["receipts"]["vla"]["data"]["steps"] != 10:
                raise RuntimeError("VLA smoke did not execute ten control steps")
            report["receipts"]["stop"] = runtime.execute(dict(tool="stop", arguments={}))
            runtime.observe()
    report["passed"] = True
    write_json(a.out / "smoke.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
