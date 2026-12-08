"""Validate all PRO task/state dimensions on CPU without occupying training GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys


def one(bank, suite, task_id):
    sys.path.insert(0, str(bank / "packages"))
    from robots.libero.env_server import build_env_cfg
    from simplevla.harness.runtime import configure_assets
    from importlib import import_module
    import numpy as np
    with ExitStack() as resources:
        package = configure_assets("libero-pro", None, resources)
        benchmark = import_module(package + ".benchmark").get_benchmark(suite)()
        task = benchmark.get_task(task_id)
        core = import_module(package)
        bddl = Path(core.get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        wrapper = import_module(package + ".envs.env_wrapper")
        args = dict(build_env_cfg(task_suite_name=suite).init_params)
        args.update(use_camera_obs=False, has_offscreen_renderer=False, has_renderer=False)
        env = wrapper.ControlEnv(bddl_file_name=str(bddl), **args)
        resources.callback(env.close)
        env.seed(11)
        env.reset()
        shape = env.sim.get_state().flatten().shape
        for seed in range(1, 50):
            state = np.load(bank / "states" / suite / f"t{task_id:03d}_s{seed:02d}.npy")
            if state.shape != shape or not np.isfinite(state).all():
                raise ValueError(f"state mismatch: {suite}/{task_id}/{seed}: {state.shape} != {shape}")
        state = np.load(bank / "states" / suite / f"t{task_id:03d}_s11.npy")
        obs = env.set_init_state(state)
        gripper = float(1 - 2 * np.clip(obs["robot0_gripper_qpos"][0] / 0.04, 0, 1))
        for _ in range(5):
            env.step([0.0] * 6 + [gripper])
        print(json.dumps(dict(suite=suite, task_id=task_id, state_shape=shape,
                              starts_validated=49, settled_seed=11, initially_successful=bool(env.check_success()))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", required=True, type=Path)
    p.add_argument("--suite")
    p.add_argument("--task", type=int)
    a = p.parse_args()
    if a.suite:
        one(a.bank, a.suite, a.task)
        return
    logs = a.bank / "physics-checks"
    logs.mkdir(exist_ok=True)
    tasks = json.loads((a.bank / "tasks.json").read_text())
    def check(row):
        path = logs / f'{row["suite"]}-t{row["task_id"]:03d}.log'
        cmd = [sys.executable, "-m", "simplevla.sft.pro_physics_check", "--bank", str(a.bank),
               "--suite", row["suite"], "--task", str(row["task_id"])]
        with path.open("w") as out:
            try:
                result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, timeout=90,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                             "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
                return dict(suite=row["suite"], task_id=row["task_id"], passed=result.returncode == 0, log=str(path))
            except subprocess.TimeoutExpired:
                return dict(suite=row["suite"], task_id=row["task_id"], passed=False, log=str(path), error="timeout")
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(check, tasks):
            results.append(row)
            if len(results) % 16 == 0:
                print(f'validated {len(results)}/160 tasks; failures={sum(not r["passed"] for r in results)}', flush=True)
    report = dict(passed=all(r["passed"] for r in results), tasks=len(results), results=results)
    from simplevla.eval.contract import write_json
    write_json(a.bank / "physics-validation.json", report)
    if not report["passed"]:
        raise SystemExit("Some PRO tasks failed physics validation")


if __name__ == "__main__":
    main()
