"""LIBERO/PRO simulation, RPent SAM geometry, and policy adapters."""

import base64
import hashlib
from contextlib import ExitStack
from importlib import import_module
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image


CAMERAS = {"front": "agentview", "wrist": "robot0_eye_in_hand"}
GRIPPER = {"open": -1.0, "close": 1.0}
CHUNK = 5


def configure_assets(benchmark, override, resources):
    package = "libero" if benchmark == "libero" else "liberopro"
    spec = find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"RPent's {package} package is not installed")
    installed = Path(next(iter(spec.submodule_search_locations))).resolve()
    root = installed / package
    default = root / "assets"
    repo = Path(__file__).resolve().parents[2]
    local = (
        repo / "code/LIBERO/libero/libero/assets" if benchmark == "libero"
        else repo / "LIBERO-PRO/liberopro/liberopro/assets"
    )
    assets = override or (default if default.is_dir() else local)
    if not assets.is_dir():
        raise FileNotFoundError(f"LIBERO assets not found: {assets}. Supply --assets-dir.")
    config = Path(resources.enter_context(TemporaryDirectory(prefix="simplevla-libero-")))
    if default.resolve() != assets.resolve():
        # LIBERO's scene and object loaders resolve assets relative to the
        # source file, so use a private package overlay for external assets.
        outer = config / package
        overlay = outer / package
        overlay.mkdir(parents=True)
        shutil.copyfile(installed / "__init__.py", outer / "__init__.py")
        shutil.copyfile(root / "__init__.py", overlay / "__init__.py")
        shutil.copytree(root / "envs", overlay / "envs", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("benchmark", "utils", "bddl_files", "init_files"):
            (overlay / name).symlink_to(root / name, target_is_directory=True)
        (overlay / "assets").symlink_to(assets.resolve(), target_is_directory=True)
        root = overlay
        sys.path.insert(0, str(config))
        resources.callback(sys.path.remove, str(config))
    (config / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(root),
        "assets": str(assets.resolve()),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(root.parent / "datasets"),
    }), encoding="utf-8")
    previous = os.getenv("LIBERO_CONFIG_PATH")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    if previous is None:
        resources.callback(os.environ.pop, "LIBERO_CONFIG_PATH", None)
    else:
        resources.callback(os.environ.__setitem__, "LIBERO_CONFIG_PATH", previous)
    return f"{package}.{package}"


class BudgetExpired(Exception):
    """The episode reached its wall-clock or control-step limit."""


def policy_inputs(raw):
    from robosuite.utils.transform_utils import quat2axisangle

    front = np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(raw["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate((
        raw["robot0_eef_pos"],
        quat2axisangle(np.asarray(raw["robot0_eef_quat"]).copy()),
        raw["robot0_gripper_qpos"],
    ))
    return front, wrist, state


class OpenPiPolicy:
    def __init__(self, host, port, resources):
        self.uri = f"ws://{host}:{port}"
        self.resources = resources
        self.connection = None

    def predict(self, raw, instruction, timeout):
        from openpi_client import image_tools, msgpack_numpy
        from websockets.sync.client import connect

        deadline = time.monotonic() + timeout
        if self.connection is None:
            # Keep the official OpenPI wire format, with explicit I/O timeouts.
            self.connection = self.resources.enter_context(
                connect(self.uri, compression=None, max_size=None, open_timeout=timeout,
                        close_timeout=2, proxy=None)
            )
            handshake = self.connection.recv(timeout=max(0.0, deadline - time.monotonic()))
            if not isinstance(handshake, bytes) or not isinstance(
                msgpack_numpy.unpackb(handshake), dict
            ):
                raise RuntimeError("invalid OpenPI metadata")
        front, wrist, state = policy_inputs(raw)
        request = {
            "prompt": instruction,
            "observation/state": state,
            "observation/image": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(front, 224, 224)
            ),
            "observation/wrist_image": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist, 224, 224)
            ),
        }
        self.connection.send(msgpack_numpy.packb(request))
        response = self.connection.recv(timeout=max(0.0, deadline - time.monotonic()))
        if not isinstance(response, bytes):
            raise RuntimeError("OpenPI server reported an inference failure")
        return msgpack_numpy.unpackb(response)["actions"]


class RPentPolicy:
    def __init__(self, endpoint):
        from rpent.robots.components.pi05_vla_client import Pi05VLAClient
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        self.rpc = HttpRpcClient(endpoint)
        self.client = Pi05VLAClient(self.rpc, embodiment="libero")

    def predict(self, raw, instruction, timeout):
        front, wrist, state = policy_inputs(raw)
        wire_obs = self.client.encode_obs({
            "main_images": front,
            "wrist_images": wrist,
            "states": state,
            "task_descriptions": instruction,
        })
        actions = self.rpc.call(
            "vla.predict", args=(wire_obs, {"mode": "eval"}), timeout_s=timeout
        )
        return np.asarray(actions)[0]


class Runtime:
    """Own one native LIBERO environment configured with RPent defaults."""

    def __init__(self, args, resources: ExitStack):
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        from robots.libero.env_server import build_env_cfg

        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")
        package = configure_assets(args.benchmark, args.assets_dir, resources)
        core = import_module(package)
        benchmark = import_module(f"{package}.benchmark")
        environment = import_module(f"{package}.envs")
        suite = benchmark.get_benchmark(args.suite)()
        if not 0 <= args.task < suite.n_tasks:
            raise ValueError(f"--task must be between 0 and {suite.n_tasks - 1}")
        frozen = None
        if getattr(args, "initial_state_bank", None):
            from simplevla.eval.captain_pro import load_start
            from simplevla.eval.contract import Cell
            initial, frozen = load_start(args.initial_state_bank, Cell(
                args.benchmark, args.suite, args.task, args.init_id, args.seed,
                getattr(args, "init_sha256", None) or "",
            ))
        else:
            states = suite.get_task_init_states(args.task)
            if not 0 <= args.init_id < len(states):
                raise ValueError(f"--init-id must be between 0 and {len(states) - 1}")
            initial = np.ascontiguousarray(states[args.init_id])
        self.init_sha256 = hashlib.sha256(
            str(initial.shape).encode() + initial.tobytes()
        ).hexdigest()
        expected = getattr(args, "init_sha256", None)
        if expected is not None and expected != self.init_sha256:
            raise ValueError(f"initial-state hash mismatch: {self.init_sha256}")
        task = suite.get_task(args.task)
        if frozen and task.name != frozen["task_name"]:
            raise ValueError("installed PRO task order differs from the frozen CaPtain contract")
        bddl = Path(core.get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        if frozen:
            from simplevla.eval.captain_pro import scene_file
            bddl = scene_file(bddl, args.suite, args.task, resources)
            utils = import_module(f"{package}.envs.bddl_utils")
            # Some PRO forks silently fall back to an unrelated task on syntax
            # errors. Require the selected scene to parse before construction.
            strict_parse = getattr(utils, "_core_robosuite_parse_problem", utils.robosuite_parse_problem)
            parsed = strict_parse(str(bddl))
            if not parsed.get("goal_state"):
                raise ValueError("PRO scene has no goal predicate")
        cfg = build_env_cfg(task_suite_name=args.suite, max_episode_steps=args.max_steps)
        self.env = environment.OffScreenRenderEnv(bddl_file_name=str(bddl), **cfg.init_params)
        resources.callback(self.env.close)
        self.env.seed(args.seed)
        self.env.reset()
        if frozen and self.env.env.sim.get_state().flatten().shape != initial.shape:
            raise ValueError("frozen state dimension differs from installed PRO environment")
        self.raw = self.env.set_init_state(initial)
        gripper = -1.0
        if frozen:
            # CaPtain preserves the initial gripper fraction during five settling ticks.
            gripper = float(1 - 2 * np.clip(self.raw["robot0_gripper_qpos"][0] / 0.04, 0, 1))
        for _ in range(5 if frozen else 10):
            self.raw, _, _, _ = self.env.step([0.0] * 6 + [gripper])
        self.origin = np.asarray(self.env.env.workspace_offset, dtype=float)
        self.hz = float(self.env.env.control_freq)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all() or self.hz <= 0:
            raise RuntimeError("invalid table calibration or native control frequency")
        self.task = frozen["instruction"] if frozen else task.language
        self.sam_client = HttpRpcClient(args.sam_url)
        self.policy = (
            OpenPiPolicy(args.openpi_host, args.openpi_port, resources)
            if args.vla_backend == "openpi" else RPentPolicy(args.rpent_vla_url)
        )
        self.deadline = math.inf
        self.steps = 0
        self.max_steps = args.max_steps
        self.harness_version = getattr(args, "harness_version", 1)
        self.record_frame = None
        self.record_state = None
        self.last_gripper = gripper
        self.success = bool(self.env.check_success())
        self.first_success_step = 0 if self.success else None
        self.last_success_step = self.first_success_step

    def remaining(self):
        return self.deadline - time.monotonic()

    def _step(self, action):
        if self.steps >= self.max_steps or self.remaining() <= 0:
            raise BudgetExpired
        self.raw, _, done, _ = self.env.step(np.asarray(action, dtype=np.float32))
        self.steps += 1
        if self.record_state is not None:
            self.record_state({
                "observation_id": self.steps,
                "eef_xyz_m": self._position().round(5).tolist(),
                "gripper_qpos": np.asarray(self.raw["robot0_gripper_qpos"]).round(5).tolist(),
                "action": np.asarray(action).round(5).tolist(),
            })
        if self.record_frame is not None:
            self.record_frame(self.raw)
        if abs(action[6]) > 1e-4:
            self.last_gripper = float(action[6])
        # With auto-reset off, the per-step native predicate is not sticky.
        self.success = bool(done)
        if self.success:
            if self.first_success_step is None:
                self.first_success_step = self.steps
            self.last_success_step = self.steps

    def _position(self):
        return np.asarray(self.raw["robot0_eef_pos"]) - self.origin

    def observation(self, folder: Path):
        paths = {}
        for key, camera in CAMERAS.items():
            path = folder / f"{self.steps:05d}_{key}.jpg"
            if not path.exists():
                image = Image.fromarray(self.raw[f"{camera}_image"][::-1])
                limit = 512 if key == "front" else 384
                image.thumbnail((limit, limit))
                image.save(path, quality=90)
            paths[key] = path
        return {
            "observation_id": self.steps,
            "eef_xyz_m": self._position().round(4).tolist(),
            "eef_quat_xyzw": np.asarray(self.raw["robot0_eef_quat"]).round(4).tolist(),
            "gripper_qpos": np.asarray(self.raw["robot0_gripper_qpos"]).round(4).tolist(),
        }, paths

    def sam(self, targets, camera):
        from robots.libero.tools import _mask_to_world, _metric_depth, _world_from_depth
        from robosuite.utils import camera_utils

        name = CAMERAS[camera]
        raw = self.raw
        rgb = raw[f"{name}_image"][::-1]
        depth = raw.get(f"{name}_depth")
        if depth is None:
            return {"status": "depth_unavailable", "observation_id": self.steps, "camera": camera}
        height, width = rgb.shape[:2]
        sim = self.env.sim
        extent = float(sim.model.stat.extent)
        meta = {
            "intrinsic_K": camera_utils.get_camera_intrinsic_matrix(sim, name, height, width),
            "extrinsic_cam2world": camera_utils.get_camera_extrinsic_matrix(sim, name),
            "depth_near": float(sim.model.vis.map.znear) * extent,
            "depth_far": float(sim.model.vis.map.zfar) * extent,
        }
        world = _world_from_depth(_metric_depth(depth, meta)[::-1], meta)
        invalid = np.asarray(depth).reshape(height, width)[::-1]
        world[(invalid >= 0.99999) | ~np.isfinite(invalid)] = np.nan
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        groups = self.sam_client.call(
            "sam3.segment_all",
            kwargs={"image_base64": base64.b64encode(buffer.getvalue()).decode(),
                    "targets": targets},
            timeout_s=max(0.01, min(45, self.remaining())),
        )
        matches, masks = [], []
        # Take one candidate per description before filling the remaining slots.
        for rank in range(max(map(len, groups), default=0)):
            for target, group in zip(targets, groups, strict=True):
                if rank >= len(group):
                    continue
                item = group[rank]
                with Image.open(io.BytesIO(base64.b64decode(item["mask"]))) as image:
                    mask = np.asarray(image) > 0
                duplicate = next((
                    index for index, existing in enumerate(masks)
                    if mask.shape == existing.shape
                    and (existing & mask).sum() > 0.6 * (existing | mask).sum()
                ), None)
                if duplicate is not None:
                    scores = matches[duplicate]["scores_by_target"]
                    scores[target] = max(scores.get(target, 0.0), item["score"])
                    continue
                if len(matches) == 3:
                    continue
                xyz = _mask_to_world(mask, world)["world_xyz"]
                if xyz is None:
                    continue
                rows, cols = mask.nonzero()
                masks.append(mask)
                matches.append({
                    "scores_by_target": {target: float(item["score"])},
                    "xyz_m": (np.asarray(xyz) - self.origin).round(4).tolist(),
                    "box_xyxy": [round(float(v), 4) for v in
                                 (cols.min() / width, rows.min() / height,
                                  (cols.max() + 1) / width, (rows.max() + 1) / height)],
                })
        for item in matches:
            scores = item["scores_by_target"]
            item["low_confidence_targets"] = [target for target, score in scores.items() if score < 0.3]
            item["scores_by_target"] = {target: round(score, 4) for target, score in scores.items()}
        return {
            "observation_id": self.steps, "camera": camera, "candidates": matches,
            "unmatched": [t for t in targets if not any(t in x["scores_by_target"] for x in matches)],
        }

    def move_to(self, x, y, z, gripper):
        target = np.array([x, y, z])
        before = self.steps
        opened_or_closed = 0
        offset = target - self._position()
        horizontal = float(np.linalg.norm(offset[:2]))
        distance = float(np.linalg.norm(offset))
        status = "step_limit"
        if np.any(np.abs(target[:2]) > 0.8) or not 0 <= z <= 0.65:
            status = "out_of_workspace"
        elif horizontal > 0.30:
            status = "waypoint_required"
        else:
            best, stalled = math.inf, 0
            while self.steps - before < 80:
                error = target - self._position()
                distance = float(np.linalg.norm(error))
                if distance <= 0.012:
                    status = "reached"
                    break
                if distance < best - 0.001:
                    best, stalled = distance, 0
                else:
                    stalled += 1
                if stalled >= 20:
                    status = "stalled"
                    break
                if self.steps >= self.max_steps or self.remaining() <= 0:
                    status = "budget"
                    break
                self._step([*np.clip(error / 0.05, -0.5, 0.5), 0, 0, 0, self.last_gripper])
            distance = float(np.linalg.norm(target - self._position()))
            if distance <= 0.012:
                status = "reached"
            if status == "reached" and gripper in GRIPPER:
                for _ in range(8):
                    if self.steps >= self.max_steps or self.remaining() <= 0:
                        break
                    error = target - self._position()
                    self._step([*np.clip(error / 0.05, -0.5, 0.5), 0, 0, 0, GRIPPER[gripper]])
                    opened_or_closed += 1
        return {
            "status": status, "steps": self.steps - before,
            "remaining_m": round(float(np.linalg.norm(target - self._position())), 4),
            "gripper": gripper, "gripper_steps": opened_or_closed,
            "gripper_complete": gripper == "keep" or opened_or_closed == 8,
            "gripper_qpos": np.asarray(self.raw["robot0_gripper_qpos"]).round(4).tolist(),
            **({
                "current_xyz_m": self._position().round(4).tolist(),
                "requested_horizontal_m": round(horizontal, 4), "horizontal_limit_m": 0.30,
            } if getattr(self, "harness_version", 1) >= 2 else {}),
        }

    def policy_actions(self, instruction):
        actions = np.asarray(
            self.policy.predict(self.raw, instruction, min(45, self.remaining()))
        )
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < CHUNK:
            raise RuntimeError(f"invalid VLA action shape: {actions.shape}")
        chunk = actions[:CHUNK]
        if not np.isfinite(chunk).all():
            raise RuntimeError("non-finite VLA actions")
        return chunk

    def vla(self, instruction, duration_s):
        before = self.steps
        requested = math.ceil(duration_s * self.hz / CHUNK)
        completed = 0
        for _ in range(requested):
            if self.steps >= self.max_steps or self.remaining() <= 0:
                break
            start = self.steps
            for action in self.policy_actions(instruction):
                if self.steps >= self.max_steps or self.remaining() <= 0:
                    break
                self._step(action)
            completed += self.steps - start == CHUNK
        return {
            "status": "executed" if completed == requested else "budget",
            "requested_chunks": requested, "executed_chunks": completed,
            "steps": self.steps - before, "executed_s": (self.steps - before) / self.hz,
        }
