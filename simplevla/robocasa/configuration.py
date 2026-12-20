"""Target50 identities, pinned sources and local deployment paths."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def activate():
    upstream = ROOT / "third_party/rpent_robocasa"
    if not (upstream / "robots/robocasa").is_dir():
        raise RuntimeError("Restore configs/robocasa/dependencies.lock.json first")
    sys.path.insert(0, str(upstream))


def environment(host):
    value = dict(os.environ)
    value.update(ROBOCASA_ASSETS_PATH=host["assets"], HF_HOME=host["hf_cache"],
                 HF_HUB_CACHE=str(Path(host["hf_cache"]) / "hub"),
                 MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", RLDX_ATTN_IMPL="sdpa",
                 OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    value.pop("RLDX_RESET_SEED", None)
    if host.get("egl_vendor_file"):
        value["__EGL_VENDOR_LIBRARY_FILENAMES"] = host["egl_vendor_file"]
    if host.get("egl_library_dir"):
        value["LD_LIBRARY_PATH"] = host["egl_library_dir"] + (os.pathsep + value["LD_LIBRARY_PATH"] if value.get("LD_LIBRARY_PATH") else "")
    value["NO_PROXY"] = value["no_proxy"] = "localhost,127.0.0.1,::1"
    value["TZ"] = "Asia/Shanghai"
    value["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "third_party/rpent_robocasa")])
    return value


def cells(config, evaluation=False):
    for split, spec in config["splits"].items():
        for task in spec["tasks"]:
            for seed in spec["seeds"] if evaluation else config["collection_seeds"]:
                yield {"benchmark": "robocasa365", "split": split, "task_name": task,
                       "seed": seed, "key": f"{split}/{task}/seed-{seed:02d}"}


def validate(config):
    assert [len(s["tasks"]) for s in config["splits"].values()] == [18, 16, 16]
    tasks = [t for s in config["splits"].values() for t in s["tasks"]]
    assert len(tasks) == len(set(tasks)) == 50
    assert config["collection_seeds"] == list(range(11, 21))
    assert config["max_attempts_per_seed"] == 4
    assert len(list(cells(config))) == 500
    assert len(list(cells(config, evaluation=True))) == 340
    assert not {r["key"] for r in cells(config)} & {r["key"] for r in cells(config, evaluation=True)}
