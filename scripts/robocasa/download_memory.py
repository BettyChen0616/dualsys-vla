"""Optional: restore frozen Harness-VLA references for auditing prompt provenance."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
pin = json.loads((ROOT / "configs/robocasa/dependencies.lock.json").read_text())["harness_vla_memory"]
snapshot_download(pin["repo_id"], repo_type="dataset", revision=pin["revision"],
                  local_dir=ROOT / "third_party/rpent_hvla_memory", allow_patterns=["README.md", "robocasa/**"], max_workers=4)
