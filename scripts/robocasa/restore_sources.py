"""Restore benchmark dependencies inside this checkout at exact commits."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    pins = json.loads((ROOT / "configs/robocasa/dependencies.lock.json").read_text())
    for name, pin in pins.items():
        if "url" not in pin:
            continue
        path = ROOT / "third_party" / name
        if not (path / ".git").exists():
            path.mkdir(parents=True, exist_ok=True)
            git("init", cwd=path)
            git("remote", "add", "origin", pin["url"], cwd=path)
        if git("status", "--porcelain", cwd=path):
            raise RuntimeError(f"Refusing to overwrite local dependency changes: {path}")
        try:
            git("cat-file", "-e", pin["revision"] + "^{commit}", cwd=path)
        except subprocess.CalledProcessError:
            git("fetch", "--depth", "1", "origin", pin["revision"], cwd=path)
        git("checkout", "--detach", pin["revision"], cwd=path)
        print(name, git("rev-parse", "HEAD", cwd=path))
    git("submodule", "update", "--init", "code/x-as-policies")


if __name__ == "__main__":
    main()
