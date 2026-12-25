"""Restore benchmark dependencies inside this checkout at exact commits."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def reset_patch(path, allow_applied=False):
    lock=json.loads((ROOT/'configs/robocasa/reset_patch.json').read_text())
    patch=ROOT/lock['patch']
    if hashlib.sha256(patch.read_bytes()).hexdigest()!=lock['patch_sha256']:
        raise RuntimeError('Counter patch checksum mismatch')
    target=path/lock['file']
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==lock['sha256']:
        changed=git('diff','--name-only',cwd=path).splitlines()
        if changed != [lock['file']] or git('ls-files','--others','--exclude-standard',cwd=path):
            raise RuntimeError('Unexpected changes in patched RoboCasa dependency')
        return True
    if allow_applied:
        return False
    git('apply','--check',str(patch),cwd=path)
    git('apply',str(patch),cwd=path)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=lock['sha256']:
        raise RuntimeError('Counter patch produced unexpected implementation')
    return True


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
            if (name=='robocasa' and git('rev-parse','HEAD',cwd=path)==pin['revision']
                    and reset_patch(path,allow_applied=True)):
                print(name,pin['revision'],'deterministic reset patch verified')
                continue
            raise RuntimeError(f"Refusing to overwrite local dependency changes: {path}")
        try:
            git("cat-file", "-e", pin["revision"] + "^{commit}", cwd=path)
        except subprocess.CalledProcessError:
            git("fetch", "--depth", "1", "origin", pin["revision"], cwd=path)
        git("checkout", "--detach", pin["revision"], cwd=path)
        if name=="robocasa":reset_patch(path)
        print(name, git("rev-parse", "HEAD", cwd=path))
    git("submodule", "update", "--init", "code/x-as-policies")


if __name__ == "__main__":
    main()
