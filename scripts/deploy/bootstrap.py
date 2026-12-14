#!/usr/bin/env python3
"""Materialize pinned dependencies inside the repository, without touching GPUs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *map(str, args)], cwd=cwd, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_verl(destination, profile):
    lock = json.loads((ROOT/'third_party/verl-sources.json').read_text())
    bundle = ROOT/'third_party/verl-base.bundle'
    patch = ROOT/f'third_party/verl_{profile}/verl-{profile}.patch'
    assert sha(bundle) == lock['base_bundle_sha256'], 'Bundle checksum mismatch'
    assert sha(patch) == lock[f'{profile}_patch_sha256'], 'Patch checksum mismatch'
    if destination.exists():
        assert git('rev-parse', 'HEAD', cwd=destination) == lock['base_commit'], 'Unexpected verl base'
        manifest = ROOT/f'third_party/verl_{profile}/files.json'
        assert sha(manifest) == lock[f'{profile}_manifest_sha256'], 'Manifest checksum mismatch'
        for name, record in json.loads(manifest.read_text()).items():
            path = destination/name
            content = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
            mode = '120000' if path.is_symlink() else '100755' if path.stat().st_mode & 0o111 else '100644'
            assert hashlib.sha256(content).hexdigest() == record['sha256'] and mode == record['mode'], f'Existing verl differs: {name}; use a separate checkout'
        assert not git('ls-files', '--others', '--exclude-standard', cwd=destination), 'Untracked verl source'
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    git('clone', bundle, destination)
    git('checkout', '--detach', lock['base_commit'], cwd=destination)
    git('apply', '--check', patch, cwd=destination)
    git('apply', patch, cwd=destination)
    restore_verl(destination, profile)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['3090', 'a800'], default=(ROOT/'deployment/default-profile').read_text().strip())
    p.add_argument('--verl-only', action='store_true')
    p.add_argument('--verl-dir', type=Path, default=ROOT/'code/verl')
    a = p.parse_args()
    if not a.verl_only:
        for repo in json.loads((ROOT/'deployment/repositories.json').read_text()):
            target = ROOT/repo['path']
            if not (target/'.git').exists():
                if target.exists() and any(target.iterdir()):
                    raise RuntimeError(f'Refuse nonempty dependency directory: {target}')
                target.parent.mkdir(parents=True, exist_ok=True)
                git('clone', '--filter=blob:none', '--no-checkout', repo['url'], target)
                git('checkout', '--detach', repo['commit'], cwd=target)
            assert git('rev-parse', 'HEAD', cwd=target) == repo['commit'], f'Unexpected revision: {target}'
            assert not git('status', '--porcelain', '--untracked-files=no', cwd=target), f'Dirty dependency: {target}'
            if (target/'.gitmodules').exists():
                git('submodule', 'update', '--init', '--recursive', cwd=target)
            print(repo['path'], repo['commit'], flush=True)
    restore_verl(a.verl_dir.resolve(), a.profile)
    print('verl restored and verified:', a.verl_dir.resolve(), a.profile)


if __name__ == '__main__':
    main()
