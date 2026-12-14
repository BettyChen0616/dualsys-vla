#!/usr/bin/env python3
"""Fetch hash-pinned PRO sources or verify the local teacher checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['pro-sources', 'verify-teacher'])
    p.add_argument('--bank', type=Path)
    p.add_argument('--host-config', type=Path)
    a = p.parse_args()
    if a.action == 'verify-teacher':
        if not a.host_config:
            p.error('--host-config is required')
        host = json.loads(a.host_config.read_text())
        manifest = json.loads((ROOT/'docs/collection_pro1600/qwen38-27b.json').read_text())
        model = Path(host['model'])
        for record in manifest['files']:
            path = model/record['path']
            if path.stat().st_size != record['size'] or digest(path) != record['sha256']:
                raise ValueError(f'Teacher checksum mismatch: {path}')
        manifest.update(status='passed', model=str(model))
        target = Path(host['verification_path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2)+'\n')
        print(target)
        return
    if not a.bank:
        p.error('--bank is required')
    revision = 'c86fc3b8293185a6f373677018ff3e37f8391602'
    checks = ROOT/'docs/collection_pro1600/libero-pro-source.sha256'
    entries = [line.split(maxsplit=1) for line in checks.read_text().splitlines()]
    for sha, name in entries:
        target = a.bank/'source'/name
        if target.exists() and digest(target) == sha:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name+'.part')
        url = f'https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/{revision}/{name}'
        with urllib.request.urlopen(url, timeout=120) as source, tmp.open('wb') as dest:
            shutil.copyfileobj(source, dest)
        if digest(tmp) != sha:
            raise ValueError(f'PRO checksum mismatch: {name}')
        tmp.replace(target)
    shutil.copy2(checks, a.bank/'source-checksums.sha256')
    (a.bank/'source.json').write_text(json.dumps(dict(dataset='zhouxueyang/LIBERO-Pro', revision=revision, files=len(entries)), indent=2)+'\n')
    print('Verified PRO files:', len(entries))


if __name__ == '__main__':
    main()
