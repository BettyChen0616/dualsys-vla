"""Compare a checkout with the exported A800 source, without importing ML packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--component', choices=('verl', 'dualsys-delta'), default='verl')
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'manifest.json').read_text())
    for name, key in (('verl-a800.patch','verl_patch_sha256'), ('verl-a800-source.tar.gz','verl_archive_sha256')):
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == manifest[key], name
    selected = manifest['verl_files' if a.component == 'verl' else 'dualsys_delta_files']
    errors = []
    for name, expected in selected.items():
        path = a.root / name
        try:
            if path.is_symlink():
                data = os.readlink(path).encode()
                mode = '120000'
            else:
                data = path.read_bytes()
                mode = '100755' if path.stat().st_mode & 0o111 else '100644'
            if hashlib.sha256(data).hexdigest() != expected['sha256'] or mode != expected['mode']:
                errors.append(name + ': content/mode differs')
        except FileNotFoundError:
            errors.append(name + ': missing')
    if errors:
        print('\n'.join(errors))
        raise SystemExit(1)
    print(json.dumps({'passed':True,'component':a.component,'files_verified':len(selected),
                      'root':str(a.root.resolve())}))


if __name__ == '__main__':
    main()
