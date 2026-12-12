"""Persistent sync-probe data, validated before any GPU training starts."""
import hashlib
import json
from pathlib import Path


def validate_bundle(source, processor=None):
    source = Path(source)
    root = source.parent.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    for relative, expected in manifest['files'].items():
        path = root/relative
        if not path.resolve().is_relative_to(root):
            raise RuntimeError('Probe manifest escapes its bundle')
        data = path.read_bytes()
        if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise RuntimeError(f'Probe file changed: {path}')
    if source.name not in manifest['files']:
        raise RuntimeError('Probe batch is not sealed')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if not {2,4,6}.issubset({len(row['images']) for row in rows}):
        raise RuntimeError('Probe must cover 2, 4 and 6 images')
    for row in rows:
        for image in row['images']:
            path = Path(image['path']).resolve()
            if not path.is_relative_to(root) or str(path.relative_to(root)) not in manifest['files']:
                raise RuntimeError('Probe refers to an unsealed external image')
    report = dict(passed=True, source=str(source), rows=len(rows), files=len(manifest['files']),
                  manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
                  batch_sha256=manifest['files'][source.name]['sha256'])
    if processor is not None:
        from ..acceptance import fixtures
        previous = fixtures.SOURCE
        fixtures.SOURCE = source
        try:
            selected = fixtures.load(processor)
        finally:
            fixtures.SOURCE = previous
        if [len(row['images']) for row in selected] != [2,2,4,4,6,6]:
            raise RuntimeError('Incomplete probe coverage')
        report['selected_rows'] = len(selected)
        report['prompt_token_counts'] = [len(row['prompt_ids']) for row in selected]
        report['prompt_ids_reproduced'] = True
    return report


def configure(source, processor):
    report = validate_bundle(source, processor)
    from ..acceptance import fixtures
    fixtures.SOURCE = Path(source)
    return report
