"""Durable inference archives independent of the latest native recovery point."""
import json
import os
from pathlib import Path
import shutil

from .contracts import digest, write_json
from .continuation.checkpoint import fsync_dir, validate_checkpoint, validate_export


def export_due(step, total_steps, frequency=5):
    return step > 0 and (step % frequency == 0 or step == total_steps)


def archive_export(folder):
    folder = Path(folder)
    commit = validate_checkpoint(folder, hashes=True)
    validate_export(folder)
    root = folder.parent
    final = root / 'inference' / f"step-{commit['outer_step']:06d}"
    pending = final.with_name('.pending-' + final.name)
    if final.exists():
        record = json.loads((final / 'commit.json').read_text())
        if record.get('source_commit_sha256') != digest(folder / 'commit.json'):
            raise RuntimeError('Existing inference archive belongs to a different checkpoint')
        for item in record['files']:
            if digest(final / item['path']) != item['sha256']:
                raise RuntimeError('Corrupt inference archive')
    else:
        if pending.exists():
            raise RuntimeError(f'Incomplete inference archive needs inspection: {pending}')
        pending.mkdir(parents=True)
        # Immutable weights on the same disk: hard links avoid a second full copy.
        shutil.copytree(folder / 'actor/huggingface', pending / 'actor/huggingface', copy_function=os.link)
        files = []
        for p in sorted(pending.rglob('*')):
            if p.is_file():
                files.append(dict(path=str(p.relative_to(pending)), bytes=p.stat().st_size, sha256=digest(p)))
                with p.open('rb') as stream: os.fsync(stream.fileno())
        write_json(pending / 'commit.json', dict(outer_step=commit['outer_step'],
            optimizer_steps=commit['optimizer_steps'], kind='retained_inference_only', files=files,
            source_commit_sha256=digest(folder / 'commit.json')))
        with (pending / 'commit.json').open('rb') as stream: os.fsync(stream.fileno())
        for directory in sorted((p for p in pending.rglob('*') if p.is_dir()), key=lambda p:len(p.parts), reverse=True):
            fsync_dir(directory)
        fsync_dir(pending)
        pending.rename(final)
        fsync_dir(final.parent)
    write_json(root / 'inference_model.json', dict(step=commit['outer_step'],
        path=str(final / 'actor/huggingface'), dtype='bfloat16', format='safetensors'))
    with (root / 'inference_model.json').open('rb') as stream: os.fsync(stream.fileno())
    fsync_dir(root)
    return final


def rotate_recovery(root, current, *, retain_exports=True):
    root, current = Path(root), Path(current)
    if current.parent != root or current.is_symlink():
        raise RuntimeError('Recovery rotation escaped the current run')
    commit = validate_checkpoint(current)
    if int((root / 'latest_checkpointed_iteration.txt').read_text()) != commit['outer_step']:
        raise RuntimeError('Latest recovery point is not committed')
    for old in root.glob('global_step_*'):
        if old == current: continue
        if old.is_symlink() or not (old / 'commit.json').is_file():
            raise RuntimeError(f'Unowned or incomplete recovery directory: {old}')
        previous = validate_checkpoint(old)
        if previous['outer_step'] >= commit['outer_step']:
            raise RuntimeError('Refusing to delete a newer recovery point')
        # Native saves always write config/tokenizer under huggingface/, even
        # on steps that do not export weights. Retain only actual HF exports.
        if retain_exports and any((old / 'actor/huggingface').glob('*.safetensors')):
            archive_export(old)
        shutil.rmtree(old)
    pointer = root / 'inference_model.json'
    if not retain_exports and pointer.exists() and json.loads(pointer.read_text())['step'] < commit['outer_step']:
        pointer.unlink()
    fsync_dir(root)
