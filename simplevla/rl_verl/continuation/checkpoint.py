"""Atomic recovery-point publication, integrity validation and safe rotation."""
import json
import os
from pathlib import Path
import shutil
from ..contracts import write_json, digest


def validate_checkpoint(folder, hashes=False):
    folder=Path(folder)
    commit=json.loads((folder/'commit.json').read_text())
    if commit['world_size']!=4: raise RuntimeError('Checkpoint topology mismatch')
    for item in commit['files']:
        p=folder/item['path']
        if p.stat().st_size != item['bytes']: raise RuntimeError(f'Truncated checkpoint: {p}')
        if hashes and item.get('sha256') and digest(p)!=item['sha256']:
            raise RuntimeError(f'Corrupt checkpoint: {p}')
    for name in ('data.pt','driver_rng.pt','metrics.json'):
        if not (folder/name).is_file(): raise RuntimeError(f'Missing recovery state: {name}')
    return commit


def validate_export(folder):
    weights=sorted((Path(folder)/'actor/huggingface').glob('*.safetensors'))
    if not weights: raise RuntimeError('Missing BF16 evaluation export')
    for path in weights:
        with path.open('rb') as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        if not all(v['dtype']=='BF16' for k,v in header.items() if k!='__metadata__'):
            raise RuntimeError('Evaluation weights are not BF16')
    return weights


def fsync_dir(path):
    fd=os.open(path,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def publish(pending, final, metadata, require_export=True):
    pending,final=Path(pending),Path(final)
    if final.exists(): raise RuntimeError('Refusing to overwrite a committed recovery point')
    if require_export: validate_export(pending)
    for kind in ('model','optim','extra_state'):
        for rank in range(4):
            p=pending/'actor'/f'{kind}_world_size_4_rank_{rank}.pt'
            if not p.is_file() or p.stat().st_size<=0: raise RuntimeError(f'Missing native recovery shard {p}')
    files=[]
    for p in sorted(pending.rglob('*')):
        if p.is_file():
            files.append(dict(path=str(p.relative_to(pending)),bytes=p.stat().st_size,sha256=digest(p)))
            with p.open('rb') as f: os.fsync(f.fileno())
    write_json(pending/'commit.json',dict(**metadata,files=files))
    with (pending/'commit.json').open('rb') as f: os.fsync(f.fileno())
    for p in sorted((p for p in pending.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True): fsync_dir(p)
    fsync_dir(pending)
    validate_checkpoint(pending)
    pending.rename(final);fsync_dir(final.parent)
    tmp=final.parent/'.latest.tmp'
    with tmp.open('w') as f:
        f.write(str(metadata['outer_step']));f.flush();os.fsync(f.fileno())
    tmp.replace(final.parent/'latest_checkpointed_iteration.txt')
    if require_export:
        write_json(final.parent/'inference_model.json',dict(step=metadata['outer_step'],
                   path=str(final/'actor/huggingface'),dtype='bfloat16',format='safetensors'))
        with (final.parent/'inference_model.json').open('rb') as f: os.fsync(f.fileno())
    fsync_dir(final.parent)
    return validate_checkpoint(final)


def retire_previous(c, previous, current):
    previous,current=Path(previous),Path(current)
    validate_checkpoint(current)
    step=json.loads((current/'commit.json').read_text())['outer_step']
    if int((current.parent/'latest_checkpointed_iteration.txt').read_text())!=step:
        raise RuntimeError('New recovery pointer not published')
    allowed_parent=Path(c.simplevla.resume_from_checkpoint)
    allowed_local=previous.parent==Path(c.trainer.default_local_dir) and previous.name.startswith('global_step_')
    if previous==current or not (previous==allowed_parent or allowed_local):
        raise RuntimeError('Checkpoint deletion outside authorized lineage')
    old=validate_checkpoint(previous)
    if old['outer_step']>=step: raise RuntimeError('Checkpoint rotation order invalid')
    old_run=Path(c.simplevla.run_dir).parent/c.simplevla.parent_run if previous==allowed_parent else Path(c.simplevla.run_dir)
    status=old_run/'evaluation/status.json' if previous==allowed_parent else old_run/f"evaluations/step-{old['outer_step']:06d}/status.json"
    if not status.exists() or json.loads(status.read_text()).get('stage')!='completed':
        raise RuntimeError(f'Previous checkpoint is still needed by evaluation: {previous}')
    archive=Path(c.simplevla.run_dir)/'lineage'/f"retired-step-{old['outer_step']:06d}"
    archive.mkdir(parents=True,exist_ok=True)
    for name in ('commit.json','metrics.json','data.pt','driver_rng.pt'):
        shutil.copy2(previous/name,archive/name)
    # Only model/optimizer directories of the exact previous committed point.
    shutil.rmtree(previous)
    fsync_dir(previous.parent)
    write_json(archive/'retired.json',dict(deleted=str(previous),replacement=str(current),replacement_commit_sha256=digest(current/'commit.json')))
