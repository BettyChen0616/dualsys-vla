"""Opt-in retention of every epoch's model and only the latest ZeRO resume state."""

from pathlib import Path
import shutil

from simplevla.eval.contract import read_result, write_json


def verify_model(checkpoint):
    index = read_result(checkpoint / 'model.safetensors.index.json')
    names = set(index.get('weight_map', {}).values()) or {'model.safetensors'}
    if not (checkpoint / 'config.json').is_file() or any(
            Path(name).name != name or not (checkpoint / name).is_file()
            or not (checkpoint / name).stat().st_size for name in names):
        raise ValueError(f'incomplete standalone model: {checkpoint}')


def retain_latest_optimizer(out, world_size):
    out = out.resolve()
    profile = read_result(out / 'sft_run.json')
    checkpoint_dir = Path(profile.get('checkpoint_dir', out / 'checkpoints'))
    if profile.get('optimizer_state_retention') != 'latest':
        raise ValueError('optimizer pruning was not enabled for this run')
    states = []
    for marker in sorted(out.glob('epoch-*.json')):
        state = read_result(marker)
        if marker.name != f"epoch-{state['epoch']:03d}.json":
            raise ValueError(f'invalid epoch marker: {marker}')
        checkpoint = checkpoint_dir / f"checkpoint-{state['step']}"
        if (checkpoint.resolve() != checkpoint or Path(state['checkpoint']) != checkpoint
                or not checkpoint.is_dir()):
            raise ValueError(f'checkpoint is not owned by this run: {marker}')
        verify_model(checkpoint)
        states.append((state, checkpoint))
    if not states:
        raise ValueError('no completed checkpoint to retain')
    states.sort(key=lambda item: item[0]['epoch'])
    newest, checkpoint = states[-1]
    tag = f"global_step{newest['step']}"
    directory = checkpoint / tag
    if (directory.is_symlink() or not directory.is_dir()
            or not (checkpoint / 'trainer_state.json').is_file()
            or not (checkpoint / 'latest').is_file()
            or (checkpoint / 'latest').read_text().strip() != tag):
        raise ValueError('newest checkpoint has no complete ZeRO resume state')
    for suffix in ('optim_states.pt', 'model_states.pt'):
        shards = list(directory.glob(f'*_{suffix}'))
        if len(shards) != world_size or any(not p.stat().st_size for p in shards):
            raise ValueError(f'newest checkpoint lacks {world_size} {suffix} shards')
    # Validate all paths before any removal. Only marked checkpoints inside this
    # explicitly opted-in run are eligible; model/tokenizer/scheduler files stay.
    removals = []
    for state, older in states[:-1]:
        directory = older / f"global_step{state['step']}"
        if directory.is_symlink():
            raise ValueError(f'cannot prune symlink: {directory}')
        if directory.exists():
            if not directory.is_dir():
                raise ValueError(f'invalid ZeRO state directory: {directory}')
            removals.append(directory)
    for directory in removals:
        shutil.rmtree(directory)
        pointer = directory.parent / 'latest'
        if pointer.is_file():
            pointer.unlink()
        print(f'optimizer retention: kept model, removed older resume state {directory}', flush=True)
    write_json(out / 'checkpoint_retention.json', {
        'policy': 'all_epoch_models_latest_optimizer',
        'latest_resumable_checkpoint': str(checkpoint),
        'model_only_checkpoints': [str(p) for _, p in states[:-1]],
    })
