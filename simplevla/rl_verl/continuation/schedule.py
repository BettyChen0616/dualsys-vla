"""Prove that restoring step 6 continues the same frozen sampler through epoch 2."""
import hashlib
import json
from pathlib import Path
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.trainer.main_ppo import create_rl_sampler
from verl.utils.dataset.rl_dataset import collate_fn
from ..dataset import LiberoDataset
from ..comparison import group_identity
from ..contracts import write_json, digest, MANIFEST_SHA
from .state import preserved_driver_rng, state_digest


def loader(c):
    dataset = LiberoDataset(c.data.train_files)
    return StatefulDataLoader(dataset, batch_size=32, drop_last=True, num_workers=0,
                             collate_fn=collate_fn, sampler=create_rl_sampler(c.data, dataset))


def groups(c, step, extras):
    return [dict(cell=e['cell'], cell_key=e['cell_key'],
                 group_uid=group_identity(c, step, i, e['cell_key'])) for i,e in enumerate(extras)]


HISTORICAL_SCHEDULE_SHA256 = '7dfd8c7fe7a737eb8e5ab352138bf633353c95e60aa1a6f8a8494061a5d9e64f'


def check_historical_schedule(expected):
    actual = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    if actual != HISTORICAL_SCHEDULE_SHA256:
        raise RuntimeError('The 30-step RL840 task order or group seeds differ from the A800 experiment')
    return actual


def build_schedule(c, *, preview=False):
    with preserved_driver_rng():
        uninterrupted = loader(c)
        expected = {}
        step = 0
        for epoch in range(2):
            for batch in uninterrupted:
                step += 1
                expected[str(step)] = groups(c, step, batch['extra_info'])
                if step == 6: sixth = state_digest(uninterrupted.state_dict())
                if step == 30: break
            if step == 30: break
        if c.simplevla.get('group_identity_namespace'):
            check_historical_schedule(expected)
        if preview:
            return expected
        saved = torch.load(Path(c.simplevla.resume_from_checkpoint) / 'data.pt', weights_only=False)
        if state_digest(saved) != sixth: raise RuntimeError('Step 6 sampler does not match uninterrupted training')
        resumed = loader(c); resumed.load_state_dict(saved)
        step = 6
        for epoch in range(2):
            for batch in resumed:
                step += 1
                if groups(c, step, batch['extra_info']) != expected[str(step)]:
                    raise RuntimeError(f'Resumed data order differs at step {step}')
                if step == 30: break
            if step == 30: break
        assert step == 30
        report = dict(passed=True, manifest_sha256=MANIFEST_SHA, parent_sampler_sha256=digest(Path(c.simplevla.resume_from_checkpoint)/'data.pt'),
                      epoch_length=len(resumed), sampler_seed=42, groups_per_step=32, rollout_n=8,
                      uninterrupted_matches_resume_through_step=30, schedule=expected)
        write_json(Path(c.simplevla.run_dir)/'acceptance/schedule.json', report)
        return report


def verify_batch(c, step, extras, uids):
    schedule = json.loads((Path(c.simplevla.run_dir)/'acceptance/schedule.json').read_text())
    actual = groups(c, step, extras)
    if actual != schedule['schedule'][str(step)] or list(uids) != [g['group_uid'] for g in actual]:
        raise RuntimeError(f'Frozen sampler / trajectory identity drift at step {step}')
