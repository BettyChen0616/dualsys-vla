"""Freeze the full 130-task, 50-start pass@4 experiment on this A800 host."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

from simplevla.eval.contract import ROOT, read_cells, write_json
from simplevla.eval.prepare_eval_data import build_cells, manifest_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--rollout-config', type=Path, help='Hardware settings for screening')
    p.add_argument('--policy-version', help='Explicit identifier of the frozen screening checkpoint')
    a = p.parse_args()
    store = Path(os.environ['DUALSYS_STORE'])
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cells, _ = build_cells('libero', ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10', 'libero_90'],
                           init_ids='0-49', seed=0)
    assert len(cells) == 6500 and all(c.init_sha256 for c in cells)
    (out / 'manifest.tsv').write_bytes(manifest_bytes(cells))
    snapshot = out / 'source_snapshot'
    shutil.copytree(ROOT / 'simplevla', snapshot / 'simplevla', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'code/x-as-policies/x_harness', snapshot / 'code/x-as-policies/x_harness',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (snapshot / 'rpent').symlink_to(ROOT / 'rpent', target_is_directory=True)
    config = json.loads((ROOT / 'simplevla/rl/configs/two_a800.json').read_text())
    if a.rollout_config:
        config.update(json.loads(a.rollout_config.read_text()))
    # Difficulty screening stays pass@4 independently of the training rollout budget.
    config.update(samples_per_group=4, parallel=16)
    config.update(checkpoint=str(a.checkpoint.resolve()), policy_version=a.policy_version or a.checkpoint.resolve().name,
        vllm_python=os.environ['VLLM_PY'], sam_checkpoint=os.environ['SAM_CHECKPOINT'],
        openpi_root=os.environ['OPENPI_ROOT'], pi_checkpoint=os.environ['PI_CHECKPOINT'],
        train_python=os.environ.get('TRAIN_PY', str(store / 'envs/sft/bin/python')),
        validation_hashes=[c.init_sha256 for c in read_cells(a.validation)])
    config['source_sha256'] = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(snapshot.rglob('*.py')))).hexdigest()
    write_json(out / 'settings.json', config)
    print(out)


if __name__ == '__main__':
    main()
