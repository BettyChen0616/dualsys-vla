"""Freeze full PRO seed-11..49 pass@4 screening using an existing validated bank."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from simplevla.eval.contract import ROOT, Cell, read_cells, write_json
from simplevla.eval.prepare_eval_data import manifest_bytes
from simplevla.eval.captain_pro import state_hash
from simplevla.sft.pro_data import SUITES


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def candidate_cells(contract):
    cells = []
    for suite in SUITES:
        for task in range(10):
            for seed in range(11, 50):
                cell = Cell('libero-pro', suite, task, seed, seed)
                entry = contract['cells'][cell.key]
                cells.append(Cell('libero-pro', suite, task, seed, seed, entry['state_sha256']))
    assert len(cells) == 6240
    return cells


def prepare(bank, checkpoint, host_config, validations, out, policy_version):
    bank, checkpoint, out = bank.resolve(), checkpoint.resolve(), out.resolve()
    contract = json.loads((bank/'contract.json').read_text())
    physics = json.loads((bank/'physics-validation.json').read_text())
    if contract['schema'] != 'libero-pro-160-seed-split/v1' or physics.get('passed') is not True or physics.get('tasks') != 160:
        raise ValueError('Expected the validated full 160-task PRO bank')
    cells = candidate_cells(contract)
    for cell in cells:
        entry = contract['cells'][cell.key]
        path = (bank/entry['file']).resolve()
        if not path.is_relative_to(bank) or sha(path) != entry['file_sha256']:
            raise ValueError(f'Frozen state file changed: {cell.key}')
        state = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(-1)
        if not np.isfinite(state).all() or state_hash(state) != cell.init_sha256:
            raise ValueError(f'Frozen state changed: {cell.key}')
    validation_paths = [bank/'eval-seeds1-10.tsv', *validations]
    excluded_hashes = {c.init_sha256 for p in validation_paths for c in read_cells(p)}
    overlap = [c.key for c in cells if c.init_sha256 in excluded_hashes]
    config = json.loads(host_config.read_text())
    if config['samples_per_group'] != 4 or config['parallel'] != 32 or config['temperature'] <= 0:
        raise ValueError('This experiment requires pass@4, 32 slots and stochastic policy sampling')
    if config['max_steps'] != 400 or config['long_max_steps'] != 600:
        raise ValueError('Expected 400/600 control steps')
    config.update(checkpoint=str(checkpoint), policy_version=policy_version,
                  initial_state_bank=str(bank), validation_hashes=sorted(excluded_hashes))
    out.mkdir(parents=True, exist_ok=False)
    (out/'manifest.tsv').write_bytes(manifest_bytes(cells))
    snapshot = out/'source_snapshot'
    shutil.copytree(ROOT/'simplevla', snapshot/'simplevla', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'code/x-as-policies/x_harness', snapshot/'code/x-as-policies/x_harness',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (snapshot/'rpent').symlink_to((ROOT/'rpent').resolve(), target_is_directory=True)
    sources = {str(p.relative_to(snapshot)): sha(p) for p in sorted(snapshot.rglob('*.py'))}
    write_json(out/'source_manifest.json', sources)
    config['source_sha256'] = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    write_json(out/'settings.json', config)
    weight_hashes = {p.name: sha(p) for p in sorted(checkpoint.glob('*.safetensors'))}
    if not weight_hashes:
        raise ValueError('No safetensors weights found')
    write_json(out/'preflight.json', dict(passed=True, tasks=160, groups=len(cells), episodes=4*len(cells),
        suites=dict(Counter(c.suite for c in cells)), seed_range=[11,49], samples_per_group=4,
        excluded_from_rl=overlap, evaluation_overlap=len(overlap),
        bank=str(bank), bank_contract_sha256=sha(bank/'contract.json'),
        manifest_sha256=sha(out/'manifest.tsv'), checkpoint=str(checkpoint),
        policy_version=policy_version, weights=weight_hashes,
        validations={str(p):sha(p) for p in validation_paths}, source_files=len(sources),
        success_rule='valid and success_at_stop; retain exactly 1..3 successes out of 4 valid attempts',
        state_rule='same frozen initial state/environment seed; four distinct policy sampling seeds',
        storage='compressed traces and observation images; no video; no training updates'))
    print(json.dumps(dict(out=str(out), groups=len(cells), attempts=4*len(cells),
                          evaluation_overlaps=len(overlap), weights=weight_hashes)), flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--validation',type=Path,action='append',default=[])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--policy-version',required=True)
    a=p.parse_args();prepare(a.bank,a.checkpoint,a.config,a.validation,a.out,a.policy_version)


if __name__=='__main__':
    main()
