"""Evidence-based reuse of unchanged numerical gates plus new orchestration tests."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from omegaconf import OmegaConf
from ..configuration import PROJECT, VERL, STORAGE
from ..contracts import digest, write_json
from ..preflight import inventory, numerical_contract, source_fingerprint
from .config import validate_config, validate_parent
from .storage import FinalReservation, check_space


def inherited_acceptance(c):
    root=Path(c.simplevla.run_dir);old=STORAGE/'runs'/c.simplevla.parent_run
    manifest=json.loads((root/'acceptance/parent_source_manifest.json').read_text())
    gates=json.loads((old/'acceptance/gates.json').read_text())
    if digest(old/'acceptance/gates.json')!=manifest['parent_gates_sha256']: raise RuntimeError('Parent gates changed')
    for name,sha in manifest['files'].items():
        if digest(PROJECT/name)!=sha: raise RuntimeError(f'Accepted numerical implementation changed: {name}')
    changed=subprocess.check_output(['git','-C',str(VERL),'diff','--binary'])
    if hashlib.sha256(changed).hexdigest()!=manifest['verl_diff_sha256']: raise RuntimeError('Verl numerical implementation changed')
    for gate in ('G1','G2','G3','G4'):
        if gates[gate]!='passed': raise RuntimeError('Parent numerical acceptance incomplete')
    for evidence in gates['evidence']:
        if digest(old/'acceptance'/evidence['path'])!=evidence['sha256']: raise RuntimeError('Parent evidence changed')
    if numerical_contract(c)!=gates['numerical_contract']: raise RuntimeError('Numerical contract differs from parent acceptance')
    validate_config(c)
    return dict(passed=True,mode='inherited unchanged numerical code and configuration; new orchestration tested separately',
                parent_source_fingerprint=manifest['source_fingerprint'],parent_gates_sha256=manifest['parent_gates_sha256'],
                unchanged_files=len(manifest['files']),verl_diff_sha256=manifest['verl_diff_sha256'])


def prepare(c):
    out=Path(c.simplevla.run_dir);out.mkdir(parents=True,exist_ok=True)
    resolved=OmegaConf.to_container(c,resolve=True)
    path=out/'resolved_config.json'
    if path.exists() and json.loads(path.read_text())!=resolved: raise RuntimeError('Run configuration changed')
    write_json(path,resolved)
    parent=STORAGE/'runs'/c.simplevla.parent_run
    lineage=out/'lineage/parent.json'
    if not lineage.exists(): write_json(lineage,validate_parent(c))
    identity=out/'swanlab_identity.json'
    if not identity.exists(): shutil.copy2(parent/'swanlab_identity.json',identity)
    for p in sorted((parent/'metrics').glob('step-*.json')):
        target=out/'metrics'/p.name;target.parent.mkdir(exist_ok=True)
        if not target.exists(): shutil.copy2(p,target)
    return out


def validate_inventory(c,inv):
    gates=json.loads((Path(c.simplevla.run_dir)/'acceptance/parent_gates.json').read_text())
    for key in ('environment','versions','hardware','model_config_sha256'):
        if inv[key]!=gates[key]: raise RuntimeError(f'Parent accepted runtime changed: {key}')


def preflight(c):
    out=Path(c.simplevla.run_dir)
    gates=json.loads((out/'acceptance/gates.json').read_text())
    inv=inventory(c);validate_inventory(c,inv);inherited_acceptance(c)
    if gates['source_fingerprint']!=inv['source_fingerprint'] or not gates['passed']:
        raise RuntimeError('Continuation source does not have passing acceptance')
    for name,sha in gates['evidence'].items():
        if digest(out/'acceptance'/name)!=sha: raise RuntimeError(f'Continuation evidence changed: {name}')
    # A retry beyond the recoverable point needs explicit archival; never overwrite curves silently.
    pointer=Path(c.trainer.default_local_dir)/'latest_checkpointed_iteration.txt'
    step=int(pointer.read_text()) if pointer.exists() else 6
    if any(int(p.stem.split('-')[-1])>step for p in (out/'metrics').glob('step-*.json')):
        raise RuntimeError('Unsaved completed steps exist; archive recovery attempt before rerun')
    reservation=FinalReservation.for_config(c)
    if step<30:
        if not reservation.path.exists(): check_space(c,reservation.capacity)
        reservation.allocate()
    write_json(out/'storage_preflight.json',check_space(c))
    write_json(out/'kernel_manifest.json',inv)
