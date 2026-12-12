import hashlib
import json
from pathlib import Path
import subprocess
from ..configuration import PROJECT, STORAGE, VERL
from ..contracts import digest, write_json, MANIFEST_SHA, VERL_SHA
from ..preflight import inventory, numerical_contract, source_fingerprint
from ..continuation.storage import FinalReservation, check_space
from .config import PARENT, PREVIOUS, build_schedule


def inherited(c, inv):
    old = STORAGE/'runs'/PARENT
    evidence = STORAGE/'runs'/PREVIOUS/'acceptance/parent_source_manifest.json'
    manifest = json.loads(evidence.read_text())
    gates = json.loads((old/'acceptance/gates.json').read_text())
    if digest(old/'acceptance/gates.json') != manifest['parent_gates_sha256']:
        raise RuntimeError('Parent numerical gates changed')
    for name, sha in manifest['files'].items():
        if digest(PROJECT/name) != sha:
            raise RuntimeError(f'Accepted numerical source changed: {name}')
    changed = subprocess.check_output(['git','-C',str(VERL),'diff','--binary'])
    if hashlib.sha256(changed).hexdigest() != manifest['verl_diff_sha256'] or inv['verl_head'] != VERL_SHA:
        raise RuntimeError('Verl numerical implementation changed')
    for gate in ('G1','G2','G3','G4'):
        if gates[gate] != 'passed':
            raise RuntimeError('Incomplete parent numerical acceptance')
    for item in gates['evidence']:
        if digest(old/'acceptance'/item['path']) != item['sha256']:
            raise RuntimeError('Parent acceptance evidence changed')
    for key in ('environment','hardware','versions','model_config_sha256'):
        if inv[key] != gates[key]:
            raise RuntimeError(f'Accepted runtime changed: {key}')
    if numerical_contract(c) != gates['numerical_contract']:
        raise RuntimeError('Numerical configuration changed')
    if digest(Path(c.data.train_files[0])) != MANIFEST_SHA:
        raise RuntimeError('Training manifest changed')
    return dict(passed=True, unchanged_files=len(manifest['files']), parent=str(old),
                parent_gates_sha256=manifest['parent_gates_sha256'], mode='inherited numerical acceptance')


def prepare_acceptance(c):
    out = Path(c.simplevla.run_dir)
    inv = inventory(c)
    write_json(out/'acceptance/inherited_numerical.json', inherited(c, inv))
    write_json(out/'acceptance/inventory.json', inv)
    from verl.utils.tokenizer import hf_processor
    from .probe_data import validate_bundle
    processor = hf_processor(c.actor_rollout_ref.model.path, trust_remote_code=False)
    write_json(out/'acceptance/probe_data.json', validate_bundle(c.simplevla.probe_fixture, processor))
    build_schedule(c)
    write_json(out/'acceptance/gates.json', dict(passed=True, source_fingerprint=source_fingerprint(),
               numerical='inherited unchanged', cpu_tests='passed',
               runtime_export_and_evaluation='required at step 0 before any optimizer update',
               evidence={n:digest(out/'acceptance'/n) for n in
                         ('inherited_numerical.json','inventory.json','schedule.json','unit-tests.log','probe_data.json')}))


def preflight(c):
    out = Path(c.simplevla.run_dir)
    gates = json.loads((out/'acceptance/gates.json').read_text())
    if not gates['passed'] or source_fingerprint() != gates['source_fingerprint']:
        raise RuntimeError('Queued source changed after preparation')
    for name, sha in gates['evidence'].items():
        if digest(out/'acceptance'/name) != sha:
            raise RuntimeError('Queue acceptance evidence changed')
    from .probe_data import validate_bundle
    actual = validate_bundle(c.simplevla.probe_fixture)
    accepted = json.loads((out/'acceptance/probe_data.json').read_text())
    if actual['manifest_sha256'] != accepted['manifest_sha256']:
        raise RuntimeError('Persistent probe data changed after acceptance')
    inv = inventory(c)
    inherited(c, inv)
    if list((out/'metrics').glob('step-*.json')):
        raise RuntimeError('Completed updates exist: fresh run cannot silently restart')
    root = Path(c.trainer.default_local_dir)
    if list(root.glob('global_step_*')) or list(root.glob('.pending_step_*')):
        raise RuntimeError('Existing weights require inspection before fresh launch')
    reservation = FinalReservation.for_config(c)
    if not reservation.path.exists():
        check_space(c, reservation.capacity)
    reservation.allocate()
    write_json(out/'kernel_manifest.json', inv)
    write_json(out/'storage_preflight.json', check_space(c))
