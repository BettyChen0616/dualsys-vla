"""Resolve the 3090 deployment without starting Ray/CUDA; gate online launch."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

from .deployment import load_host


def dependency_report(root):
    """The base SHA alone is insufficient: the accepted A800 run also had patches."""
    from .contracts import VERL_SHA, digest
    root = Path(root)
    expected = {
        'verl/trainer/ppo/ray_trainer.py': ['_merge_rollout_batch', '_after_rollout', '_stage_step_metrics'],
    }
    missing = []
    for name, methods in expected.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        tree = ast.parse(path.read_text())
        found = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        missing += [f'{name}:{method}' for method in methods if method not in found]
    try:
        head = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        patch = subprocess.check_output(['git','-C',str(root),'diff','HEAD','--binary'])
    except subprocess.CalledProcessError:
        head, patch = None, b''
    import hashlib
    return {'base_sha': head, 'expected_sha': VERL_SHA, 'missing_adapter_hooks': missing,
            'working_patch_sha256': hashlib.sha256(patch).hexdigest(),
            'adapter_hooks_present': head == VERL_SHA and not missing,
            'scope': 'static prerequisite check; never substitutes for G1–G4'}


def require_idle(gpus=(0, 1, 2, 3), limit_mib=1024, protected_runs=()):
    for directory in protected_runs:
        status=Path(directory)/'status.json'
        if not status.exists():continue
        record=json.loads(status.read_text())
        proc=Path('/proc')/str(record.get('pid'))/'cmdline'
        if proc.exists():
            command=proc.read_bytes().decode(errors='replace')
            if 'simplevla.sft.night_pipeline' in command and str(Path(directory)/'settings.json') in command:
                raise RuntimeError(f'SFT pipeline still owns the GPU schedule: {directory}; no processes were stopped')
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used',
                                    '--format=csv,noheader,nounits'],text=True)
    busy = {int(i): int(m) for line in rows.splitlines() for i,m in [line.split(',')]
            if int(i) in gpus and int(m)>limit_mib}
    if busy:
        raise RuntimeError(f'GPUs still in use; no processes were stopped: {busy}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default=str(Path(__file__).with_name('roilab201.json')))
    p.add_argument('--run-id', default='qwen35-2b-3090-probe')
    p.add_argument('--batch-size', type=int, choices=(8,32), default=8)
    p.add_argument('--rollout-n', type=int, choices=(4,8), default=4)
    p.add_argument('--micro-batch-size', type=int, choices=(1,2), default=1)
    p.add_argument('--total-steps', type=int, default=2)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--launch', action='store_true')
    mode.add_argument('--accept', action='store_true',help='Full four-GPU acceptance; requires idle GPUs and the A800 patch')
    a = p.parse_args()
    host = load_host(a.host)
    os.environ['SIMPLEVLA_RL_HOST_CONFIG'] = str(Path(a.host).resolve())
    # Read the profile BEFORE importing any deployment-bound modules in a fresh process.
    if 'simplevla.rl_verl.configuration' in sys.modules:
        raise RuntimeError('Host entry must run in a fresh interpreter')
    import simplevla.rl_verl.deployment as deployment
    deployment.HOST = host
    deployment.LOCATIONS = host
    sys.path.insert(0, host['verl'])
    from .configuration import build
    from .contracts import write_json
    c = build(a.run_id, micro=a.micro_batch_size, total_steps=a.total_steps,
              batch_size=a.batch_size, rollout_n=a.rollout_n)
    out = Path(c.simplevla.run_dir)
    from omegaconf import OmegaConf
    resolved = OmegaConf.to_container(c, resolve=True)
    # Never overwrite resolved configuration while a run or acceptance exists.
    target = out/'resolved_config.json'
    if target.exists() and json.loads(target.read_text()) != resolved:
        raise RuntimeError('Run already has a different configuration; choose a new run ID')
    write_json(target, resolved)
    report = dependency_report(host['verl'])
    write_json(out/'dependency_readiness.json', report)
    print(json.dumps({'config':str(target),'dependency':report},ensure_ascii=False),flush=True)
    if not (a.launch or a.accept):
        return
    if not report['adapter_hooks_present']:
        raise RuntimeError('The verified A800 verl patch is missing; refuse online updates')
    require_idle(protected_runs=host.get('protected_runs',[]))
    if a.accept:
        from .acceptance.host_suite import run
        return run(c)
    args = [sys.executable,'-m','simplevla.rl_verl.main','--run-id',a.run_id,
            '--batch-size',str(a.batch_size),'--rollout-n',str(a.rollout_n),
            '--micro-batch-size',str(a.micro_batch_size),'--total-steps',str(a.total_steps)]
    os.execv(sys.executable,args)


if __name__ == '__main__':
    main()
