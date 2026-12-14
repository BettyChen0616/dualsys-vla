"""Build the local LIBERO-160 plan without loading any PRO state bank."""
import json
from pathlib import Path

from .contracts import digest, write_json
from .deployment import HOST
from simplevla.eval.contract import read_cells


def prepare(run_id, step, smoke=False):
    training = Path(HOST['storage']) / 'runs' / run_id
    c = json.loads((training / 'resolved_config.json').read_text())
    s = c['simplevla']
    if not smoke and step not in s['evaluation_steps']:
        raise ValueError('Unexpected evaluation boundary')
    if s['evaluation_datasets'] != ['libero160']:
        raise ValueError('This deployment evaluates only LIBERO-160')
    here = training / ('acceptance/eval-smoke' if smoke else f'evaluations/step-{step:06d}')
    here.mkdir(parents=True, exist_ok=True)
    root = Path(c['trainer']['default_local_dir'])
    source = root / 'inference' / f'step-{step:06d}'
    entry = next(x for x in s['evaluation_manifests'] if Path(x['path']).name == 'libero160.tsv')
    manifest = Path(entry['path'])
    if digest(manifest) != entry['sha256']:
        raise RuntimeError('Frozen LIBERO-160 manifest changed')
    if len(read_cells(manifest)) != 160:
        raise RuntimeError('LIBERO validation must contain 160 cells')
    if smoke:
        path = here / 'libero160.tsv'
        path.write_text('\n'.join(manifest.read_text().splitlines()[:2]) + '\n')
        manifest = path
    ports = s['evaluation_ports']
    plan = dict(run_dir=str(here), checkpoint=str(source / 'actor/huggingface'),
        source_checkpoint=str(source), checkpoint_root=str(root), update_index=step,
        retained_inference_only=True, model=f'qwen35-2b-rl-step{step}',
        eval_python=s['env_python'], vllm_python=HOST['python'], openpi_root=s['openpi_root'],
        pi_checkpoint=s['pi_checkpoint'], sam_checkpoint=s['sam_checkpoint'],
        plan_gpu='0,1', sam_gpu='3', pi_gpu='3', render_gpus='2', parallel=16, gpus=[0,1,2,3],
        gpu_memory_utilization=.55, vllm_port=ports[0], sam_port=ports[1], pi_port=ports[2],
        datasets=[dict(name='libero160', dataset='libero', manifest=str(manifest),
                       expected=1 if smoke else 160, record_video=False)], smoke=smoke,
        manifest_sha256={'libero160':digest(manifest)})
    path = here / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError('Evaluation plan changed')
    write_json(path, plan)
    return here, plan, {'libero160':read_cells(manifest)}
