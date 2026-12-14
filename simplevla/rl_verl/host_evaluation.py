"""Plan the local evaluations, reading the PRO bank only at the final A800 step."""
import json
from pathlib import Path

from .contracts import digest, write_json
from .deployment import HOST, PATHS
from simplevla.eval.contract import read_cells


def prepare(run_id, step, smoke=False):
    locations = HOST or PATHS
    a800 = not HOST and bool(PATHS)
    storage = Path(locations['storage'])
    training = storage / 'runs' / run_id
    c = json.loads((training / 'resolved_config.json').read_text())
    s = c['simplevla']
    if not smoke and step not in s['evaluation_steps']:
        raise ValueError('Unexpected evaluation boundary')
    final = a800 and step == c['trainer']['total_training_steps']
    datasets = s['final_evaluation_datasets'] if final else s['evaluation_datasets']
    if datasets not in (['libero160'], ['libero160', 'pro800']) or (final and datasets != ['libero160','pro800']):
        raise ValueError('Unexpected evaluation datasets')
    here = training / ('acceptance/eval-smoke' if smoke else f'evaluations/step-{step:06d}')
    here.mkdir(parents=True, exist_ok=True)
    root = Path(c['trainer']['default_local_dir'])
    source = root / f'global_step_{step}' if a800 else root / 'inference' / f'step-{step:06d}'
    ports = s['evaluation_ports']
    plan = dict(run_dir=str(here), checkpoint=str(source / 'actor/huggingface'),
        source_checkpoint=str(source), checkpoint_root=str(root), update_index=step,
        retained_inference_only=not a800, model=f'{s.get("model_label", "qwen35-4b" if a800 else "qwen35-2b")}-rl-step{step}',
        eval_python=s['env_python'], vllm_python=locations['python'], openpi_root=s['openpi_root'],
        pi_checkpoint=s['pi_checkpoint'], sam_checkpoint=s['sam_checkpoint'],
        plan_gpu='0,1', sam_gpu='3', pi_gpu='3', render_gpus='2', parallel=16, gpus=[0,1,2,3],
        gpu_memory_utilization=.55, vllm_port=ports[0], sam_port=ports[1], pi_port=ports[2],
        datasets=[], smoke=smoke, manifest_sha256={})
    if a800:
        plan.update(plan_gpu='0', sam_gpu='1', pi_gpu='1', render_gpus='2,3', gpu_memory_utilization=.80)
        plan.update(parallel=s.get('evaluation_parallel',16), gpus=s['gpus'])
        if 'evaluation_tool_gpu' in s:
            plan.update(sam_gpu=str(s['evaluation_tool_gpu']), pi_gpu=str(s['evaluation_tool_gpu']))
    cells = {}
    for name in datasets:
        pro = name == 'pro800'
        filename, count = ('libero_pro800.tsv', 800) if pro else ('libero160.tsv', 160)
        entry = next(x for x in s['evaluation_manifests'] if Path(x['path']).name == filename)
        manifest = Path(entry['path'])
        if digest(manifest) != entry['sha256'] or len(read_cells(manifest)) != count:
            raise RuntimeError(f'Frozen {name} manifest changed')
        if smoke:
            path = here / f'{name}.tsv'
            path.write_text('\n'.join(manifest.read_text().splitlines()[:2]) + '\n')
            manifest = path
        dataset = dict(name=name, dataset='libero-pro' if pro else 'libero', manifest=str(manifest),
                       expected=1 if smoke else count, record_video=pro)
        if pro:
            bank = storage / 'data/captain-pro800'
            dataset['initial_state_bank'] = str(bank)
            plan['initial_state_bank_sha256'] = digest(bank / 'contract.json')
        plan['datasets'].append(dataset)
        plan['manifest_sha256'][name] = digest(manifest)
        cells[name] = read_cells(manifest)
    path = here / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError('Evaluation plan changed')
    write_json(path, plan)
    return here, plan, cells
