"""Record actual versions/devices and refuse unvalidated online updates."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
from .configuration import WORK,VERL,PROJECT
from .contracts import VERL_SHA,digest,write_json
from omegaconf import OmegaConf


def source_fingerprint():
    paths=sorted(p for p in (PROJECT/'simplevla/rl_verl').rglob('*') if (p.suffix in ('.py','.sh','.json','.lock') or p.name=='environment.freeze.txt'))+sorted((PROJECT/'simplevla/harness_v4').glob('*.py'))
    from .deployment import HOST, PATHS
    if HOST or PATHS:
        paths += [PROJECT/'simplevla/rl/services.py']
        paths += sorted((PROJECT/'simplevla/eval').glob('*.py'))
    from .deployment import LOCATIONS
    if LOCATIONS.get('benchmark') == 'robocasa365':
        paths += sorted(p for p in (PROJECT/'simplevla/robocasa').rglob('*') if p.suffix in ('.py','.txt'))
        paths += sorted((PROJECT/'configs/robocasa').glob('*.json'))
    changed=subprocess.check_output(['git','-C',str(VERL),'diff','--binary'])
    h=hashlib.sha256(changed)
    for p in paths:h.update(str(p.relative_to(PROJECT)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def numerical_contract(c):
    return dict(model=OmegaConf.to_container(c.actor_rollout_ref.model,resolve=True),
                actor=OmegaConf.to_container(c.actor_rollout_ref.actor,resolve=True),
                rollout=OmegaConf.to_container(c.actor_rollout_ref.rollout,resolve=True),
                algorithm=OmegaConf.to_container(c.algorithm,resolve=True),
                dp=c.trainer.n_gpus_per_node,envs=c.simplevla.envs,
                comparison_reference_run=c.simplevla.get('comparison_reference_run') or c.simplevla.get('group_identity_namespace'),
                pi_gpu=c.simplevla.pi_gpu,sam_gpu=c.simplevla.sam_gpu,render_gpus=list(c.simplevla.render_gpus),
                egl_library_path=c.simplevla.egl_library_path)


def space(c,required=None):
    roots=[Path(p) for p in c.simplevla.get('storage_scope',[str(WORK)])]
    used=sum(int(subprocess.check_output(['du','-sx','--block-size=1',str(p)],text=True).split()[0]) for p in roots if p.exists())
    parents=[]
    for p in roots:
        while not p.exists():p=p.parent
        parents.append(p)
    free=min(shutil.disk_usage(p).free for p in parents)
    budget=int(c.simplevla.project_budget_bytes)-used
    need=int(required if required is not None else c.simplevla.checkpoint_estimated_bytes)
    report=dict(filesystem_free_bytes=free,project_used_bytes=used,project_remaining_bytes=budget,
                required_bytes=need,reserve_bytes=int(c.simplevla.min_free_gib)*2**30)
    if min(free,budget)<need+report['reserve_bytes']:
        raise RuntimeError(f'Checkpoint storage budget is insufficient: {report}')
    return report


def inventory(c):
    names=['torch','transformers','vllm','numpy','ray','torchdata','tensordict','hydra-core',
           'swanlab','triton','flash-attn','flash-linear-attention','causal-conv1d','flashinfer-python']
    versions={}
    for name in names:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]=None
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used',
                                '--format=csv,noheader'],text=True).splitlines()
    device_rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,compute_cap,driver_version',
        '--format=csv,noheader'],text=True).splitlines()
    hardware=[dict(zip(('index','name','compute_capability','driver_version'),(x.strip() for x in row.split(','))))
              for row in device_rows if int(row.split(',')[0]) in c.simplevla.gpus]
    from .runtime import kernel_dispatch,verify_environment
    environment=verify_environment()
    return dict(versions=versions,gpus=gpu,hardware=hardware,source_fingerprint=source_fingerprint(),environment=environment,
                training_kernels=dict(dispatch=kernel_dispatch(),attention=c.actor_rollout_ref.model.override_config.attn_implementation,
                    packing=False,compile=False),
                rollout_kernels=dict(engine='vLLM',tp=4,gdn='vLLM Triton',
                    prefix_cache=c.actor_rollout_ref.rollout.enable_prefix_caching,
                    chunked_prefill=c.actor_rollout_ref.rollout.enable_chunked_prefill,
                    cuda_graph=not c.actor_rollout_ref.rollout.enforce_eager),
                verl_head=subprocess.check_output(['git','-C',str(VERL),'rev-parse','HEAD'],text=True).strip(),
                model_config_sha256=digest(Path(c.actor_rollout_ref.model.path)/'config.json'))


def preflight(c,out,reuse_existing_infra=False):
    inv=inventory(c);write_json(out/'kernel_manifest.json',inv)
    if inv['verl_head']!=VERL_SHA:raise RuntimeError('Reference version drift')
    acceptance=out/'acceptance/gates.json'
    gates=json.loads(acceptance.read_text()) if acceptance.exists() else {}
    qualified = all(gates.get(k)=='passed' for k in ['G1','G2','G3','G4'])
    if c.simplevla.get('benchmark') == 'robocasa365':
        from simplevla.robocasa.rl.acceptance import verify_gates
        qualified = verify_gates(c, gates)
    if reuse_existing_infra:
        qualified = qualified or (
            c.simplevla.get('deployment') == 'a800-2b-round2-gpu0123' and
            gates.get('validation_mode') == 'current_core_established_a800_infra' and
            gates.get('G1') == gates.get('G2') == 'passed' and
            gates.get('G3') == 'tp4_passed_tools_reused' and
            gates.get('G4') == 'native_component_restore_passed' and
            gates.get('tested_micros') == [c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu])
    if gates.get('source_fingerprint')!=inv['source_fingerprint'] or not qualified:
        raise RuntimeError('Online update requires G1–G4 runtime acceptance for this source fingerprint; see acceptance/')
    if gates.get('environment')!=inv['environment'] or gates.get('versions')!=inv['versions'] or gates.get('model_config_sha256')!=inv['model_config_sha256']:
        raise RuntimeError('Dependency versions or model configuration differ from acceptance')
    if gates.get('hardware')!=inv['hardware']:
        raise RuntimeError('GPU architecture or driver differs from the accepted deployment')
    if gates.get('numerical_contract')!=numerical_contract(c):
        raise RuntimeError('Configuration differs from validated micro-batch/kernel/offload/topology contract')
    for evidence in gates.get('evidence',[]):
        if digest(out/'acceptance'/evidence['path'])!=evidence['sha256']:
            raise RuntimeError('Acceptance evidence changed')
    from .comparison import verify_baseline
    verify_baseline(c,out)
    copies = 2
    if c.simplevla.get('checkpoint_policy') == 'async_raw_each_step_latest_only':
        pointer = Path(c.trainer.default_local_dir) / 'latest_checkpointed_iteration.txt'
        if pointer.exists():
            copies = 0 if int(pointer.read_text()) == c.trainer.total_training_steps else 1
    required = copies * int(c.simplevla.checkpoint_estimated_bytes)
    if copies:
        required += int(c.simplevla.inference_estimated_bytes)
    write_json(out/'storage_preflight.json', space(c,required))
