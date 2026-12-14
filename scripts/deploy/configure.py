#!/usr/bin/env python3
"""Generate local paths and experiment settings; never starts a service or training."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False)+'\n'
    if path.exists() and path.read_text() != content:
        raise RuntimeError(f'Configuration differs: {path}; choose a fresh --out')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['3090', 'a800'], default=(ROOT/'deployment/default-profile').read_text().strip())
    p.add_argument('--store', required=True, type=Path)
    p.add_argument('--cuda-home', required=True, type=Path)
    p.add_argument('--out', type=Path, default=ROOT/'.local/deployment')
    p.add_argument('--rl-model', required=True, type=Path)
    p.add_argument('--sft-data', required=True, type=Path)
    p.add_argument('--sft-base', type=Path)
    p.add_argument('--train-python', type=Path)
    p.add_argument('--sft-python', type=Path)
    p.add_argument('--pi-checkpoint', type=Path)
    p.add_argument('--egl-library-path', type=Path, default=Path('/usr/lib/x86_64-linux-gnu'))
    p.add_argument('--egl-vendor-file', type=Path, default=Path('/usr/share/glvnd/egl_vendor.d/10_nvidia.json'))
    p.add_argument('--allow-legacy-task-holdout', action='store_true', help='Explicit SFT554 compatibility; evaluation initial states remain forbidden')
    a = p.parse_args()
    store, out = a.store.resolve(), a.out.resolve()
    hardware = json.loads((ROOT/f'deployment/{a.profile}.json').read_text())
    # Preserve the venv interpreter path: resolving its symlink bypasses pyvenv.cfg.
    py = (a.train_python or store/'envs/train/bin/python').absolute()
    sftpy = (a.sft_python or (store/'envs/sft-a800/bin/python' if a.profile == 'a800' else py)).absolute()
    envpy = store/'envs/rpent/bin/python'
    data = a.sft_data.resolve()
    if not data.is_file():
        raise ValueError('Materialize the SFT JSONL and images before generating settings')
    rlbank = store/'data/rl840'
    sam = store/'models/sam3/sam3.pt'
    pi = (a.pi_checkpoint or store/'cache/openpi/openpi-assets/checkpoints/pi05_libero').resolve()
    common = dict(model=str(a.rl_model.resolve()), manifest=str(rlbank/'manifest.tsv'),
                  storage=str(store), checkpoints=str(store/'ckpt'), verl=str(ROOT/'code/verl'),
                  python=str(py), cuda_home=str(a.cuda_home.resolve()), env_python=str(envpy),
                  openpi_root=str(ROOT/'openpi'), pi_checkpoint=str(pi), sam_checkpoint=str(sam),
                  egl_library_path=str(a.egl_library_path.resolve()),
                  runtime_lock=str(out/'runtime-lock.json'), fixture_source=str(data), fixture_format='sft',
                  cache=str(store/'cache/rl-runtime'), evaluation_manifests=[
                      dict(path=str(rlbank/'evaluation/libero160.tsv'), sha256='512af63b1ac5e14acaac1b60dba222c3bc77d17828967eb6c3b2a93f802b2030'),
                      dict(path=str(rlbank/'evaluation/libero_pro800.tsv'), sha256='22b986ac33ca64f7ece100ef2c9f73bbd53023fd9e2723d164eacbf45294150f')])
    if a.profile == '3090':
        common.update(name='roilab201-four-3090', gpus=[0,1,2,3], envs=32, vllm_memory_fraction=.30, protected_runs=[])
    write(out/'rl.json', common)
    run = store/f'runs/sft-{a.profile}'
    sft = dict(name=f'qwen35-{hardware["model_size"]}', out=str(run),
               base_model=str((a.sft_base or store/f'models/Qwen3.5-{hardware["model_size"]}').resolve()),
               data=str(data), data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
               validation=common['evaluation_manifests'][0]['path'],
               allow_legacy_task_holdout=a.allow_legacy_task_holdout,
               token_audit=str(out/'token-audit.json'), checkpoint_dir=str(store/f'ckpt/sft-{a.profile}'),
               epochs=hardware['sft_epochs'], train_gpus=hardware.get('sft_gpus',[0,1,2,3]), train_python=str(sftpy), seed=42,
               deepspeed_config=str(ROOT/('simplevla/sft/configs/ds_z2_small.json' if a.profile=='3090' else 'simplevla/sft/configs/ds_z3.json')),
               optimizer=dict(accumulation=hardware['sft_accumulation'], learning_rate=1e-5, warmup_ratio=.05),
               triton_cache=str(store/f'cache/triton-sft-{a.profile}'), stop_files=[str(run/'STOP')],
               keep_models=hardware['sft_epochs'], followups=[],
               evaluation=dict(python=str(envpy), vllm_python=str(py), planner_gpus=[0,1],
                               render_gpus=[2], sam_gpu=3, pi_gpu=3, sam_checkpoint=str(sam),
                               openpi_root=str(ROOT/'openpi'), pi_checkpoint=str(pi),
                               vllm_port=19700, sam_port=19714, pi_port=19721))
    if a.profile == 'a800':
        sft['recipe'] = 'a800-sft554'
        sft['optimizer']['name'] = hardware['sft_optimizer']
        sft['evaluation'].update(planner_gpus=[0], render_gpus=[0,1], sam_gpu=1, pi_gpu=1,
                                 vllm_port=18000, sam_port=18114, pi_port=18221)
    write(out/'sft.json', sft)
    teacher = store/'models/Qwen3.8-27B'
    collection = dict(model=str(teacher), pi_checkpoint=str(pi), sam_checkpoint=str(sam),
                      vllm_python=str(py), openpi_root=str(ROOT/'openpi'),
                      verification_path=str(out/'qwen38-verification.json'), smoke_dir=str(out/'runtime-smoke'),
                      storage_root=str(store/'runs/pro1600'),
                      egl_vendor_file=str(a.egl_vendor_file.resolve()),
                      planner_gpus=[0,1,2,3], sam_gpu=4, pi_gpu=4,
                      render_slots=[0,0,1,1,2,2,3,3]+[4]*8,
                      vllm_memory_utilization=.82, project_budget_bytes=300_000_000_000, min_free_gib=20)
    if a.profile == 'a800':
        collection.update(planner_gpus=[0], sam_gpu=1, pi_gpu=1, render_slots=[2]*16+[3]*16,
                          vllm_memory_utilization=.65)
    write(out/'collection.json', collection)
    write(out/'screening.json', dict(plan_gpu='0', sam_gpu='1', pi_gpu='1',
          render_gpus='2,3', train_gpus='0,1,2,3', gpu_memory_utilization=.70,
          project_budget_bytes=300_000_000_000))
    variables = dict(DUALSYS_ROOT=str(ROOT), DUALSYS_STORE=str(store), DUALSYS_CKPT_ROOT=str(store/'ckpt'),
                     DUALSYS_DEPLOYMENT=str(out), DUALSYS_PROFILE=a.profile, RPENT_PY=str(envpy),
                     TRAIN_PY=str(py), SFT_PY=str(sftpy), VLLM_PY=str(py), OPENPI_ROOT=str(ROOT/'openpi'),
                     PI_CHECKPOINT=str(pi), SAM_CHECKPOINT=str(sam), CUDA_HOME=str(a.cuda_home.resolve()),
                     HF_HOME=str(store/'cache/huggingface'), OPENPI_DATA_HOME=str(store/'cache/openpi'),
                     MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', TZ='Asia/Shanghai',
                     PYTHONPATH=f'{ROOT}/code/verl:{ROOT}:{ROOT}/rpent',
                     NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    variables['__EGL_VENDOR_LIBRARY_FILENAMES'] = collection['egl_vendor_file']
    mode = 'SIMPLEVLA_RL_HOST_CONFIG' if a.profile=='3090' else 'SIMPLEVLA_RL_PATHS'
    variables[mode] = str(out/'rl.json')
    lines = ['# Generated local configuration. Do not commit.', 'unset SIMPLEVLA_RL_HOST_CONFIG SIMPLEVLA_RL_PATHS']
    lines += [f'export {k}={shlex.quote(v)}' for k,v in variables.items()]
    if a.egl_library_path != Path('/usr/lib/x86_64-linux-gnu'):
        lines.append('export LD_LIBRARY_PATH='+shlex.quote(common['egl_library_path'])+'"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"')
    (out/'env.sh').write_text('\n'.join(lines)+'\n')
    print(f'source {shlex.quote(str(out/"env.sh"))}')


if __name__ == '__main__':
    main()
