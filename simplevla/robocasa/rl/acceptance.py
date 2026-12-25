"""Current-weight tests plus explicitly scoped reuse of unchanged A800 kernels."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from simplevla.rl_verl.contracts import digest, write_json

MODE = 'robocasa_current_native_update_restore_established_kernels'
CORE = ['simplevla/rl_verl/worker.py','simplevla/rl_verl/batch.py',
        'simplevla/rl_verl/trainer_adapter.py','simplevla/rl_verl/async_checkpoint.py',
        'simplevla/rl_verl/checkpoint_io.py','simplevla/rl_verl/continuation/worker.py',
        'simplevla/rl_verl/continuation/state.py','simplevla/rl_verl/continuation/checkpoint.py']


def established(config):
    from simplevla.rl_verl.configuration import PROJECT, VERL
    from simplevla.rl_verl.deployment import LOCATIONS
    previous=Path(LOCATIONS['established_acceptance'])
    source=Path(LOCATIONS['established_source'])
    gates=json.loads((previous/'gates.json').read_text())
    if any(gates.get(k)!='passed' for k in ('G1','G2','G3','G4')):
        raise RuntimeError('Established A800 acceptance is incomplete')
    for item in gates['evidence']:
        if digest(previous/item['path'])!=item['sha256']:
            raise RuntimeError(f'Established evidence changed: {item["path"]}')
    checked={}
    for name in CORE:
        if digest(PROJECT/name)!=digest(source/name):
            raise RuntimeError(f'Numerical/checkpoint implementation differs: {name}')
        checked[name]=digest(PROJECT/name)
    for old in (source/'code/verl/verl').rglob('*.py'):
        name=old.relative_to(source/'code/verl')
        if digest(old)!=digest(VERL/name):
            if str(name) != 'verl/utils/fsdp_utils.py':
                raise RuntimeError(f'Established verl implementation differs: {name}')
            expected = old.read_text().replace(
                '    assert model._is_root, "Only support root model offloading to CPU"\n',
                '    assert model._is_root, "Only support root model offloading to CPU"\n'
                '    # Finish CUDA work before moving shard storage; CPU ownership is immediate.\n'
                '    get_torch_device().synchronize()\n', 1).replace(
                'handle.flat_param_to(torch.device("cpu"), non_blocking=True)',
                'handle.flat_param_to(torch.device("cpu"), non_blocking=False)', 1)
            if (VERL/name).read_text() != expected:
                raise RuntimeError('Unexpected change beyond the tested blocking model offload')
    return gates, dict(path=str(previous/'gates.json'),sha256=digest(previous/'gates.json'),
                       reused_scope='independent kernel and full-gradient oracles on the same Qwen3.5-4B architecture',
                       unchanged_core=checked, phase_offload='blocking CPU model copy; current four-rank restore retested')


def online_smoke(trainer, out):
    from simplevla.rl_verl.agent_loop import H1Worker
    from .services import RoboCasaServices
    from .dataset import RoboCasaDataset
    dataset=RoboCasaDataset(trainer.config.data.train_files,config=trainer.config.data)
    index=next(i for i,r in enumerate(dataset.cells) if r['task_name']=='OpenDrawer')
    cell=dataset[index]['extra_info']['cell']
    worker=H1Worker(trainer.config,trainer.llm_server_manager.get_client(),0)
    directory=out/'online-smoke'
    service=RoboCasaServices(trainer.config.simplevla,out/'tool-services')
    # Tool actions and state-hash check run before native multimodal sampling.
    service.start()
    try:
        job=dict(cell=cell,group_uid='robocasa-smoke',trial_index=0,
                 trajectory_uid='robocasa-smoke-trial-0',policy_version=0,out=str(directory))
        result=asyncio.run(worker.run(job))
        assert result['result']['valid'] and result['decisions']
        write_json(out/'online_smoke.json',dict(passed=True,cell=cell,
            result=result['result'],turns=len(result['decisions']),
            tools=[d['completion']['choices'][0]['message']['tool_calls'] for d in result['decisions']]))
    finally:
        service.close()


def verify_gates(c, gates):
    expected = (gates.get('validation_mode') == MODE and
                gates.get('current_model_native_update') == 'passed' and
                gates.get('current_model_async_restore') == 'passed' and
                gates.get('robocasa_native_episode') == 'passed' and
                gates.get('independent_kernel_oracles') == 'reused_identical_implementation' and
                gates.get('tested_micros') == [4] and gates.get('formal_batch') == [32,8])
    if not expected:
        raise RuntimeError('RoboCasa-specific current-weight/online acceptance incomplete')
    established(c)
    return True


def seal(c):
    from simplevla.rl_verl.preflight import inventory,numerical_contract
    out=Path(c.simplevla.run_dir)/'acceptance'
    previous, reused=established(c)
    evidence=[reused]
    def read(name):
        path=out/name
        value=json.loads(path.read_text())
        evidence.append(dict(path=name,sha256=digest(path)))
        return value
    for name in ('hybrid_probability.json','hybrid_sync.json','hybrid_update.json','online_smoke.json',
                 'matched_fsdp/inference_export.json'):
        row=read(name)
        assert row['passed'],name
        if name.startswith('hybrid_'):assert (row['groups'],row['n'])==(32,8)
        if name=='hybrid_update.json':assert row['micro']==4
    for rank in range(4):
        row=read(f'matched_fsdp/fsdp-rank{rank}.json')
        assert row['finite_fp32_updates'] and row['phase_and_checkpoint_exact'] and row['async_native_checkpoint']
    inv=inventory(c)
    assert inv['environment']==previous['environment'],'Established numerical runtime changed'
    assert inv['hardware']==previous['hardware'],'Established GPU/driver changed'
    assert inv['model_config_sha256']==previous['model_config_sha256'],'Established model architecture changed'
    # The architecture, head precision and kernels are unchanged; model-specific
    # updates, TP4 probabilities and restore are rerun above at the actual epoch12 weights.
    old=previous['numerical_contract']
    current=numerical_contract(c)
    assert current['actor']==old['actor'],'Established optimizer/precision recipe changed'
    for key in ('strategy','fsdp_config','optim'):
        assert current['actor'][key]==old['actor'][key]
    gates=dict(validation_mode=MODE,environment=inv['environment'],hardware=inv['hardware'],
        versions=inv['versions'],model_config_sha256=inv['model_config_sha256'],
        source_fingerprint=inv['source_fingerprint'],numerical_contract=current,evidence=evidence,
        tested_micros=[4],formal_batch=[32,8],current_model_native_update='passed',
        current_model_async_restore='passed',robocasa_native_episode='passed',
        independent_kernel_oracles='reused_identical_implementation',
        full_online_round='pending_first_formal_step',full_online_resume='pending',
        not_repeated=['independent HF full-gradient oracle','standalone FLA/causal-conv kernel oracle'],
        runtime_checks=['initial state before action','complete valid GRPO groups','finite gradients',
                        'FP32 masters','updated TP4 probability probes','durable checkpoint rotation'])
    write_json(out/'gates.json',gates)
    write_json(out.parent/'kernel_manifest.json',inv)
    return gates


def main():
    from simplevla.rl_verl.configuration import build
    from simplevla.rl_verl.host_entry import require_idle
    from simplevla.rl_verl.preflight import space
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True)
    p.add_argument('--seal-only',action='store_true')
    args=p.parse_args();c=build(args.run_id)
    out=Path(c.simplevla.run_dir)/'acceptance'
    if args.seal_only:
        seal(c);return
    require_idle()
    out.mkdir(parents=True,exist_ok=False)
    previous,reused=established(c)
    write_json(out/'reuse_scope.json',reused)
    write_json(out/'storage.json',space(c,2*c.simplevla.checkpoint_estimated_bytes+c.simplevla.inference_estimated_bytes))
    ckpt=Path(c.trainer.default_local_dir)/'acceptance-state'
    export=Path(c.trainer.default_local_dir)/'acceptance-export'
    env={**os.environ,'SIMPLEVLA_RL_ACCEPTANCE_CHECKPOINT':str(ckpt)}
    py=sys.executable
    stages=[
      ('contracts',[py,'-m','pytest','simplevla/robocasa/rl/test_contracts.py','-q','--junitxml',str(out/'contracts.xml')]),
      ('fsdp',[py,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','-m',
               'simplevla.rl_verl.acceptance.fsdp','--out',str(out/'matched_fsdp'),
               '--async-checkpoint','--export-dir',str(export/'actor')]),
      ('hybrid',[py,'-m','simplevla.rl_verl.acceptance.hybrid','--run-id',args.run_id,'--batch-size','32','--rollout-n','8'])]
    try:
        for name,cmd in stages:
            write_json(out/'stage.json',dict(stage=name,state='running',passed=False))
            with (out/f'{name}.log').open('x') as stream:
                subprocess.run(cmd,cwd=c.simplevla.project_root,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        seal(c)
        write_json(out/'stage.json',dict(stage='current_model_and_robocasa_complete',state='completed',passed=True))
        # These are disposable acceptance snapshots, never published recovery points.
        for path in (ckpt,export):
            if path.exists():shutil.rmtree(path)
    except BaseException as exc:
        write_json(out/'stage.json',dict(stage=name,state='failed',passed=False,error=repr(exc)))
        raise


if __name__=='__main__':main()
