"""Run numerical gates for the selected hardware profile and exact batch contract."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from simplevla.rl_verl.contracts import write_json
from simplevla.rl_verl.deployment import HOST
from .scope import gradient_micros


def run(c):
    micro = 1 if HOST else 4
    if c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu != micro:
        raise ValueError(f'This acceptance runner requires micro={micro}')
    out=Path(c.simplevla.run_dir)/'acceptance'
    out.mkdir(parents=True,exist_ok=False)
    ckpt=Path(c.trainer.default_local_dir)/'acceptance-state'
    export=Path(c.trainer.default_local_dir)/'acceptance-export/actor'
    env={**os.environ,'SIMPLEVLA_RL_ACCEPTANCE_CHECKPOINT':str(ckpt)}
    py=sys.executable
    single=[py,'-m']
    four=[py,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','-m']
    stages=[
        ('runtime',single+['simplevla.rl_verl.runtime']),
        ('contracts',single+['pytest','simplevla/rl_verl/test_deployment.py','simplevla/rl_verl/test_periodic.py',
          'simplevla/rl_verl/acceptance/test_contracts.py','simplevla/rl_verl/acceptance/test_cancellation.py',
          'simplevla/harness_v4/tests','-q','-k','not comparison_reuses_recorded_group_identity',
          '--junitxml',str(out/'contracts.xml')]),
        ('transport',single+['simplevla.rl_verl.acceptance.transport','--out',str(out/'transport.json')]),
        ('kernels',single+['simplevla.rl_verl.acceptance.kernel_oracle','--out',str(out/'kernels.json')]),
        ('forward',single+['simplevla.rl_verl.acceptance.forward','--out',str(out/'qwen35_forward.json')]),
        ('fp32-oracle',four+['simplevla.rl_verl.acceptance.fp32_oracle','--out',str(out/'fp32_oracle.json')]),
        ('fsdp',four+['simplevla.rl_verl.acceptance.fsdp','--out',str(out/'matched_fsdp'),
                     '--export-dir',str(export)]+(['--async-checkpoint'] if getattr(c.simplevla, 'checkpoint_policy', '').startswith('async_raw') else [])),
        *[(f'gradient-{m}',four+['simplevla.rl_verl.acceptance.full_gradient_oracle','--micro',str(m),
                              '--out',str(out/f'hf_oracle_micro{m}')]) for m in gradient_micros(c)],
        ('hybrid',single+['simplevla.rl_verl.acceptance.hybrid','--run-id',c.simplevla.run_id,
                        '--batch-size',str(c.data.train_batch_size),'--rollout-n',str(c.actor_rollout_ref.rollout.n)]),
        ('environment',single+['simplevla.rl_verl.acceptance.env_smoke','--run-id',c.simplevla.run_id]),
        ('recovery',four+['simplevla.rl_verl.acceptance.recovery','--out',str(out)]),
    ]
    for name,command in stages:
        write_json(out/'stage.json',{'stage':name,'passed':False,'state':'running'})
        try:
            with (out/f'{name}.log').open('x') as log:
                subprocess.run(command,env=env,cwd=c.simplevla.project_root,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
        except Exception as error:
            write_json(out/'stage.json',dict(stage=name,passed=False,state='failed',
                error=repr(error),returncode=getattr(error,'returncode',None)))
            raise
    shutil.copyfile(out/'matched_fsdp/inference_export.json',out/'inference_export.json')
    command=single+['simplevla.rl_verl.acceptance.seal','--run-id',c.simplevla.run_id,
                    '--micro',str(micro),'--batch-size',str(c.data.train_batch_size),'--rollout-n',str(c.actor_rollout_ref.rollout.n),'--total-steps',str(c.trainer.total_training_steps)]
    write_json(out/'stage.json',dict(stage='seal',passed=False,state='running'))
    try:
        with (out/'seal.log').open('x') as log:
            subprocess.run(command,env=env,cwd=c.simplevla.project_root,stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    except Exception as error:
        write_json(out/'stage.json',dict(stage='seal',passed=False,state='failed',
            error=repr(error),returncode=getattr(error,'returncode',None)))
        raise
    write_json(out/'stage.json',{'stage':'G1-G4_complete','passed':True,'state':'completed',
                               'online_round_and_resume':'pending actual two-step rollout'})


def main():
    import argparse
    from simplevla.rl_verl.configuration import build
    from simplevla.rl_verl.host_entry import require_idle
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--rollout-n', type=int, default=8)
    p.add_argument('--total-steps', type=int, default=30)
    p.add_argument('--micro-batch-size', type=int, choices=(1,) if HOST else (4,), default=1 if HOST else 4)
    a=p.parse_args()
    c=build(a.run_id, micro=a.micro_batch_size, total_steps=a.total_steps,
            batch_size=a.batch_size, rollout_n=a.rollout_n)
    require_idle(gpus=tuple(c.simplevla.gpus))
    run(c)


if __name__ == '__main__':
    main()
