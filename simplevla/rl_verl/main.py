"""Four-A800 entrypoint: resolve first, run explicitly after preflight."""
import argparse
import fcntl
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from omegaconf import OmegaConf
from .configuration import build
from .contracts import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',default='qwen35-fa2-four-a800')
    p.add_argument('--micro-batch-size',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--rollout-n',type=int,default=8)
    p.add_argument('--total-steps',type=int,default=30)
    p.add_argument('--cpu-offload',action='store_true',help='Phase-wise parameter and optimizer CPU offload; preserves FP32 gradient accumulation')
    p.add_argument('--pi-gpu',type=int,default=0)
    p.add_argument('--sam-gpu',type=int,default=1)
    p.add_argument('--render-gpus',default='2,3')
    p.add_argument('--resolve-only',action='store_true')
    p.add_argument('--reuse-established-a800-infra', action='store_true',
                   help='Use exact current-model core gates and reuse established A800 tool/sampler infrastructure')
    p.add_argument('overrides',nargs='*')
    args=p.parse_args()
    if args.cpu_offload:
        args.overrides.extend(['actor_rollout_ref.actor.fsdp_config.param_offload=true',
                               'actor_rollout_ref.actor.fsdp_config.optimizer_offload=true'])
    c=build(args.run_id,args.micro_batch_size,args.total_steps,args.pi_gpu,args.sam_gpu,
            tuple(map(int,args.render_gpus.split(','))),args.overrides,args.batch_size,args.rollout_n)
    out=Path(c.simplevla.run_dir);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.train.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('This run already has an active driver') from None
    resolved=OmegaConf.to_container(c,resolve=True)
    path=out/'resolved_config.json'
    committed=Path(c.trainer.default_local_dir)/'latest_checkpointed_iteration.txt'
    if committed.exists() and (not path.exists() or json.loads(path.read_text())!=resolved):
        raise RuntimeError('Committed run configuration differs; refusing to overwrite')
    write_json(path,resolved)
    from .deployment import HOST, PATHS
    # The sampler imports Ray. Verify the installed environment first, before
    # Ray can add its vendored packages to the import path.
    if not args.resolve_only:
        if 'swanlab' in c.trainer.logger:
            from .swanlab_tracking import require_account
            write_json(out/'swanlab_preflight.json', require_account(c.trainer.project_name))
        if PATHS:
            from .host_entry import require_idle
            require_idle(gpus=tuple(c.simplevla.gpus))
        from .preflight import preflight
        preflight(c,out,reuse_existing_infra=args.reuse_established_a800_infra)
    if PATHS and c.simplevla.get('benchmark') != 'robocasa365' and args.total_steps == 30 and args.batch_size == 32 and args.rollout_n == 8:
        from .continuation.schedule import build_schedule, check_historical_schedule
        schedule = build_schedule(c, preview=True)
        print('Historical A800 schedule SHA256', check_historical_schedule(schedule))
    if args.resolve_only:
        print(out/'resolved_config.json');return
    import ray
    from verl.trainer.main_ppo import TaskRunner,run_ppo
    from verl.trainer.ppo.ray_trainer import Role
    from verl.single_controller.ray import RayWorkerGroup
    from .trainer_adapter import H1Trainer
    from .worker import PhaseWorker
    if HOST or PATHS:
        from .host_trainer import HostTrainer as H1Trainer
        from .continuation.worker import ContinuationWorker as PhaseWorker
    if c.simplevla.get('benchmark') == 'robocasa365':
        from simplevla.robocasa.rl.worker import RoboCasaWorker as PhaseWorker
    class Runner(TaskRunner):
        trainer_cls=H1Trainer
        def add_actor_rollout_worker(self,config):
            self.role_worker_mapping[Role.ActorRollout]=ray.remote(PhaseWorker)
            self.mapping[Role.ActorRollout]='global_pool'
            return PhaseWorker,RayWorkerGroup
    state=dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),status='running')
    write_json(out/'process.json',state)
    try:
        run_ppo(c,task_runner_class=ray.remote(num_cpus=1)(Runner))
        if not committed.exists() or int(committed.read_text())!=args.total_steps:
            raise RuntimeError('Trainer returned before all requested outer steps were committed')
        state['status']='complete'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        ray.shutdown()
        state['ended_utc']=datetime.now(timezone.utc).isoformat()
        write_json(out/'process.json',state)


if __name__=='__main__':main()
