"""Check the continuation, then launch only the accepted source on GPUs 0-3."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from .config import build, DEFAULT_RUN
from .checks import prepare, inherited_acceptance, validate_inventory, preflight
from ..contracts import write_json, digest
from ..preflight import inventory, source_fingerprint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default=DEFAULT_RUN)
    parser.add_argument('--accept',action='store_true');parser.add_argument('--resolve-only',action='store_true')
    args=parser.parse_args();c=build(args.run_id);out=prepare(c)
    lock=(out/'.train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.resolve_only: print(out/'resolved_config.json');return
    state=dict(pid=os.getpid(),mode='acceptance' if args.accept else 'training',status='running',
               started_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),gpus=[0,1,2,3])
    status_file=out/('acceptance/process.json' if args.accept else 'process.json')
    write_json(status_file,state)
    # Inventory precedes importing Ray (which exposes vendored distribution metadata).
    if args.accept:
        inv=inventory(c);validate_inventory(c,inv)
        write_json(out/'acceptance/inherited_numerical.json',inherited_acceptance(c))
        with (out/'acceptance/unit-tests.log').open('w') as log:
            subprocess.run([sys.executable,'-m','unittest','simplevla.rl_verl.continuation.test_continuation','-v'],
                           check=True,stdout=log,stderr=subprocess.STDOUT)
        from .schedule import build_schedule
        build_schedule(c)
        write_json(out/'acceptance/inventory.json',inv)
    else: preflight(c)
    import ray
    from verl.trainer.main_ppo import TaskRunner,run_ppo
    from verl.trainer.ppo.ray_trainer import Role
    from verl.single_controller.ray import RayWorkerGroup
    from .worker import ContinuationWorker
    from .trainer import ContinuationTrainer
    if args.accept:
        from .probe import ProbeTrainer
    class Runner(TaskRunner):
        trainer_cls=ProbeTrainer if args.accept else ContinuationTrainer
        def add_actor_rollout_worker(self,config):
            self.role_worker_mapping[Role.ActorRollout]=ray.remote(ContinuationWorker)
            self.mapping[Role.ActorRollout]='global_pool'
            return ContinuationWorker,RayWorkerGroup
    try:
        run_ppo(c,task_runner_class=ray.remote(num_cpus=1)(Runner))
        if args.accept:
            if source_fingerprint()!=inv['source_fingerprint']: raise RuntimeError('Source changed during acceptance')
            names=['inherited_numerical.json','unit-tests.log','schedule.json','inventory.json','resume.json',
                   'memory_sync.json','live_acceptance.json','eval-smoke/training_state_preserved.json','eval-smoke/preflight.json']
            write_json(out/'acceptance/gates.json',dict(passed=True,source_fingerprint=source_fingerprint(),
                parent_numerical_gates='inherited unchanged',new_orchestration='native GPU tests passed',
                evidence={name:digest(out/'acceptance'/name) for name in names}))
        else:
            latest=Path(c.trainer.default_local_dir)/'latest_checkpointed_iteration.txt'
            if not latest.exists() or int(latest.read_text())!=30: raise RuntimeError('Training returned before step 30 commit')
            for step in (10,20,30):
                status=json.loads((out/f'evaluations/step-{step:06d}/status.json').read_text())
                if status['stage']!='completed' or status['valid']!=960: raise RuntimeError('Boundary evaluation incomplete')
        state['status']='complete'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        ray.shutdown()
        state['ended_beijing']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        write_json(status_file,state)


if __name__=='__main__':main()
