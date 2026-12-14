import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from .config import build, prepare
from ..contracts import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    c = build(args.run_id)
    out = prepare(c)
    with (out/'.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from .checks import prepare_acceptance, preflight
        if args.prepare:
            (out/'acceptance').mkdir(exist_ok=True)
            with (out/'acceptance/unit-tests.log').open('w') as log:
                subprocess.run([sys.executable, '-m', 'unittest',
                                'simplevla.rl_verl.queued.test_queued',
                                'simplevla.rl_verl.continuation.test_continuation', '-v'],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
            prepare_acceptance(c)
            print(out/'acceptance/gates.json')
            return
        preflight(c)
        from .queue import resources
        plan = json.loads((out/'queue_plan.json').read_text())
        ready, details = resources(plan)
        if not ready:
            print('GPUs became occupied during preflight:', details, flush=True)
            raise SystemExit(75)
        import ray
        from verl.trainer.main_ppo import TaskRunner, run_ppo
        from verl.trainer.ppo.ray_trainer import Role
        from verl.single_controller.ray import RayWorkerGroup
        from .trainer import FinalOnlyTrainer
        from .worker import EvaluationWorker
        class Runner(TaskRunner):
            trainer_cls = FinalOnlyTrainer
            def add_actor_rollout_worker(self, config):
                self.role_worker_mapping[Role.ActorRollout] = ray.remote(EvaluationWorker)
                self.mapping[Role.ActorRollout] = 'global_pool'
                return EvaluationWorker, RayWorkerGroup
        state = dict(pid=os.getpid(), status='running', gpus=[0,1,2,3],
                     started_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        write_json(out/'process.json', state)
        try:
            run_ppo(c, task_runner_class=ray.remote(num_cpus=1)(Runner))
            latest = Path(c.trainer.default_local_dir)/'latest_checkpointed_iteration.txt'
            if not latest.exists() or int(latest.read_text()) != 100:
                raise RuntimeError('Final recovery point not committed')
            for step in c.simplevla.evaluation_steps:
                status = json.loads((out/f'evaluations/step-{step:06d}/status.json').read_text())
                if status.get('stage') != 'completed' or status.get('valid') != 960:
                    raise RuntimeError(f'Evaluation incomplete at step {step}')
            state['status'] = 'complete'
        except BaseException as exc:
            state.update(status='failed', error=repr(exc))
            raise
        finally:
            ray.shutdown()
            state['ended_beijing'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
            write_json(out/'process.json', state)


if __name__ == '__main__':
    main()
