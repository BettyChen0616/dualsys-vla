"""Four real H1 episodes through the native single TP4 replica and owned tools."""
import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
import time
import json
import math
import torch
import ray
from verl.trainer.main_ppo import TaskRunner,run_ppo
from verl.trainer.ppo.ray_trainer import Role
from verl.single_controller.ray import RayWorkerGroup
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.trainer_adapter import H1Trainer
from simplevla.rl_verl.worker import PhaseWorker
from simplevla.rl_verl.agent_loop import H1Worker
from simplevla.rl_verl.dataset import LiberoDataset
from simplevla.rl_verl.services import ToolServices
from simplevla.rl_verl.contracts import write_json

class ProbeTrainer(H1Trainer):
    def fit(self):
        c=self.config
        out=Path(c.simplevla.run_dir)/'acceptance/online-smoke'
        out.mkdir(parents=True,exist_ok=False)
        self.checkpoint_manager.update_weights(0)
        self.actor_rollout_wg.set_actor_device('cpu')
        cells=LiberoDataset(c.data.train_files).cells
        selected=[next(x for x in cells if x.suite==suite) for suite in ('libero_spatial','libero_object','libero_goal','libero_10')]
        services=ToolServices(c.simplevla,out/'services')
        workers=[H1Worker(c,self.llm_server_manager.get_client(),i) for i in range(4)]
        started=time.monotonic()
        async def run():
            try:
                await asyncio.to_thread(services.start)
                write_json(out.parent/'tools_smoke.json',dict(passed=True,pi_gpu=c.simplevla.pi_gpu,
                    sam_gpu=c.simplevla.sam_gpu,scope='owned PI/SAM health barriers plus four real episodes'))
                jobs=[dict(cell=asdict(cell),group_uid=f'smoke-{i}',trial_index=0,
                    trajectory_uid=f'smoke-{i}',policy_version=0,out=str(out/f'episode-{i}')) for i,cell in enumerate(selected)]
                results=await asyncio.gather(*(w.run(job) for w,job in zip(workers,jobs)))
                write_json(out/'trajectories.json',results)
                assert all(r['result']['valid'] and r['decisions'] for r in results)
                write_json(out/'result.json',dict(passed=True,episodes=4,seconds=time.monotonic()-started,
                    successes=sum(r['reward'] for r in results),turns=[len(r['decisions']) for r in results]))
            finally:
                await asyncio.gather(*(w.cancel() for w in workers))
                await asyncio.to_thread(services.close)
        asyncio.run(run())
        self.checkpoint_manager.sleep_replicas()
        self.actor_rollout_wg.set_actor_device('cuda')
        # Exercise native Ray update/metric plumbing with a small global mini=16.
        # Production uses the separately verified P13 layout with global mini=256.
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from verl.utils.metric import reduce_metrics
        from simplevla.rl_verl.batch import flatten
        from simplevla.rl_verl.sync_probe import verify
        from .fixtures import load
        rows=load(self.processor)
        trajectories=[dict(group_uid=f'g{i//8}',trajectory_uid=f't{i}',trial_index=i%8,policy_version=0,
            reward=float(i%3==0),result={'valid':True,'success_at_stop':i%3==0},decisions=[rows[i%6]]) for i in range(16)]
        batch=flatten(trajectories,2,8,0,self.tokenizer.pad_token_id)[:16]
        batch.meta_info['temperature']=.6
        old,_=self._compute_old_log_prob(batch);old.batch.pop('entropys');batch=batch.union(old)
        batch.batch['advantages']=torch.tensor([1.,-1.,0.,.5]*4)[:,None]*batch.batch['response_mask']
        previous_mini=c.actor_rollout_ref.actor.ppo_mini_batch_size
        c.actor_rollout_ref.actor.ppo_mini_batch_size=16//c.actor_rollout_ref.rollout.n
        try:updated=RayPPOTrainer._update_actor(self,batch)
        finally:c.actor_rollout_ref.actor.ppo_mini_batch_size=previous_mini
        metrics=reduce_metrics(updated.meta_info['metrics'])
        assert all(math.isfinite(float(metrics[k])) for k in ['actor/grad_norm','actor/pg_loss','actor/entropy_loss'])
        self.global_steps=1
        probe=verify(self,out/'updated-policy')
        write_json(out/'native_update.json',dict(passed=True,metrics=metrics,probe=probe,
            precision=self.actor_rollout_wg.precision_report()))

class Runner(TaskRunner):
    trainer_cls=ProbeTrainer
    def add_actor_rollout_worker(self,config):
        self.role_worker_mapping[Role.ActorRollout]=ray.remote(PhaseWorker)
        self.mapping[Role.ActorRollout]='global_pool'
        return PhaseWorker,RayWorkerGroup

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='qwen35-fast-probe');a=p.parse_args()
    c=build(a.run_id,total_steps=1,batch_size=8,rollout_n=4);c.trainer.logger=['console']
    try:run_ppo(c,task_runner_class=ray.remote(num_cpus=1)(Runner))
    finally:ray.shutdown()
