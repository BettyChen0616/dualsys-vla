"""Native Ray/FSDP4/vLLM TP4 startup, exact transport, probability and weight-sync probes."""
import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import ray
import torch
from PIL import Image
from verl.trainer.main_ppo import TaskRunner,run_ppo
from verl.trainer.ppo.ray_trainer import Role
from verl.single_controller.ray import RayWorkerGroup
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.trainer_adapter import H1Trainer
from simplevla.rl_verl.worker import PhaseWorker
from simplevla.rl_verl.agent_loop import H1Worker
from simplevla.rl_verl.batch import flatten
from simplevla.rl_verl.contracts import write_json
from .fixtures import load


class ProbeTrainer(H1Trainer):
    def fit(self):
        out=Path(self.config.simplevla.run_dir)/'acceptance'
        groups=self.config.data.train_batch_size
        n=self.config.actor_rollout_ref.rollout.n
        total=groups*n
        replicas=self.llm_server_manager.get_replicas()
        assert len(replicas)==1,len(replicas)
        self.checkpoint_manager.update_weights(0)
        self.actor_rollout_wg.set_actor_device('cpu')
        if self.config.simplevla.get('benchmark') == 'robocasa365':
            from simplevla.robocasa.rl.acceptance import online_smoke
            online_smoke(self, out)
        rows=load(self.processor)
        worker=H1Worker(self.config,self.llm_server_manager.get_client(),0)
        async def sample():
            async def one(i):
                row=rows[(i//n)%len(rows)]
                body=dict(model='native',messages=row['messages'],tools=row['tools'],tool_choice='auto',max_tokens=768,
                          temperature=.6,top_p=1.,chat_template_kwargs={'enable_thinking':False})
                _,decision=await worker.generate(dict(body=body,images=row['images'],context=row['context']),
                    dict(policy_version=0,group_uid=f'g{i//n}',trial_index=i%n,trajectory_uid=f't{i}'),0)
                return decision
            return await asyncio.gather(*(one(i) for i in range(total)))
        decisions=asyncio.run(sample())
        write_json(out/'hybrid_native_generations.json',decisions)
        self.checkpoint_manager.sleep_replicas()
        self.actor_rollout_wg.set_actor_device('cuda')
        trajectories=[dict(group_uid=f'g{i//n}',trajectory_uid=f't{i}',trial_index=i%n,policy_version=0,
                reward=float(i%3==0),result={'valid':True,'success_at_stop':i%3==0},decisions=[decisions[i]])
                      for i in range(total)]
        batch=flatten(trajectories,groups,n,0,self.tokenizer.pad_token_id,mini=total)
        batch.meta_info['temperature']=.6
        old,mfu=self._compute_old_log_prob(batch)
        differences=(old.batch['old_log_probs']-batch.batch['rollout_log_probs'])[batch.batch['response_mask'].bool()].abs()
        result=dict(model=self.config.actor_rollout_ref.model.path,replicas=1,dp=4,tp=4,groups=groups,n=n,rows=total,mae=differences.mean().item(),
                    p99=differences.quantile(.99).item(),max_abs=differences.max().item())
        result['passed']=result['mae']<=.01 and result['p99']<=.05
        write_json(out/'hybrid_probability.json',result)
        print(result,flush=True)
        assert result['passed'],'Native vLLM versus FSDP response probability mismatch'
        # Repeat native weight broadcast after a full sleep/CPU/CUDA cycle.
        self.checkpoint_manager.update_weights(0)
        self.actor_rollout_wg.set_actor_device('cpu')
        replay=asyncio.run(sample())
        write_json(out/'hybrid_replay_generations.json',replay)
        self.checkpoint_manager.sleep_replicas()
        self.actor_rollout_wg.set_actor_device('cuda')
        replay_trajectories=[dict(group_uid=f'g{i//n}',trajectory_uid=f't{i}',trial_index=i%n,policy_version=0,
            reward=float(i%3==0),result={'valid':True,'success_at_stop':i%3==0},decisions=[replay[i]]) for i in range(total)]
        replay_batch=flatten(replay_trajectories,groups,n,0,self.tokenizer.pad_token_id,mini=total)
        replay_batch.meta_info['temperature']=.6
        replay_old,_=self._compute_old_log_prob(replay_batch)
        error=(replay_old.batch['old_log_probs']-replay_batch.batch['rollout_log_probs'])[replay_batch.batch['response_mask'].bool()].abs()
        unchanged,_=self._compute_old_log_prob(batch)
        source_exact=torch.equal(old.batch['old_log_probs'],unchanged.batch['old_log_probs'])
        sync=dict(passed=source_exact and error.mean().item()<=.01 and error.quantile(.99).item()<=.05,
            source_probabilities_exact=source_exact,
            seeded_responses_equal=sum(a['response_ids']==b['response_ids'] for a,b in zip(decisions,replay)),
            responses=total,groups=groups,n=n,replicas=1,tp=4,mae=error.mean().item(),p99=error.quantile(.99).item(),max_abs=error.max().item())
        write_json(out/'hybrid_sync.json',sync)
        assert sync['passed'],'Native weight broadcast changed the source or failed probability alignment'
        old.batch.pop('entropys',None)
        batch=batch.union(old)
        # Controlled advantages exercise nonzero gradients; this is a numerical
        # probe on frozen real observations, not a simulator reward evaluation.
        batch.batch['advantages']=torch.tensor([1.,-1.,0.,.5]*(total//4))[:,None]*batch.batch['response_mask']
        self.global_steps=1
        updated=self._update_actor(batch)
        from verl.utils.metric import reduce_metrics
        write_json(out/'hybrid_update.json',dict(passed=True,scope=f'{total} frozen multimodal prompts, controlled advantages',
            groups=groups,n=n,micro=self.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,metrics=reduce_metrics(updated.meta_info['metrics'])))

class Runner(TaskRunner):
    trainer_cls=ProbeTrainer
    def add_actor_rollout_worker(self,config):
        worker = PhaseWorker
        if config.simplevla.get('benchmark') == 'robocasa365':
            from simplevla.robocasa.rl.worker import RoboCasaWorker
            worker = RoboCasaWorker
        self.role_worker_mapping[Role.ActorRollout]=ray.remote(worker)
        self.mapping[Role.ActorRollout]='global_pool'
        return worker,RayWorkerGroup


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='qwen35-fast-probe');p.add_argument('--model-path');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--rollout-n',type=int,default=4);p.add_argument('overrides',nargs='*');args=p.parse_args()
    c=build(args.run_id,total_steps=1,batch_size=args.batch_size,rollout_n=args.rollout_n,overrides=args.overrides)
    if args.model_path:c.actor_rollout_ref.model.path=args.model_path
    c.trainer.logger=['console']
    c.ray_kwargs.ray_init.include_dashboard=False
    c.ray_kwargs.ray_init.object_store_memory=4*2**30
    try:run_ppo(c,task_runner_class=ray.remote(num_cpus=1)(Runner))
    finally:ray.shutdown()

if __name__=='__main__':main()
