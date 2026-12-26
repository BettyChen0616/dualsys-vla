"""Bounded sliding queue. Results keep input order; incomplete groups fail the round."""
import asyncio
from pathlib import Path
import time
import ray
from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.utils.ray_utils import auto_await
from .agent_loop import H1Worker
from .batch import flatten
from .contracts import write_json
from .services import ToolServices


class H1RolloutManager(AgentLoopManager):
    async def _init_agent_loop_workers(self):
        worker=ray.remote(num_cpus=1,max_concurrency=2)(H1Worker)
        self.agent_loop_workers=[worker.remote(self.config,self.llm_client,i)
                                 for i in range(self.config.simplevla.envs)]

    @auto_await
    async def generate_sequences(self,prompts):
        step=int(prompts.meta_info['global_steps'])
        n=self.config.actor_rollout_ref.rollout.n
        groups=self.config.data.train_batch_size
        if len(prompts)!=groups*n:raise ValueError(f'Expected {groups} complete rollout groups')
        if step == 1 and self.config.simplevla.get('benchmark') == 'robocasa365':
            from simplevla.robocasa.rl.recovery import recover_first_rollout
            restored = recover_first_rollout(self.config, prompts, int(self.model_config.get('pad_token_id', 0) or 0))
            if restored is not None:
                return restored
        queue=asyncio.Queue()
        results=[None]*len(prompts)
        root=Path(self.config.simplevla.run_dir)/f'rollouts/step-{step:06d}'
        # Never overwrite a completed/interrupted attempt on recovery.
        attempt=len(list(root.glob('attempt-*')))+1
        root=root/f'attempt-{attempt:03d}'
        root.mkdir(parents=True,exist_ok=False)
        for i in range(len(prompts)):queue.put_nowait(i)
        started=time.monotonic()
        active=0;peak=0;completed=0
        async def consume(worker):
            nonlocal active,peak,completed
            while not queue.empty():
                try:i=queue.get_nowait()
                except asyncio.QueueEmpty:return
                extra=prompts.non_tensor_batch['extra_info'][i]
                uid=str(prompts.non_tensor_batch['uid'][i]);trial=i%n
                job=dict(cell=extra['cell'],group_uid=uid,trial_index=trial,
                    trajectory_uid=f'{uid}-trial-{trial}',policy_version=step-1,
                    out=str(root/f'episode-{i:04d}'))
                active+=1;peak=max(peak,active)
                try:results[i]=await worker.run.remote(job)
                finally:active-=1
                completed+=1
                write_json(root/'progress.json',dict(completed=completed,total=len(prompts),active=active,peak=peak))
                print(f'[H1 rollout] step={step} completed={completed}/{len(prompts)} active={active}',flush=True)
        service_class = ToolServices
        if self.config.simplevla.get('benchmark') == 'robocasa365':
            from simplevla.robocasa.rl.services import RoboCasaServices
            service_class = RoboCasaServices
        services=service_class(self.config.simplevla,root/'services')
        tasks=[]
        try:
            await asyncio.to_thread(services.start)
            tasks=[asyncio.create_task(consume(w)) for w in self.agent_loop_workers]
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            await asyncio.gather(*(w.cancel.remote() for w in self.agent_loop_workers))
            await asyncio.to_thread(services.close)
        output=flatten(results,groups,n,step-1,int(self.model_config.get('pad_token_id',0) or 0),
                       dict(prompts.meta_info),mini=self.config.actor_rollout_ref.actor.ppo_mini_batch_size*n)
        output.meta_info['timing']={'h1_rollout':time.monotonic()-started}
        output.meta_info['vln_metrics']['rollout/peak_active_envs']=peak
        write_json(root/'summary.json',output.meta_info['vln_metrics'])
        return output
