"""Compare the updated native TP4 policy with its FSDP source before committing."""
import asyncio
from pathlib import Path
from .agent_loop import H1Worker
from .batch import flatten
from .contracts import write_json
from .acceptance.fixtures import load


def verify(trainer,directory=None):
    step=trainer.global_steps
    out=Path(directory) if directory is not None else Path(trainer.config.simplevla.run_dir)/f'policy-probes/step-{step:06d}'
    out.mkdir(parents=True,exist_ok=False)
    trainer.checkpoint_manager.update_weights(step)
    trainer.actor_rollout_wg.set_actor_device('cpu')
    worker=H1Worker(trainer.config,trainer.llm_server_manager.get_client(),0)
    rows=load(trainer.processor)
    async def generate():
        records=[]
        for i,row in enumerate(rows):
            body=dict(model='native',messages=row['messages'],tools=row['tools'],tool_choice='auto',max_tokens=768,
                temperature=.6,top_p=1.,chat_template_kwargs={'enable_thinking':False})
            _,decision=await worker.generate(dict(body=body,images=row['images'],context=row['context']),
                dict(policy_version=step,group_uid=f'probe-{i}',trial_index=0,trajectory_uid=f'probe-{step}-{i}'),0)
            records.append(decision)
        return records
    try:decisions=asyncio.run(generate())
    finally:
        trainer.checkpoint_manager.sleep_replicas()
        trainer.actor_rollout_wg.set_actor_device('cuda')
    write_json(out/'generations.json',decisions)
    trajectories=[dict(group_uid=f'g{i//8}',trajectory_uid=f't{i}',trial_index=i%8,policy_version=step,
        reward=0.,result={'valid':True,'success_at_stop':False},decisions=[decisions[i%6]]) for i in range(16)]
    batch=flatten(trajectories,2,8,step,trainer.tokenizer.pad_token_id)[:16]
    batch.meta_info['temperature']=.6
    old,_=trainer._compute_old_log_prob(batch)
    errors=(old.batch['old_log_probs']-batch.batch['rollout_log_probs'])[batch.batch['response_mask'].bool()].abs()
    result=dict(policy_version=step,replicas=len(trainer.llm_server_manager.get_replicas()),tp=4,
        mae=errors.mean().item(),p99=errors.quantile(.99).item(),max_abs=errors.max().item())
    result['passed']=result['replicas']==1 and result['mae']<=.01 and result['p99']<=.05
    write_json(out/'result.json',result)
    if not result['passed']:raise RuntimeError(f'Updated policy synchronization failed: {result}')
    return result
