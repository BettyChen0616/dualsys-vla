"""Full BF16 Qwen micro4: unsharded HF gradient oracle versus native DP4 FSDP."""
import argparse
from functools import partial
import gc
import os
from pathlib import Path
import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoModelForImageTextToText
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.tokenizer import build_multimodal_processor_inputs
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.padding import no_padding_2_padding
from verl.workers.utils.losses import ppo_loss
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.batch import flatten
from simplevla.rl_verl.contracts import write_json
from .fixtures import load,reference_fp32_head
from .fsdp import prepare


def main(out,micro=4):
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
    torch.set_num_threads(4)
    c=build('full-gradient-oracle');mc=omega_conf_to_dataclass(c.actor_rollout_ref.model)
    ac=omega_conf_to_dataclass(c.actor_rollout_ref.actor);ac.optim.total_training_steps=30
    rows=load(mc.get_processor());local_rows=[rows[i%6] for i in range(rank*4,(rank+1)*4)]
    denominator=sum(len(rows[i%6]['response_ids']) for i in range(16))
    model=AutoModelForImageTextToText.from_pretrained(mc.path,dtype=torch.bfloat16,attn_implementation=c.actor_rollout_ref.model.override_config.attn_implementation).cuda().train()
    reference_fp32_head(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    # Independent HF reference at the selected micro shape (production is 4). Comparing a
    # single-row BF16 reference with a padded batch changes the floating-point
    # policy before PPO clipping; cross-micro drift is measured separately.
    oracle_grad={};old=[];advantages=[1.,-1.,0.,.5]
    mm_rows=[];images=[]
    for row in local_rows:
        row_images=[Image.open(e['path']).convert('RGB') for e in row['images']]
        images.extend(row_images)
        mm=build_multimodal_processor_inputs(mc.get_processor(),text=[row['raw_prompt']],images=row_images,mm_processor_kwargs={})
        mm_rows.append(mm)
    maximum=max(len(r['prompt_ids'])+len(r['response_ids']) for r in local_rows)
    ids=torch.zeros((4,maximum),dtype=torch.long,device='cuda')
    mask=torch.zeros_like(ids);pos=torch.zeros((4,4,maximum),dtype=torch.long,device='cuda')
    for i,row in enumerate(local_rows):
        seq=row['prompt_ids']+row['response_ids'];length=len(seq)
        ids[i,:length]=torch.tensor(seq,device='cuda');mask[i,:length]=1
        pos[:,i,:length]=torch.tensor(row['position_ids'],device='cuda')
    mm={'input_ids':ids,'attention_mask':mask,'position_ids':pos,
        'pixel_values':torch.cat([x['pixel_values'] for x in mm_rows]).cuda(),
        'image_grid_thw':torch.cat([x['image_grid_thw'] for x in mm_rows]).cuda()}
    for offset in range(0,4,micro):
        selected=local_rows[offset:offset+micro]
        maximum=max(len(r['prompt_ids'])+len(r['response_ids']) for r in selected)
        left=sum(len(r['images']) for r in local_rows[:offset])
        right=left+sum(len(r['images']) for r in selected)
        pixel_left=int(mm['image_grid_thw'][:left].prod(-1).sum())
        pixel_right=int(mm['image_grid_thw'][:right].prod(-1).sum())
        item={'input_ids':ids[offset:offset+micro,:maximum],
              'attention_mask':mask[offset:offset+micro,:maximum],
              'position_ids':pos[:,offset:offset+micro,:maximum],
              'pixel_values':mm['pixel_values'][pixel_left:pixel_right],
              'image_grid_thw':mm['image_grid_thw'][left:right]}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(**item,use_cache=False);loss=0
            for i,row in enumerate(selected):
                start=len(row['prompt_ids'])-1;length=len(row['response_ids'])
                logits=output.logits[i,start:start+length,:].float()/.6
                labels=torch.tensor(row['response_ids'],device='cuda')[:,None]
                logs=logits.log_softmax(-1).gather(-1,labels).squeeze(-1)
                old.append(logs.detach().float().cpu())
                loss=loss+(-(logs-logs.detach()).exp()*advantages[offset+i]).sum()/denominator
        loss.backward()
        for name,param in model.named_parameters():
            g=param.grad.detach().float().cpu() if param.grad is not None else torch.zeros_like(param,device='cpu',dtype=torch.float32)
            if name in oracle_grad:oracle_grad[name].add_(g)
            else:oracle_grad[name]=g
        model.zero_grad(set_to_none=True)
    for img in images:img.close()
    del output,logits,logs,loss,mm,mm_rows,images
    del model;gc.collect();torch.cuda.empty_cache()
    # Sum independent local HF gradients to the global valid-token mean.
    for name,grad in oracle_grad.items():
        gpu=grad.cuda();dist.all_reduce(gpu);oracle_grad[name]=gpu.cpu();del gpu
    torch.cuda.empty_cache();print(f'RANK {rank} HF ORACLE READY',flush=True)
    engine=FSDPEngineWithLMHead(mc,ac.fsdp_config,ac.optim,ac.checkpoint);engine.initialize()
    trajectories=[dict(group_uid=f'g{i//8}',trajectory_uid=f't{i}',trial_index=i%8,policy_version=0,
        reward=float(i%3==0),result={'valid':True,'success_at_stop':i%3==0},decisions=[rows[i%6]]) for i in range(16)]
    batch=flatten(trajectories,2,8,0,mc.tokenizer.pad_token_id)[:16][rank*4:(rank+1)*4]
    max_r=batch.batch['response_mask'].shape[1]
    batch.batch['old_log_probs']=torch.stack([torch.nn.functional.pad(x,(0,max_r-len(x))) for x in old])
    batch.batch['advantages']=torch.tensor(advantages)[:,None]*batch.batch['response_mask']
    with engine.eval_mode():
        td=prepare(batch,micro);output=engine.infer_batch(td,None)
        lp=no_padding_2_padding(output['model_output']['log_probs'],td).detach().cpu()
    difference=(lp-batch.batch['old_log_probs'])[batch.batch['response_mask'].bool()].abs()
    result={'micro':micro,'forward_mae':difference.mean().item(),'forward_p99':difference.quantile(.99).item(),'parameters':{}}
    with engine.train_mode():
        td=prepare(batch,micro);engine.optimizer_zero_grad();engine.forward_backward_batch(td,partial(ppo_loss,ac))
        for name,p in engine.module.named_parameters():
            prefix=name.replace('_fsdp_wrapped_module.','').removesuffix('_flat_param')
            ref=torch.cat([oracle_grad[prefix+fqn].flatten() for fqn in p._fqns])
            ref=torch.nn.functional.pad(ref,(0,p.numel()*4-ref.numel()))[rank*p.numel():(rank+1)*p.numel()]
            actual=p.grad.detach().cpu().double();ref=ref.double();norm=ref.norm().item();error=(actual-ref).norm().item()
            result['parameters'][name]={'ref_norm':norm,'actual_norm':actual.norm().item(),
                'relative_l2':error/max(norm,1e-12),'cosine':torch.nn.functional.cosine_similarity(actual,ref,dim=0).item(),
                'gradient_dtype':str(p.grad.dtype)}
    result['passed']=result['forward_mae']<=.01 and result['forward_p99']<=.05 and all(
        v['relative_l2']<.05 or v['ref_norm']<1e-8 for v in result['parameters'].values())
    write_json(Path(out)/f'full-gradient-oracle-rank{rank}.json',result)
    assert result['passed']
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--micro',type=int,choices=(1,2,4),default=4);a=p.parse_args();main(a.out,a.micro)
