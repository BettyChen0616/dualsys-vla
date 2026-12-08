"""Four-rank Qwen3.5 FP32 gradients/Adam versus an independent unsharded scalar PPO oracle."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import Qwen3_5TextConfig,Qwen3_5TextModel
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.contracts import write_json

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        c=Qwen3_5TextConfig(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=4,
            num_attention_heads=4,num_key_value_heads=2,head_dim=16,attention_dropout=0.,
            linear_key_head_dim=16,linear_value_head_dim=16,linear_num_key_heads=4,linear_num_value_heads=4,
            rope_parameters={'rope_type':'default','rope_theta':10000000.,'partial_rotary_factor':.5,
                             'mrope_section':[2,1,1],'mrope_interleaved':True})
        c._attn_implementation='eager'
        self.text=Qwen3_5TextModel(c);self.head=torch.nn.Linear(64,128,bias=False)
    def forward(self,ids,mask,pos):
        h=self.text(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
        return self.head(h).log_softmax(-1).gather(-1,ids.roll(-1,1).unsqueeze(-1)).squeeze(-1)

def oracle(old,new,adv,mask):
    terms=[]
    for i,j in zip(*torch.where(mask)):
        a=adv[i,j];ratio=(new[i,j]-old[i,j]).clamp(-20,20).exp()
        term=torch.maximum(-a*ratio,-a*ratio.clamp(.8,1.2))
        if a<0:term=torch.minimum(-a*3,term)
        terms.append(term)
    return torch.stack(terms).mean()

def main(out):
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
    # Isolate PPO/FSDP arithmetic in FP32; production BF16 fast kernels have
    # independent forward/backward tests in kernel_oracle.py.
    import inspect
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    for name in ('torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule','causal_conv1d_fn','causal_conv1d_update'):
        setattr(hf,name,inspect.unwrap(getattr(hf,name)))
    torch.set_num_threads(1);torch.manual_seed(23)
    reference=Model().float().cuda().train();initial=deepcopy(reference.state_dict())
    ids=torch.randint(1,127,(16,24),device='cuda');attention=torch.ones_like(ids)
    masks=torch.zeros_like(ids)
    for i in range(16):attention[i,:i%5]=0;masks[i,12:12+1+i%10]=1
    masks[3]=0
    pos=(attention.cumsum(-1)-1).clamp_min(0).unsqueeze(0).repeat(3,1,1)
    pos[1,:,7:12]//=2;pos[2,:,7:12]%=2
    with torch.no_grad():base=reference(ids,attention,pos)
    offsets=torch.tensor([-.9,-.3,0.,.3,.9,25.,-25.,.05],device='cuda').repeat(48).reshape(16,24)
    old=base-offsets
    adv=torch.linspace(-1.5,1.5,16,device='cuda')[:,None].expand_as(base).clone();adv[4]=0
    loss=oracle(old,reference(ids,attention,pos),adv,masks);loss.backward()
    expected_grad=torch.cat([p.grad.flatten() for p in reference.parameters()])
    before=torch.cat([p.detach().flatten() for p in reference.parameters()])
    optim=torch.optim.AdamW(reference.parameters(),lr=5e-7,weight_decay=.01)
    optim.step()
    expected_delta=torch.cat([p.detach().flatten() for p in reference.parameters()])-before
    result={'oracle_loss':loss.item(),'valid_tokens':int(masks.sum()),'micro':{}}
    del reference,optim
    for micro in (1,4):
        model=Model().float().cuda();model.load_state_dict(initial)
        model=FSDP(model,device_id=rank,use_orig_params=False,sync_module_states=True)
        cfg=build('fp32-oracle').actor_rollout_ref.actor
        cfg.global_batch_info={'dp_size':4,'batch_num_tokens':int(masks.sum()),'global_batch_size':16,'loss_scale_factor':None}
        local=slice(rank*4,(rank+1)*4)
        for k in range(rank*4,(rank+1)*4,micro):
            sl=slice(k,k+micro)
            lp=model(ids[sl],attention[sl],pos[:,sl,:])
            actual,_=compute_policy_loss_vanilla(old[sl],lp,adv[sl],masks[sl],config=cfg)
            actual.backward()
        flat=next(model.parameters());n=flat.numel()
        gathered=[torch.empty_like(flat.grad) for _ in range(4)]
        dist.all_gather(gathered,flat.grad)
        gradient=torch.cat(gathered)[:len(expected_grad)]
        torch.testing.assert_close(gradient,expected_grad,atol=1e-6,rtol=1e-5)
        saved=flat.detach().clone()
        opt=torch.optim.AdamW(model.parameters(),lr=5e-7,weight_decay=.01);opt.step()
        dist.all_gather(gathered,flat.detach()-saved)
        delta=torch.cat(gathered)[:len(expected_delta)]
        torch.testing.assert_close(delta,expected_delta,atol=1e-6,rtol=1e-5)
        # Adam's moments are independent elementwise functions of the FP32 gradient.
        state=opt.state[flat]
        expected_shard=torch.nn.functional.pad(expected_grad,(0,4*n-len(expected_grad)))[rank*n:(rank+1)*n]
        torch.testing.assert_close(state['exp_avg'],expected_shard*.1,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(state['exp_avg_sq'],expected_shard.square()*.001,atol=1e-6,rtol=1e-5)
        result['micro'][str(micro)]={'max_grad_abs':(gradient-expected_grad).abs().max().item(),
            'max_delta_abs':(delta-expected_delta).abs().max().item(),
            'grad_relative_l2':((gradient-expected_grad).norm()/expected_grad.norm()).item(),
            'delta_relative_l2':((delta-expected_delta).norm()/expected_delta.norm()).item(),'dtype':str(flat.grad.dtype),'passed':True}
        del model,opt,flat,gathered
    result['passed']=True
    if rank==0:write_json(out,result);print(result,flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args().out)
