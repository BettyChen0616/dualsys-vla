"""Restore all four persisted FP32 model/Adam shards, perturb, and restore exactly."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import torch
import torch.distributed as dist
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.contracts import write_json


def cpu_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    return deepcopy(x)

def exact(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b.cpu())
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:exact(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):exact(x,y)
    else:assert a==b


def main(out):
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
    torch.set_num_threads(1);c=build('restore-acceptance')
    model=omega_conf_to_dataclass(c.actor_rollout_ref.model);actor=omega_conf_to_dataclass(c.actor_rollout_ref.actor)
    actor.optim.total_training_steps=30
    engine=FSDPEngineWithLMHead(model,actor.fsdp_config,actor.optim,actor.checkpoint);engine.initialize()
    ckpt=Path('/data/gaosy0/ju/ckpt/rl-verl/acceptance-fsdp4')
    engine.load_checkpoint(str(ckpt))
    parameters={n:p.detach().cpu().clone() for n,p in engine.module.named_parameters()}
    optimizer=cpu_tree(engine.optimizer.state_dict());scheduler=deepcopy(engine.lr_scheduler.state_dict())
    rng=cpu_tree({'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()})
    engine.to('cpu',True,True,True);engine.to('cuda',True,True,True)
    with torch.no_grad():
        for p in engine.module.parameters():p.add_(.125)
    engine.optimizer.state.clear();torch.rand(7,device='cuda');torch.rand(7)
    engine.load_checkpoint(str(ckpt))
    for n,p in engine.module.named_parameters():assert torch.equal(parameters[n],p.detach().cpu()),n
    exact(optimizer,engine.optimizer.state_dict());exact(scheduler,engine.lr_scheduler.state_dict())
    exact(rng,{'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()})
    result={'passed':True,'parameter_dtypes':sorted({str(p.dtype) for p in engine.module.parameters()}),
            'fp32_model_exact':True,'adam_exact':True,'scheduler_exact':True,'torch_rng_exact':True,
            'phase_cpu_cuda_exact':True}
    write_json(Path(out)/f'recovery-rank{rank}.json',result)
    if rank==0:write_json(Path(out)/'checkpoint_size.json',{'bytes':sum(p.stat().st_size for p in ckpt.rglob('*') if p.is_file())})
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args().out)
