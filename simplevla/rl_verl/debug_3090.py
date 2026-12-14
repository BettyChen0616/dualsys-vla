"""Guarded GPU4 component probe; never claims full-model/FSDP acceptance."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .contracts import write_json


def worker(a):
    import gc
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from .runtime import kernel_dispatch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(2048*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    config=AutoConfig.from_pretrained(a.model,local_files_only=True)
    cfg=config.vision_config if a.worker=='vision' else config.text_config
    cfg._attn_implementation='flash_attention_2'
    if a.worker=='vision':
        block=hf.Qwen3_5VisionBlock(cfg)
        prefix='model.visual.blocks.0.'
    else:
        layer=0 if a.worker=='gdn' else 3
        block=hf.Qwen3_5DecoderLayer(cfg,layer)
        prefix=f'model.language_model.layers.{layer}.'
    weights={}
    for file in sorted(Path(a.model).glob('model*.safetensors')):
        with safe_open(file,framework='pt',device='cpu') as reader:
            for key in reader.keys():
                if key.startswith(prefix):weights[key[len(prefix):]]=reader.get_tensor(key).float()
    block.load_state_dict(weights,strict=True)
    del weights
    block=block.float().cuda().train()
    optimizer=torch.optim.AdamW(block.parameters(),lr=5e-7,weight_decay=.01,fused=True)
    # Real model widths and real SFT layer weights; a small synthetic head avoids
    # loading the full vocabulary/embedding under the shared-GPU memory budget.
    head=torch.randn(128,cfg.hidden_size,device='cuda',dtype=torch.float32)*.02
    items=[]
    for length in (65,97):
        shape=(length,cfg.hidden_size) if a.worker=='vision' else (1,length,cfg.hidden_size)
        hidden=torch.randn(shape,device='cuda',dtype=torch.bfloat16)
        if a.worker=='vision':
            cu=torch.tensor([0,length],device='cuda',dtype=torch.int32)
            positions=(torch.ones(length,cfg.hidden_size//cfg.num_heads,device='cuda',dtype=torch.bfloat16),
                       torch.zeros(length,cfg.hidden_size//cfg.num_heads,device='cuda',dtype=torch.bfloat16))
            extra={'cu_seqlens':cu,'position_embeddings':positions,'max_seqlen':length}
        else:
            rotary=hf.Qwen3_5TextRotaryEmbedding(cfg).cuda()
            ids=torch.arange(length,device='cuda')[None,None,:].expand(3,1,-1)
            extra={'position_embeddings':rotary(hidden,ids),'attention_mask':None,'use_cache':False}
        items.append((hidden,extra))

    def logprob(item):
        hidden,extra=item
        with torch.autocast('cuda',dtype=torch.bfloat16):output=block(hidden,**extra)
        with torch.autocast('cuda',enabled=False):
            logits=F.linear(output.reshape(-1,cfg.hidden_size)[-8:].float(),head)/.6
            labels=torch.arange(8,device='cuda')%128
            return logits.log_softmax(-1).gather(-1,labels[:,None]).squeeze(-1)

    with torch.no_grad():old=[logprob(x).detach() for x in items]
    def step():
        optimizer.zero_grad(set_to_none=True)
        losses=[]
        for i,item in enumerate(items):
            logs=logprob(item)
            adv=1. if i==0 else -1.
            ratio=(logs-old[i]).clamp(-20,20).exp()
            loss=torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2))
            if adv<0:loss=torch.minimum(loss,torch.full_like(loss,-3*adv))
            loss=loss.sum()/16
            loss.backward();losses.append(loss.item())
        grads=[p.grad for p in block.parameters() if p.grad is not None]
        if not grads or not all(g.dtype==torch.float32 and torch.isfinite(g).all() for g in grads):
            raise RuntimeError('Nonfinite or non-FP32 layer gradients')
        norm=torch.nn.utils.clip_grad_norm_(block.parameters(),1.).item()
        optimizer.step()
        return {'loss':sum(losses),'grad_norm':norm}

    initial=next(block.parameters()).detach().cpu().clone()
    first=step()
    updated=bool((next(block.parameters()).detach().cpu()!=initial).any())
    checkpoint=a.checkpoints/f'{a.worker}.pt'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':{k:v.cpu() for k,v in block.state_dict().items()},
                'optimizer':optimizer.state_dict(),'step':1,'scope':'single real 2B block'},checkpoint)
    second=step()
    expected={k:v.detach().cpu().clone() for k,v in block.state_dict().items()}
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    block.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
    del saved
    replay=step()
    max_error=max((v.detach().cpu()-expected[k]).abs().max().item() for k,v in block.state_dict().items())
    states={str(v.dtype) for s in optimizer.state.values() for k,v in s.items()
            if k in ('exp_avg','exp_avg_sq')}
    result={'case':a.worker,'passed':updated and max_error<=1e-7 and states=={'torch.float32'},
            'scope':'real 2B single block; synthetic inputs/head; NOT full-model or distributed acceptance',
            'parameters':sum(p.numel() for p in block.parameters()),'kernel_dispatch':kernel_dispatch(),
            'fp32_master':all(p.dtype==torch.float32 for p in block.parameters()),
            'adam_state_dtypes':sorted(states),'parameter_updated':updated,
            'steps':[first,second,replay],'resume_max_parameter_error':max_error,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
            'checkpoint':str(checkpoint)}
    write_json(a.out,result)
    if not result['passed']:raise RuntimeError('Single-block update/recovery failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--checkpoints',required=True,type=Path)
    p.add_argument('--gpu',type=int,choices=[4],default=4)
    p.add_argument('--worker',choices=['gdn','attention','vision'])
    p.add_argument('--timeout',type=int,default=480)
    a=p.parse_args()
    if a.worker:return worker(a)
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out.parent/'.gpu4-debug.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from simplevla.sft.kernels.verify import gpu_info
    results={}
    for case in ('gdn','attention','vision'):
        info=gpu_info(4)
        if info['free_mib']<5120:raise RuntimeError(f'Insufficient shared-GPU headroom: {info}')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':info['uuid'],'PYTHONDONTWRITEBYTECODE':'1',
             'TRITON_CACHE_DIR':str(a.out.parent/'triton-cache'),'CUDA_CACHE_PATH':str(a.out.parent/'cuda-cache'),
             'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','HF_HUB_OFFLINE':'1'}
        command=[sys.executable,'-m','simplevla.rl_verl.debug_3090','--worker',case,
                 '--model',str(a.model),'--out',str(a.out/f'{case}.json'),'--checkpoints',str(a.checkpoints)]
        started=time.monotonic();peak=0;reason=None
        with (a.out/f'{case}.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    current=gpu_info(4)
                    rows=subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid,used_gpu_memory',
                                                   '--format=csv,noheader,nounits'],text=True)
                    own=max([int(m) for line in rows.splitlines() for pid,m in [line.split(',')]
                             if int(pid)==proc.pid] or [0]);peak=max(peak,own)
                    if current['free_mib']<2048 or own>3072 or time.monotonic()-started>a.timeout:
                        reason='headroom/process-memory/timeout guard';break
                    time.sleep(.5)
            finally:
                if proc.poll() is None:proc.terminate()
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        results[case]={'exit_code':proc.returncode,'peak_process_mib':peak,'stop_reason':reason,
                       'wall_s':time.monotonic()-started}
        write_json(a.out/'monitor.json',{'cases':results,'passed':len(results)==3 and all(x['exit_code']==0 for x in results.values())})
        print(json.dumps({case:results[case]}),flush=True)
        if proc.returncode:raise SystemExit(proc.returncode)


if __name__=='__main__':main()
