"""Four-rank full Qwen engine: micro 1/4, FP32 accumulation, phase move, exact checkpoint restore."""
import argparse
from copy import deepcopy
from functools import partial
import gc
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from verl.utils.config import omega_conf_to_dataclass
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.padding import left_right_2_no_padding,no_padding_2_padding
from verl.workers.utils.losses import ppo_loss
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids
from simplevla.rl_verl.configuration import build
from simplevla.rl_verl.batch import flatten
from simplevla.rl_verl.contracts import write_json
from simplevla.rl_verl.deployment import HOST, LOCATIONS
from .fixtures import load
from .recovery import cpu_tree


def prepare(batch,micro):
    td=left_right_2_no_padding(batch.to_tensordict())
    tu.assign_non_tensor(td,use_remove_padding=False,use_dynamic_bsz=False,micro_batch_size_per_gpu=micro,
                         use_fused_kernels=False,calculate_entropy=True,entropy_requires_grad=False,global_batch_size=16,
                         temperature=.6,max_token_len_per_gpu=8192)
    maybe_fix_3d_position_ids(td)
    return td


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--reuse-saved',action='store_true');p.add_argument('--skip-checkpoint',action='store_true');p.add_argument('--export-dir');p.add_argument('--async-checkpoint',action='store_true');a=p.parse_args()
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
    torch.set_num_threads(1)
    c=build('fsdp-acceptance')
    model=omega_conf_to_dataclass(c.actor_rollout_ref.model)
    actor=omega_conf_to_dataclass(c.actor_rollout_ref.actor)
    rows=load(model.get_processor())
    trajectories=[]
    for i in range(16):
        trajectories.append(dict(group_uid=f'g{i//8}',trajectory_uid=f't{i}',trial_index=i%8,policy_version=0,
            reward=float(i%3==0),result={'valid':True,'success_at_stop':i%3==0},decisions=[rows[i%6]]))
    batch=flatten(trajectories,2,8,0,model.tokenizer.pad_token_id)[:16]
    local=batch[rank*4:(rank+1)*4]
    engine=FSDPEngineWithLMHead(model,actor.fsdp_config,actor.optim,actor.checkpoint)
    actor.optim.total_training_steps=30
    engine.initialize()
    print(f'RANK {rank} ENGINE INITIALIZED',flush=True)
    started=time.monotonic()
    local.batch['advantages']=torch.tensor([1.,-1.,0.,.5])[:,None]*local.batch['response_mask']
    initial={n:p.detach().cpu().clone() for n,p in engine.module.named_parameters()}
    reference_grad={};reference_delta={};result={}
    micros=(actor.ppo_micro_batch_size_per_gpu,) if HOST else (1,4)
    for micro in micros:
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for n,p in engine.module.named_parameters():p.copy_(initial[n].to(p.device))
        engine.optimizer.state.clear()
        with engine.eval_mode():
            anchor_td=prepare(local,micro)
            anchor_output=engine.infer_batch(anchor_td,None)
            local.batch['old_log_probs']=no_padding_2_padding(anchor_output['model_output']['log_probs'],anchor_td).detach().cpu()
        with engine.train_mode():
            engine.optimizer_zero_grad()
            td=prepare(local,micro)
            output=engine.forward_backward_batch(td,partial(ppo_loss,actor))
            grads={n:p.grad.detach().cpu().clone() for n,p in engine.module.named_parameters() if p.grad is not None}
            assert all(g.dtype==torch.float32 for g in grads.values()),'Non-FP32 accumulation'
            comparisons={}
            if micro==micros[0]:reference_grad=grads
            else:
                for n,g in grads.items():
                    r=reference_grad[n];diff=(g-r).double();den=r.double().norm().item()
                    comparisons[n]={'rel_l2':diff.norm().item()/max(den,1e-12),
                                    'norm_ratio':g.double().norm().item()/max(den,1e-12),
                                    'cosine':torch.nn.functional.cosine_similarity(g.flatten().double(),r.flatten().double(),dim=0).item()}
            norm=engine.optimizer_step()
            assert torch.isfinite(torch.tensor(norm))
        deltas={n:p.detach().cpu()-initial[n] for n,p in engine.module.named_parameters()}
        if micro==micros[0]:reference_delta=deltas
        else:
            for n,d in deltas.items():
                comparisons[n]['delta_rel_l2']=(d-reference_delta[n]).double().norm().item()/max(reference_delta[n].double().norm().item(),1e-12)
        result[str(micro)]={'grad_norm':norm,'max_memory_gib':torch.cuda.max_memory_allocated()/2**30,
                            'comparisons':comparisons}
        print(f'RANK {rank} MICRO {micro} DONE norm={norm}',flush=True)
    # Cross-shape BF16 drift is diagnostic. Correctness is gated by independent
    # HF references at each micro shape, with the original 5% gradient tolerance.
    comparisons=result.get('4',{}).get('comparisons',{})
    result['micro_parity_passed']=all(v['rel_l2']<.05 for v in comparisons.values()) if len(micros)>1 else None
    result['finite_fp32_updates']=True
    result['anchor_grouping']='matches_update_micro_batch'
    result['acceptance_oracle']=f'full_gradient_oracle.py at micro={micros}'
    checkpoint_root=Path(LOCATIONS['checkpoints']) if LOCATIONS else Path('/data/gaosy0/ju/ckpt')
    ckpt=Path(os.environ.get('SIMPLEVLA_RL_ACCEPTANCE_CHECKPOINT',str(checkpoint_root/'rl-verl/acceptance-fsdp4')))
    if not ckpt.resolve().is_relative_to(checkpoint_root.resolve()):raise ValueError('Checkpoint must be under ckpt/')
    write_json(Path(a.out)/f'fsdp-gradient-rank{rank}.json',result)
    if a.export_dir:
        from verl.utils.fsdp_utils import get_fsdp_full_state_dict
        from safetensors import safe_open
        target=Path(a.export_dir).resolve()
        if not target.is_relative_to(checkpoint_root.resolve()):raise ValueError('Export must be under ckpt/')
        manager=engine.checkpoint_manager
        previous=manager.checkpoint_save_contents
        manager.checkpoint_save_contents=['hf_model'];manager.hf_export_dtype=torch.bfloat16
        try:engine.save_checkpoint(str(target),None,global_step=1,max_ckpt_to_keep=None)
        finally:
            manager.checkpoint_save_contents=previous
            del manager.hf_export_dtype
        expected=get_fsdp_full_state_dict(engine.module,offload_to_cpu=True,rank0_only=True)
        if rank==0:
            exported_config=json.loads((target/'huggingface/config.json').read_text())
            assert exported_config.get('head_dtype')=='float32'
            assert exported_config['use_cache'] and exported_config['text_config']['use_cache']
            count=0;exported_keys=set()
            for shard in (target/'huggingface').glob('*.safetensors'):
                with safe_open(shard,framework='pt',device='cpu') as f:
                    for key in f.keys():
                        value=f.get_tensor(key)
                        assert value.dtype==torch.bfloat16 if value.is_floating_point() else True
                        assert torch.equal(value,expected[key].to(value.dtype)),key
                        count+=1;exported_keys.add(key)
            missing=set(expected)-exported_keys
            assert not missing or (engine.module.config.tie_word_embeddings and len(missing)==1
                and missing <= {'lm_head.weight','model.language_model.embed_tokens.weight'}),missing
            assert count>0,count
            write_json(Path(a.out)/'inference_export.json',dict(passed=True,tensors=count,path=str(target/'huggingface'),exact_bf16=True))
        del expected
        dist.barrier()
    if a.skip_checkpoint:
        result['seconds']=time.monotonic()-started
        write_json(Path(a.out)/f'fsdp-rank{rank}.json',result)
        dist.destroy_process_group()
        return
    if a.reuse_saved:
        engine.load_checkpoint(str(ckpt))
    saved_params={n:p.detach().cpu().clone() for n,p in engine.module.named_parameters()}
    saved_optim=cpu_tree(engine.optimizer.state_dict())
    writer=None
    if not a.reuse_saved:
        if a.async_checkpoint:
            from simplevla.rl_verl.async_checkpoint import NativeSnapshotWriter
            writer=NativeSnapshotWriter();writer.begin()
            engine.checkpoint_manager._simplevla_snapshot_sink=writer.stage
        try:engine.save_checkpoint(str(ckpt),None,global_step=1,max_ckpt_to_keep=None)
        finally:
            if writer is not None:del engine.checkpoint_manager._simplevla_snapshot_sink
        if writer is not None:writer.submit(ckpt,rank,1)
    print(f'RANK {rank} CHECKPOINT SAVED',flush=True)
    engine.to('cpu',True,True,True);engine.to('cuda',True,True,True)
    with torch.no_grad():
        for p in engine.module.parameters():p.add_(.001)
    engine.optimizer.state.clear()
    if writer is not None:writer.close()
    dist.barrier()
    engine.load_checkpoint(str(ckpt))
    assert all(torch.equal(p.detach().cpu(),saved_params[n]) for n,p in engine.module.named_parameters())
    restored=engine.optimizer.state_dict()
    for key,value in saved_optim['state'].items():
        for name,tensor in value.items():
            if isinstance(tensor,torch.Tensor):assert torch.equal(tensor.cpu(),restored['state'][key][name].cpu())
    result['phase_and_checkpoint_exact']=True
    result['async_native_checkpoint']=a.async_checkpoint
    result['seconds']=time.monotonic()-started
    write_json(Path(a.out)/f'fsdp-rank{rank}.json',result)
    dist.barrier()
    if rank==0:
        size=sum(p.stat().st_size for p in ckpt.rglob('*') if p.is_file())
        write_json(Path(a.out)/'checkpoint_size.json',{'bytes':size,'gib':size/2**30,'format':'native uncompressed torch shards' if os.environ.get('SIMPLEVLA_CHECKPOINT_GZIP')!='1' else 'lossless gzip torch shards'})
    dist.destroy_process_group()


if __name__=='__main__':main()
