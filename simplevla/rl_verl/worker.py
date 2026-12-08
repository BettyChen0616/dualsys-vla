"""Explicit phase movement; optional native phase offload preserves accumulation."""
import torch
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.single_controller.base.decorator import register, Dispatch


class PhaseWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_actor_device(self,device):
        if device not in ('cpu','cuda'):raise ValueError(device)
        self.actor.engine.to(device,model=True,optimizer=True,grad=True)
        torch.cuda.synchronize();torch.cuda.empty_cache()
        return {'rank':torch.distributed.get_rank(),'phase_device':device,
                'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def precision_report(self):
        from .runtime import kernel_dispatch
        dispatch=kernel_dispatch()
        e=self.actor.engine
        params=list(e.module.parameters())
        grads=[p.grad for p in params if p.grad is not None]
        return {'rank':torch.distributed.get_rank(),
                'kernel_dispatch':dispatch,'head_dtype':getattr(e.module.config,'head_dtype',None),
                'attention_implementation':e.module.config._attn_implementation,
                'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                'matmul_allow_bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                'parameter_dtypes':sorted({str(p.dtype) for p in params}),
                'gradient_dtypes':sorted({str(g.dtype) for g in grads}),
                'mixed_precision':str(getattr(e.module,'mixed_precision',None)),
                'backend':e.__class__.__name__,'compute_dtype':str(getattr(e,'_autocast_dtype',None))}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_final_checkpoint(self, local_path, global_step):
        """Export the live distributed model during the last checkpoint save."""
        manager=self.actor.engine.checkpoint_manager
        previous=manager.checkpoint_save_contents
        manager.checkpoint_save_contents=list(previous)+['hf_model']
        manager.hf_export_dtype=torch.bfloat16
        try:
            self.actor.save_checkpoint(local_path,None,global_step,max_ckpt_to_keep=None)
        finally:
            manager.checkpoint_save_contents=previous
            del manager.hf_export_dtype
