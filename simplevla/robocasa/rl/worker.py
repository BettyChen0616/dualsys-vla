"""RoboCasa A800 phase transition for colocated FSDP and vLLM."""
import torch
from verl.single_controller.base.decorator import Dispatch, register

from simplevla.rl_verl.continuation.worker import ContinuationWorker


class RoboCasaWorker(ContinuationWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps=None, mode='auto'):
        # The first TP wake request can allocate on *every* GPU. Each FSDP
        # rank must release Adam and cached blocks before any rank issues it.
        # Keep the FP32 model on device for native weight redistribution.
        before = torch.cuda.memory_reserved()
        self.actor.engine.to('cpu', model=False, optimizer=True, grad=False)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.distributed.barrier()
        print(f'[RoboCasa sync] step={global_steps} rank={torch.distributed.get_rank()} '
              f'reserved_before={before} reserved_after={torch.cuda.memory_reserved()} '
              f'free_before_wake={torch.cuda.mem_get_info()[0]}', flush=True)
        # The phase hooks restore Adam with the model before the next update.
        return await super().update_weights(global_steps=global_steps, mode=mode)
