from copy import deepcopy
from pathlib import Path
import torch
from verl.single_controller.base.decorator import register, Dispatch
from ..continuation.worker import ContinuationWorker


def export_only(worker, local_path, step):
    """Use the accepted live FSDP gather without writing any optimizer/model shards."""
    manager = worker.actor.engine.checkpoint_manager
    previous = manager.checkpoint_save_contents
    rng = deepcopy(manager.get_rng_state())
    manager.checkpoint_save_contents = ['hf_model']
    manager.hf_export_dtype = torch.bfloat16
    try:
        worker.actor.save_checkpoint(local_path, None, step, max_ckpt_to_keep=None)
        if torch.distributed.get_rank() == 0:
            for key in ('image_processor', 'video_processor'):
                component = getattr(manager.processing_class, key, None)
                if component is not None:
                    component.save_pretrained(Path(local_path)/'huggingface')
            if list(Path(local_path).glob('*.pt')):
                raise RuntimeError('Temporary evaluation export wrote recovery shards')
        torch.distributed.barrier()
    finally:
        manager.checkpoint_save_contents = previous
        del manager.hf_export_dtype
        manager.load_rng_state(rng)


class EvaluationWorker(ContinuationWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def export_evaluation(self, local_path, global_step):
        export_only(self, local_path, global_step)
