"""Keep native numerical kernels and checkpoint serialization unchanged."""
from copy import deepcopy
from pathlib import Path
import torch
from verl.single_controller.base.decorator import register, Dispatch
from ..worker import PhaseWorker
from .state import state_digest


class ContinuationWorker(PhaseWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def recovery_report(self):
        engine = self.actor.engine
        steps = sorted({int(v['step'].item()) for v in engine.optimizer.state.values() if 'step' in v})
        return dict(rank=torch.distributed.get_rank(), optimizer_steps=steps,
                    scheduler=engine.lr_scheduler.state_dict(),
                    lr=[g['lr'] for g in engine.optimizer.param_groups],
                    parameter_dtypes=sorted({str(p.dtype) for p in engine.module.parameters()}),
                    rng_sha256=state_digest(engine.checkpoint_manager.get_rng_state()))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def hold_rng(self):
        if hasattr(self, '_held_rng'): raise RuntimeError('RNG guard already active')
        self._held_rng = deepcopy(self.actor.engine.checkpoint_manager.get_rng_state())
        return state_digest(self._held_rng)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def restore_rng(self):
        manager = self.actor.engine.checkpoint_manager
        manager.load_rng_state(self._held_rng)
        result = state_digest(manager.get_rng_state())
        assert result == state_digest(self._held_rng)
        del self._held_rng
        return result

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_final_checkpoint(self, local_path, global_step):
        manager = self.actor.engine.checkpoint_manager
        rng = deepcopy(manager.get_rng_state())
        try:
            super().save_final_checkpoint(local_path, global_step)
            if torch.distributed.get_rank() == 0:
                # Transformers 5 stores nested processor_config; also export native
                # component sidecars for consumers requiring the legacy filenames.
                processor = manager.processing_class
                for key in ('image_processor', 'video_processor'):
                    component = getattr(processor, key, None)
                    if component is not None: component.save_pretrained(Path(local_path) / 'huggingface')
            torch.distributed.barrier()
        finally:
            # HF construction/export must not advance the resumed training RNG.
            manager.load_rng_state(rng)
