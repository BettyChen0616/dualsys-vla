"""Restore native step 6; measure memory sync and test co-resident evaluation."""
from pathlib import Path
import time
from ..contracts import write_json
from ..sync_probe import verify
from .trainer import ContinuationTrainer
from .state import preserved_driver_rng, state_digest


class ProbeTrainer(ContinuationTrainer):
    acceptance_mode=True

    def fit(self):
        self.global_steps=0
        self._load_checkpoint()
        out=Path(self.config.simplevla.run_dir)/'acceptance'
        checkpoint=Path(self.config.simplevla.resume_from_checkpoint)
        def disk_identity():
            return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in checkpoint.rglob('*') if p.is_file()}
        before=disk_identity()
        rng=self.actor_rollout_wg.hold_rng()
        with preserved_driver_rng():
            start=time.monotonic()
            self.checkpoint_manager.update_weights(self.global_steps)
            elapsed=time.monotonic()-start
            self.checkpoint_manager.sleep_replicas()
            # sync_probe also verifies native FSDP-vLLM probability consistency.
            result=verify(self,out/'restored-policy-probe')
        if self.actor_rollout_wg.restore_rng()!=rng: raise RuntimeError('Sync probe altered worker RNG')
        if before!=disk_identity(): raise RuntimeError('Memory synchronization wrote checkpoint files')
        write_json(out/'memory_sync.json',dict(passed=elapsed<60,elapsed_seconds=elapsed,checkpoint_files_unchanged=True,
                   source_outer_step=self.global_steps,optimizer_steps=self.optimizer_steps,probability_probe=result))
        if elapsed>=60: raise RuntimeError(f'Memory weight synchronization exceeds 60 seconds: {elapsed}')
        reports=self.actor_rollout_wg.recovery_report()
        self._evaluate_boundary(checkpoint,smoke=True)
        after=self.actor_rollout_wg.recovery_report()
        if reports!=after: raise RuntimeError('Inserted evaluation changed optimizer/scheduler/RNG/master precision')
        write_json(out/'live_acceptance.json',dict(passed=True,native_resume=True,memory_sync=True,
                   evaluation_smoke_valid=2,evaluation_preserved_training_state=True,gpus=[0,1,2,3]))
