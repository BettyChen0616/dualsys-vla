import json
from pathlib import Path
import shutil
import time
import torch
from ..trainer_adapter import H1Trainer
from ..metrics import CommittedLogger
from ..continuation.trainer import ContinuationTrainer
from ..continuation.metrics import ContinuationLogger
from ..continuation.checkpoint import publish, validate_export
from ..continuation.state import driver_rng, preserved_driver_rng
from ..continuation.storage import FinalReservation, check_space
from ..contracts import write_json
from ..preflight import source_fingerprint


class LiveLogger(ContinuationLogger):
    latest = CommittedLogger.latest


class FinalOnlyTrainer(ContinuationTrainer):
    logger_cls = LiveLogger
    fit = H1Trainer.fit

    def _load_checkpoint(self):
        # Explicitly start from the configured SFT model; never load the old RL run.
        from .probe_data import configure
        write_json(Path(self.config.simplevla.run_dir)/'acceptance/probe_runtime.json',
                   configure(self.config.simplevla.probe_fixture, self.processor))
        self.optimizer_steps = 0
        self.previous_checkpoint = None
        if self.global_steps != 0:
            raise RuntimeError('Fresh run must start at step zero')
        # Exercise the new export/cleanup path and both evaluation suites before updates.
        self._temporary_evaluation(smoke=True)

    def _get_gen_batch(self, batch):
        check_space(self.config)
        return super()._get_gen_batch(batch)

    def _temporary_evaluation(self, smoke=False):
        c = self.config
        step = self.global_steps
        root = Path(c.trainer.default_local_dir)
        folder = root/f'global_step_{step}'
        if folder.exists():
            raise RuntimeError('Temporary export already exists; inspect before retrying')
        reservation = FinalReservation.for_config(c)
        folder.mkdir(parents=True)
        try:
            with reservation.consume(folder, limit=int(c.simplevla.inference_estimated_bytes)), preserved_driver_rng():
                self.actor_rollout_wg.export_evaluation(str(folder/'actor'), step)
                validate_export(folder)
                files = [dict(path=str(p.relative_to(folder)), bytes=p.stat().st_size)
                         for p in sorted(folder.rglob('*')) if p.is_file()]
                write_json(folder/'commit.json', dict(outer_step=step, optimizer_steps=self.optimizer_steps,
                           kind='temporary_inference_only', world_size=4, files=files))
            self._evaluate_boundary(folder, smoke=smoke)
        finally:
            # Only the exact temporary export owned by this invocation is removed.
            shutil.rmtree(folder)
            reservation.replenish()
            out = Path(c.simplevla.run_dir)/('acceptance/eval-smoke' if smoke else f'evaluations/step-{step:06d}')
            write_json(out/'weight_cleanup.json', dict(step=step, removed=str(folder),
                       retained=False, recovery_checkpoint=False))
            status_path = out/'status.json'
            if status_path.exists():
                status = json.loads(status_path.read_text())
                status.update(hf_checkpoint_retained=False, temporary_weights_removed=True)
                write_json(status_path, status)

    def _save_checkpoint(self):
        c = self.config
        step = self.global_steps
        if step not in c.simplevla.evaluation_steps:
            return
        gates = json.loads((Path(c.simplevla.run_dir)/'acceptance/gates.json').read_text())
        if source_fingerprint() != gates['source_fingerprint']:
            raise RuntimeError('Source changed after queue preparation')
        if step != self.total_training_steps:
            self._temporary_evaluation()
            return
        root = Path(c.trainer.default_local_dir)
        pending = root/f'.pending_step_{step}'
        final = root/f'global_step_{step}'
        if pending.exists() or final.exists():
            raise RuntimeError('Final checkpoint already exists')
        check_space(c)
        pending.mkdir()
        reservation = FinalReservation.for_config(c)
        start = time.monotonic()
        with reservation.consume(pending), preserved_driver_rng():
            self.actor_rollout_wg.save_final_checkpoint(str(pending/'actor'), step)
            torch.save(self.train_dataloader.state_dict(), pending/'data.pt')
            torch.save(driver_rng(), pending/'driver_rng.pt')
            write_json(pending/'metrics.json', self.staged_metrics)
            publish(pending, final, dict(outer_step=step, optimizer_steps=self.optimizer_steps, world_size=4,
                    source_fingerprint=source_fingerprint(), config_fingerprint=self.config_fingerprint(),
                    parent_run=c.simplevla.parent_run, initialization='SFT checkpoint-8320',
                    state_contents=['fp32_model','optimizer','scheduler','worker_rng','driver_rng','sampler','step','bf16_hf']))
        reservation.release()
        write_json(Path(c.simplevla.run_dir)/f'checkpoints/step-{step:06d}.json',
                   dict(committed=True, checkpoint=str(final), save_seconds=time.monotonic()-start))
        self._evaluate_boundary(final)
