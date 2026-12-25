"""Async recovery every step. Keep HF archives on 3090 and only the latest step on A800."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import uuid
import torch

from .trainer_adapter import H1Trainer
from .continuation.trainer import ContinuationTrainer
from .continuation.state import driver_rng, preserved_driver_rng
from .continuation.checkpoint import publish, validate_checkpoint, validate_export
from .contracts import write_json
from .periodic import archive_export, export_due, rotate_recovery
from .preflight import source_fingerprint, space
from .async_checkpoint import wait_for_snapshots


class HostTrainer(H1Trainer):
    _evaluate_boundary = ContinuationTrainer._evaluate_boundary

    @property
    def latest_only(self):
        return self.config.simplevla.checkpoint_policy == 'async_raw_each_step_latest_only'

    def fit(self):
        pointer = Path(self.config.trainer.default_local_dir) / 'latest_checkpointed_iteration.txt'
        if pointer.exists() and int(pointer.read_text()) == self.total_training_steps:
            from omegaconf import OmegaConf
            logger = self.logger_cls(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True))
            error = None
            try:
                self.global_steps = 0
                self._load_checkpoint()  # Complete and publish an interrupted final evaluation.
                logger.replay()
                self._shutdown_dump_executor()
            except BaseException as exc:
                error = repr(exc)
                raise
            finally:
                if 'swanlab' in self.config.trainer.logger:
                    import swanlab
                    swanlab.finish(state='crashed' if error else 'success', error=error)
            return
        try:
            return super().fit()
        finally:
            self._flush_checkpoint()
            if hasattr(self, '_checkpoint_executor'):
                self._checkpoint_executor.shutdown(wait=True)

    def _flush_checkpoint(self):
        future = getattr(self, '_checkpoint_future', None)
        if future is not None:
            future.result()
            self._checkpoint_future = None

    def _after_rollout(self):
        # Hide ordinary-step writes behind rollout; never queue another update
        # while the preceding recovery point is incomplete or has failed.
        self._flush_checkpoint()
        return super()._after_rollout()

    def _finish_boundary(self, folder):
        step = self.global_steps
        if not export_due(step, self.total_training_steps, getattr(self.config.simplevla, 'inference_save_freq', 5)): return
        if self.latest_only:
            # A crash between the durable native pointer and the HF pointer
            # must not strand a complete boundary checkpoint.
            validate_export(folder)
            pointer = folder.parent / 'inference_model.json'
            write_json(pointer, dict(step=step, path=str(folder/'actor/huggingface'),
                                     dtype='bfloat16', format='safetensors'))
            archive = folder
        else:
            archive = archive_export(folder)
        if step not in self.config.simplevla.evaluation_steps: return
        status = Path(self.config.simplevla.run_dir) / f'evaluations/step-{step:06d}/status.json'
        report = json.loads(status.read_text()) if status.exists() else {}
        s = self.config.simplevla
        expected = s.get('final_evaluation_expected', s.evaluation_expected) if step == self.total_training_steps else s.evaluation_expected
        complete = report.get('stage') == 'completed' and report.get('valid') == expected
        if getattr(s, 'benchmark', None) == 'robocasa365':
            complete = complete and report.get('checkpoint_update') == step and set(report.get('datasets',{})) == {'robocasa340'}
        if complete: return
        self._evaluate_boundary(archive)

    def _load_checkpoint(self):
        root = Path(self.config.trainer.default_local_dir)
        latest = root / 'latest_checkpointed_iteration.txt'
        if self.latest_only and latest.is_file():
            step = int(latest.read_text())
            commit = validate_checkpoint(root / f'global_step_{step}', hashes=True)
            if commit['outer_step'] != step:
                raise RuntimeError('Latest checkpoint step mismatch')
        super()._load_checkpoint()
        # Interrupted background writes are never published or overwritten.
        # main.py holds the run lock before this point.
        for pending in root.glob('.pending_step_*'):
            if pending.is_symlink() or not pending.is_dir():
                raise RuntimeError(f'Unexpected pending checkpoint: {pending}')
            step = int(pending.name.rsplit('_', 1)[-1])
            if step <= self.global_steps:
                raise RuntimeError(f'Pending checkpoint conflicts with committed step: {pending}')
            archive = root / 'incomplete' / (pending.name + '-' + uuid.uuid4().hex)
            archive.parent.mkdir(exist_ok=True)
            pending.rename(archive)
        probes = Path(self.config.simplevla.run_dir) / 'policy-probes'
        for pending in probes.glob('step-*'):
            if int(pending.name.split('-')[-1]) > self.global_steps:
                archive = probes / 'abandoned' / (pending.name + '-' + uuid.uuid4().hex)
                archive.parent.mkdir(exist_ok=True)
                pending.rename(archive)
        if self.global_steps:
            self._finish_boundary(Path(self.config.trainer.default_local_dir) / f'global_step_{self.global_steps}')

    def _save_checkpoint(self):
        self._flush_checkpoint()
        c = self.config
        step = self.global_steps
        root = Path(c.trainer.default_local_dir)
        root.mkdir(parents=True, exist_ok=True)
        source = source_fingerprint()
        gates = json.loads((Path(c.simplevla.run_dir) / 'acceptance/gates.json').read_text())
        if source != gates['source_fingerprint']:
            raise RuntimeError('Source changed after runtime acceptance')
        export = export_due(step, self.total_training_steps, c.simplevla.inference_save_freq)
        space(c, int(c.simplevla.checkpoint_estimated_bytes) + (int(c.simplevla.inference_estimated_bytes) if export else 0))
        pending, final = root / f'.pending_step_{step}', root / f'global_step_{step}'
        if pending.exists() or final.exists():
            raise RuntimeError('Checkpoint target exists; inspect before reuse')
        pending.mkdir()
        started = time.monotonic()
        with preserved_driver_rng():
            if export and self.latest_only:
                self.actor_rollout_wg.stage_native_checkpoint(str(pending / 'actor'), step, with_export=True)
            elif export:
                self.actor_rollout_wg.save_final_checkpoint(str(pending / 'actor'), step)
            else:
                self.actor_rollout_wg.stage_native_checkpoint(str(pending / 'actor'), step)
            torch.save(self.train_dataloader.state_dict(), pending / 'data.pt')
            torch.save(driver_rng(), pending / 'driver_rng.pt')
            write_json(pending / 'metrics.json', self.staged_metrics)
            metadata = dict(outer_step=step, optimizer_steps=self.optimizer_steps,
                world_size=4, source_fingerprint=source, config_fingerprint=self.config_fingerprint(),
                state_contents=['fp32_model','optimizer','scheduler','worker_rng','driver_rng','sampler','step']
                               + (['bf16_hf'] if export else []))
        staged_seconds = time.monotonic() - started
        record = Path(c.simplevla.run_dir) / f'checkpoints/step-{step:06d}.json'
        def commit():
            if not export or self.latest_only:
                wait_for_snapshots(pending / 'actor', step)
            publish(pending, final, metadata, require_export=export)
            if export and not self.latest_only: archive_export(final)
            rotate_recovery(root, final, retain_exports=not self.latest_only)
            if export and not self.latest_only: archive_export(final)
            write_json(record, dict(committed=True, checkpoint=str(final), inference_export=export,
                asynchronous=not export or self.latest_only, staging_seconds=staged_seconds,
                save_seconds=time.monotonic()-started, optimizer_steps=metadata['optimizer_steps']))
        if export:
            commit()
            self._finish_boundary(final)
        else:
            write_json(record, dict(committed=False, step=step, asynchronous=True,
                staging_seconds=staged_seconds))
            if not hasattr(self, '_checkpoint_executor'):
                self._checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-commit')
            self._checkpoint_future = self._checkpoint_executor.submit(commit)
