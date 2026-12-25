"""Sparse recovery points and blocking evaluation around the unchanged PPO update."""
import json
import os
from pathlib import Path
import subprocess
import time
import torch
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from ..trainer_adapter import H1Trainer
from ..comparison import group_identity
from ..contracts import write_json, digest
from ..preflight import source_fingerprint
from ..configuration import PROJECT
from ..checkpoint_io import load as load_shard
from .config import validate_parent
from .checkpoint import publish, validate_checkpoint, retire_previous
from .metrics import ContinuationLogger
from .schedule import verify_batch
from .state import driver_rng, restore_driver_rng, state_digest, preserved_driver_rng
from .storage import FinalReservation, check_space


class ContinuationTrainer(H1Trainer):
    logger_cls=ContinuationLogger
    acceptance_mode=False

    def fit(self):
        pointer=Path(self.config.trainer.default_local_dir)/'latest_checkpointed_iteration.txt'
        if pointer.exists() and int(pointer.read_text())==self.total_training_steps:
            self.global_steps=0
            self._load_checkpoint()  # Complete any outstanding final evaluation only.
            self._shutdown_dump_executor()
            return
        return super().fit()

    def _get_gen_batch(self, batch):
        extras=batch.non_tensor_batch['extra_info']
        for i,extra in enumerate(extras):
            batch.non_tensor_batch['uid'][i]=group_identity(self.config,self.global_steps,i,extra['cell_key'])
        verify_batch(self.config,self.global_steps,extras,batch.non_tensor_batch['uid'])
        write_json(Path(self.config.simplevla.run_dir)/f'phases/step-{self.global_steps:06d}-rollout.json',
                   self.actor_rollout_wg.set_actor_device('cpu'))
        return RayPPOTrainer._get_gen_batch(self,batch)

    def _load_checkpoint(self):
        c=self.config;root=Path(c.trainer.default_local_dir)
        pointer=root/'latest_checkpointed_iteration.txt'
        if pointer.exists():
            folder=root/f'global_step_{int(pointer.read_text())}'
            commit=validate_checkpoint(folder,hashes=True)
            if commit['source_fingerprint']!=source_fingerprint() or commit['config_fingerprint']!=self.config_fingerprint():
                raise RuntimeError('Local recovery checkpoint source/configuration changed')
        else:
            validate_parent(c)
            folder=Path(c.simplevla.resume_from_checkpoint)
            commit=validate_checkpoint(folder)
        mode,path=c.trainer.resume_mode,c.trainer.resume_from_path
        c.trainer.resume_mode='resume_path';c.trainer.resume_from_path=str(folder)
        try: RayPPOTrainer._load_checkpoint(self)
        finally: c.trainer.resume_mode=mode;c.trainer.resume_from_path=path
        self.optimizer_steps=commit['optimizer_steps']
        self.previous_checkpoint=folder
        rng=torch.load(folder/'driver_rng.pt',weights_only=False)
        restore_driver_rng(rng)
        reports=self.actor_rollout_wg.recovery_report()
        for report in reports:
            saved=load_shard(folder/'actor'/f"extra_state_world_size_4_rank_{report['rank']}.pt",weights_only=False,map_location='cpu')
            if report['scheduler']!=saved['lr_scheduler'] or report['rng_sha256']!=state_digest(saved['rng']):
                raise RuntimeError(f"Scheduler/RNG restore differs on rank {report['rank']}")
            if report['parameter_dtypes']!=['torch.float32'] or report['optimizer_steps']!=[self.optimizer_steps]:
                raise RuntimeError(f'Incomplete FP32/optimizer recovery: {report}')
            if any(lr!=5e-7 for lr in report['lr']): raise RuntimeError('Resumed learning rate changed')
        write_json(Path(c.simplevla.run_dir)/('acceptance/resume.json' if self.acceptance_mode else 'resume.json'),
                   dict(passed=True,checkpoint=str(folder),outer_step=self.global_steps,optimizer_steps=self.optimizer_steps,
                        reports=reports,driver_rng_sha256=state_digest(driver_rng()),sampler_sha256=state_digest(self.train_dataloader.state_dict())))
        if not self.acceptance_mode and self.global_steps in c.simplevla.evaluation_steps:
            status=Path(c.simplevla.run_dir)/f'evaluations/step-{self.global_steps:06d}/status.json'
            if not status.exists() or json.loads(status.read_text()).get('stage')!='completed':
                self._evaluate_boundary(folder)

    def _evaluate_boundary(self, folder, smoke=False):
        c=self.config;step=self.global_steps
        out=Path(c.simplevla.run_dir)/('acceptance/eval-smoke' if smoke else f'evaluations/step-{step:06d}')
        out.mkdir(parents=True,exist_ok=True)
        before_sampler=state_digest(self.train_dataloader.state_dict())
        before_rng=self.actor_rollout_wg.hold_rng()
        start=time.monotonic()
        try:
            with preserved_driver_rng():
                # Native fit, native initialization and the probe already sleep vLLM.
                # Sleep level 2 is not idempotent: a second call reads unmapped buffers.
                write_json(out/'offload.json',self.actor_rollout_wg.set_actor_device('cpu'))
                evaluation_module = ('simplevla.robocasa.rl.evaluate' if c.simplevla.get('benchmark') == 'robocasa365'
                                     else 'simplevla.rl_verl.continuation.evaluation')
                cmd=[c.simplevla.env_python,'-u','-m',evaluation_module,
                     '--run-id',c.simplevla.run_id,'--step',str(step)]
                if smoke: cmd+=['--smoke']
                env=os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='0,1,2,3',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
                    __EGL_VENDOR_LIBRARY_FILENAMES=os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES',str(Path(c.simplevla.egl_library_path)/'10_nvidia.json')),
                    LD_LIBRARY_PATH=c.simplevla.egl_library_path+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else ''),
                    PYTHONPATH=str(PROJECT/'rpent')+':'+str(PROJECT)+(':'+env['PYTHONPATH'] if env.get('PYTHONPATH') else ''))
                for key in ('RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','CUDA_DEVICE_ORDER'):
                    env.pop(key,None)
                write_json(out/'launch.json',dict(command=cmd,checkpoint=str(folder),step=step,gpus=[0,1,2,3]))
                with (out/'driver.log').open('a') as log:
                    process=subprocess.Popen(cmd,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    if process.wait()!=0: raise RuntimeError(f'Boundary evaluation failed; recovery point retained: {out}')
                finally:
                    if process.poll() is None:
                        from simplevla.eval.serve import stop_owned
                        stop_owned(process)
                status=json.loads((out/'status.json').read_text())
                expected=c.simplevla.get('evaluation_smoke_expected',2) if smoke else c.simplevla.get('evaluation_expected',960)
                if not smoke and step == c.trainer.total_training_steps:
                    expected = c.simplevla.get('final_evaluation_expected', expected)
                if status.get('stage')!='completed' or status.get('valid')!=expected:
                    raise RuntimeError('Boundary evaluation did not finish every valid episode')
        finally:
            self.actor_rollout_wg.set_actor_device('cuda')
            after_rng=self.actor_rollout_wg.restore_rng()
            if after_rng!=before_rng or state_digest(self.train_dataloader.state_dict())!=before_sampler:
                raise RuntimeError('Evaluation changed training RNG or sampler state')
        write_json(out/'training_state_preserved.json',dict(passed=True,sampler_sha256=before_sampler,
                   worker_rng_sha256=before_rng,elapsed_seconds=time.monotonic()-start))

    def _save_checkpoint(self):
        c=self.config;step=self.global_steps;root=Path(c.trainer.default_local_dir)
        if step not in c.simplevla.evaluation_steps: raise RuntimeError('Unexpected save outside evaluation boundary')
        if source_fingerprint()!=json.loads((Path(c.simplevla.run_dir)/'acceptance/gates.json').read_text())['source_fingerprint']:
            raise RuntimeError('Source changed after runtime acceptance')
        reservation=FinalReservation.for_config(c)
        reservation.allocate()
        check_space(c)
        pending=root/f'.pending_step_{step}';final=root/f'global_step_{step}'
        if pending.exists() or final.exists(): raise RuntimeError('Checkpoint target exists; inspect before recovery')
        pending.mkdir()
        start=time.monotonic()
        with reservation.consume(pending), preserved_driver_rng():
            self.actor_rollout_wg.save_final_checkpoint(str(pending/'actor'),step)
            torch.save(self.train_dataloader.state_dict(),pending/'data.pt')
            torch.save(driver_rng(),pending/'driver_rng.pt')
            write_json(pending/'metrics.json',self.staged_metrics)
            publish(pending,final,dict(outer_step=step,optimizer_steps=self.optimizer_steps,world_size=4,
                    source_fingerprint=source_fingerprint(),config_fingerprint=self.config_fingerprint(),
                    previous_checkpoint=str(self.previous_checkpoint),parent_run=c.simplevla.parent_run,
                    state_contents=['fp32_model','optimizer','scheduler','worker_rng','driver_rng','sampler','step','bf16_hf']))
        reservation.release()
        # Do not delete anything until native state, BF16 export and pointer are durable.
        retire_previous(c,self.previous_checkpoint,final)
        self.previous_checkpoint=final
        if step!=self.total_training_steps:
            check_space(c,reservation.capacity);reservation.allocate()
        write_json(Path(c.simplevla.run_dir)/f'checkpoints/step-{step:06d}.json',
                   dict(committed=True,checkpoint=str(final),save_seconds=time.monotonic()-start,
                        optimizer_steps=self.optimizer_steps,storage=check_space(c)))
        self._evaluate_boundary(final)
