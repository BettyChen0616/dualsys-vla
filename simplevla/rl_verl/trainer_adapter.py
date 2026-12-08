"""Small explicit hooks around the pinned native trainer/engine, no union monkey patch."""
import hashlib
import math
import json
import os
from pathlib import Path
import random
import shutil
import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from .contracts import p13_dispatch_order,p13_minibatches,write_json
from .metrics import CommittedLogger
from .preflight import source_fingerprint,space


class H1Trainer(RayPPOTrainer):
    logger_cls=CommittedLogger

    def fit(self):
        error=None
        try:return super().fit()
        except BaseException as exc:
            error=repr(exc)
            raise
        finally:
            if 'swanlab' in self.config.trainer.logger:
                import swanlab
                try:run=swanlab.get_run()
                except RuntimeError:pass
                else:run.finish(state='crashed' if error else 'success',error=error)

    def _get_gen_batch(self,batch):
        self.optimizer_steps=getattr(self,'optimizer_steps',0)
        # Stable group and trial identity, independent of worker completion order.
        from .comparison import group_identity,verify_step
        extras=batch.non_tensor_batch['extra_info']
        for i,extra in enumerate(extras):
            batch.non_tensor_batch['uid'][i]=group_identity(self.config,self.global_steps,i,extra['cell_key'])
        verify_step(self.config,self.global_steps,extras,batch.non_tensor_batch['uid'])
        write_json(Path(self.config.simplevla.run_dir)/f'phases/step-{self.global_steps:06d}-rollout.json',
                   self.actor_rollout_wg.set_actor_device('cpu'))
        return super()._get_gen_batch(batch)

    def _merge_rollout_batch(self,batch,output):
        if not output.meta_info.get('simplevla_flattened'):
            raise ValueError('H1 manager did not return explicit decision batch')
        if output.meta_info['policy_version']!=self.global_steps-1:
            raise ValueError('Rollout weight version mismatch')
        for key in ('temperature','eos_token_id','pad_token_id','global_steps'):
            if key in batch.meta_info:output.meta_info.setdefault(key,batch.meta_info[key])
        return output

    def _after_rollout(self):
        # Base trainer already slept all TP ranks; manager closed every env/tool.
        write_json(Path(self.config.simplevla.run_dir)/f'phases/step-{self.global_steps:06d}-update.json',
                   self.actor_rollout_wg.set_actor_device('cuda'))

    def _compute_old_log_prob(self,batch):
        # Identical DP ownership and micro-batch padding for the frozen anchor
        # and update. BF16 kernels need not be invariant to batch shape.
        dp=self._get_dp_size(self.actor_rollout_wg,'actor')
        mini=self.config.actor_rollout_ref.actor.ppo_mini_batch_size*self.config.actor_rollout_ref.rollout.n
        order=p13_dispatch_order(len(batch),dp,min(mini,len(batch)))
        old,mfu=super()._compute_old_log_prob(batch[order])
        return old[np.argsort(order)],mfu

    def _update_actor(self,batch):
        dp=self._get_dp_size(self.actor_rollout_wg,'actor')
        if dp!=4:raise ValueError(f'Expected actor DP4, got {dp}')
        mini=self.config.actor_rollout_ref.actor.ppo_mini_batch_size*self.config.actor_rollout_ref.rollout.n
        order=p13_dispatch_order(len(batch),dp,mini)
        mb=p13_minibatches(len(batch),mini)
        denominators=[int(batch.batch['response_mask'][ids].sum()) for ids in mb]
        if not all(denominators):raise ValueError('Entire optimizer mini-batch has zero valid tokens')
        root=Path(self.config.simplevla.run_dir)
        write_json(root/f'updates/step-{self.global_steps:06d}-layout.json',
                   dict(dispatch_order=order,minibatches=[[str(batch.non_tensor_batch['row_id'][i]) for i in ids] for ids in mb],
                        response_token_denominators=denominators))
        # Use the same row grouping as the frozen old-anchor calculation.
        result=super()._update_actor(batch[order])
        self.optimizer_steps=getattr(self,'optimizer_steps',0)+len(mb)
        result.meta_info['metrics']['actor/optimizer_steps_total']=self.optimizer_steps
        from verl.utils.metric import reduce_metrics
        values=reduce_metrics(result.meta_info['metrics'])
        for key in ('actor/grad_norm','actor/pg_loss','actor/entropy_loss'):
            if key in values and not math.isfinite(float(values[key])):
                raise RuntimeError(f'Nonfinite update metric: {key}={values[key]}')
        precision=self.actor_rollout_wg.precision_report()
        write_json(root/f'updates/step-{self.global_steps:06d}-precision.json',precision)
        for rank in precision:
            if rank['parameter_dtypes']!=['torch.float32'] or any(x!='torch.float32' for x in rank['gradient_dtypes']):
                raise RuntimeError(f'FP32 master/gradient contract violated: {rank}')
        if self.global_steps in (1,3,self.total_training_steps):
            from .sync_probe import verify
            probe=verify(self)
            result.meta_info['metrics']['sync/probe_logprob_mae']=probe['mae']
            result.meta_info['metrics']['sync/probe_logprob_p99']=probe['p99']
        return result

    def config_fingerprint(self):
        data=OmegaConf.to_container(self.config,resolve=True)
        return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

    def _stage_step_metrics(self,metrics,batch,actor_metrics):
        core={**metrics,**actor_metrics,**batch.meta_info.get('vln_metrics',{}),
              'training/global_step':self.global_steps}
        self.staged_metrics={'step':self.global_steps,'data':core}
        write_json(Path(self.config.simplevla.run_dir)/f'metrics-staging/step-{self.global_steps:06d}.json',self.staged_metrics)

    def _save_checkpoint(self):
        root=Path(self.config.trainer.default_local_dir)
        root.mkdir(parents=True,exist_ok=True)
        is_final=self.global_steps==self.total_training_steps
        need=int(self.config.simplevla.checkpoint_estimated_bytes)
        if is_final:need+=int(self.config.simplevla.inference_estimated_bytes)
        space(self.config,need)
        final=root/f'global_step_{self.global_steps}'
        pending=root/f'.pending_step_{self.global_steps}'
        if final.exists() or pending.exists():raise RuntimeError('Checkpoint target already exists; inspect before reuse')
        pending.mkdir()
        if is_final:
            self.actor_rollout_wg.save_final_checkpoint(str(pending/'actor'),self.global_steps)
        else:
            self.actor_rollout_wg.save_checkpoint(str(pending/'actor'),None,self.global_steps,max_ckpt_to_keep=None)
        torch.save(self.train_dataloader.state_dict(),pending/'data.pt')
        torch.save(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()),pending/'driver_rng.pt')
        write_json(pending/'metrics.json',self.staged_metrics)
        files=[]
        for kind in ('model','optim','extra_state'):
            for rank in range(4):
                p=pending/'actor'/f'{kind}_world_size_4_rank_{rank}.pt'
                if not p.exists() or p.stat().st_size<=0:raise RuntimeError(f'Missing checkpoint shard: {p}')
                files.append({'path':str(p.relative_to(pending)),'bytes':p.stat().st_size})
        if is_final:
            hf=pending/'actor/huggingface'
            weights=sorted(hf.glob('*.safetensors'))
            if not weights:raise RuntimeError('Final checkpoint lacks inference weights')
            files.extend({'path':str(p.relative_to(pending)),'bytes':p.stat().st_size} for p in weights)
        write_json(pending/'commit.json',dict(outer_step=self.global_steps,optimizer_steps=self.optimizer_steps,
            source_fingerprint=source_fingerprint(),config_fingerprint=self.config_fingerprint(),world_size=4,files=files))
        # fsync before publishing the directory and latest pointer.
        for p in pending.rglob('*'):
            if p.is_file():
                with p.open('rb') as f:os.fsync(f.fileno())
        pending.rename(final)
        temp=root/'.latest.tmp'
        with temp.open('w') as f:
            f.write(str(self.global_steps));f.flush();os.fsync(f.fileno())
        temp.replace(root/'latest_checkpointed_iteration.txt')
        if is_final:
            write_json(root/'inference_model.json',dict(step=self.global_steps,
                path=str(final/'actor/huggingface'),dtype='bfloat16',format='safetensors'))
            with (root/'inference_model.json').open('rb') as f:os.fsync(f.fileno())
        fd=os.open(root,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        for old in root.glob('global_step_*'):
            if old!=final and (old/'commit.json').exists():shutil.rmtree(old)

    def _load_checkpoint(self):
        root=Path(self.config.trainer.default_local_dir)
        latest=root/'latest_checkpointed_iteration.txt'
        self.optimizer_steps=0
        if self.config.trainer.resume_mode=='disable':return
        if self.config.trainer.resume_mode!='auto':raise ValueError('First implementation resumes only committed local latest')
        if not latest.exists():return
        step=int(latest.read_text());folder=root/f'global_step_{step}'
        commit=json.loads((folder/'commit.json').read_text())
        if commit['world_size']!=4 or commit['source_fingerprint']!=source_fingerprint():
            raise RuntimeError('Checkpoint topology/source mismatch')
        if commit.get('config_fingerprint')!=self.config_fingerprint():
            raise RuntimeError('Checkpoint configuration mismatch')
        for info in commit['files']:
            if (folder/info['path']).stat().st_size!=info['bytes']:raise RuntimeError('Truncated checkpoint')
        super()._load_checkpoint()
        self.optimizer_steps=commit['optimizer_steps']
        rng=torch.load(folder/'driver_rng.pt',weights_only=False)
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
