"""Match the evaluated baseline's input schedule and per-trajectory RNG identities."""
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .contracts import MANIFEST_SHA, digest, seed_for, write_json


def reference_directory(config):
    name=config.simplevla.get('comparison_reference_run')
    if not name:return None
    if '/' in name or name in ('.','..'):raise ValueError('Invalid comparison reference run')
    return Path(config.simplevla.run_dir).parent/name


def group_identity(config,step,index,cell_key):
    name=(config.simplevla.get('comparison_reference_run')
          or config.simplevla.get('group_identity_namespace') or config.simplevla.run_id)
    return hashlib.sha256(f'{name}:{step}:{index}:{cell_key}'.encode()).hexdigest()[:24]


def reference_jobs(config,step):
    reference=reference_directory(config)
    root=reference/f'rollouts/step-{step:06d}'
    attempts=[p for p in sorted(root.glob('attempt-*')) if (p/'summary.json').exists()]
    if len(attempts)!=1:raise RuntimeError(f'Ambiguous or missing completed baseline round: {root}')
    paths=sorted(attempts[0].glob('episode-*.job.json'))
    if len(paths)!=256:raise RuntimeError(f'Baseline round {step} is not 32 x 8')
    return [(p,json.loads(p.read_text())) for p in paths]


def verify_step(config,step,extras,uids):
    if reference_directory(config) is None:return
    jobs=reference_jobs(config,step)
    if len(extras)!=32 or len(uids)!=32:raise RuntimeError('Formal comparison requires 32 groups')
    for i,extra in enumerate(extras):
        for trial in range(8):
            _,job=jobs[i*8+trial]
            if (extra['cell']!=job['cell'] or str(uids[i])!=job['group_uid']
                    or job['trial_index']!=trial or job['policy_version']!=step-1):
                raise RuntimeError(f'Baseline data/seed identity mismatch at step={step}, group={i}, trial={trial}')


def verify_baseline(config,out):
    reference=reference_directory(config)
    if reference is None:return None
    from omegaconf import OmegaConf
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.trainer.main_ppo import create_rl_sampler
    from verl.utils.dataset.rl_dataset import collate_fn
    from .dataset import LiberoDataset
    baseline=json.loads((reference/'resolved_config.json').read_text())
    current=OmegaConf.to_container(config,resolve=True)
    for key in ('data','algorithm'):
        if current[key]!=baseline[key]:raise RuntimeError(f'Baseline {key} configuration differs')
    if config.trainer.total_training_steps!=6 or config.data.train_batch_size!=32 or config.actor_rollout_ref.rollout.n!=8:
        raise RuntimeError('Formal comparison requires six rounds of 32 x 8')
    if config.actor_rollout_ref.model.path!=baseline['actor_rollout_ref']['model']['path']:
        raise RuntimeError('Comparison must start from the same SFT checkpoint')
    actor=current['actor_rollout_ref']['actor'];old_actor=baseline['actor_rollout_ref']['actor']
    for key in ('optim','ppo_mini_batch_size','ppo_epochs','shuffle','clip_ratio_low','clip_ratio_high',
                'clip_ratio_c','policy_loss','loss_agg_mode','entropy_coeff','use_kl_loss','rollout_n'):
        if actor[key]!=old_actor[key]:raise RuntimeError(f'Baseline optimizer/objective differs: {key}')
    for key in ('temperature','top_p','top_k','prompt_length','response_length','n'):
        if current['actor_rollout_ref']['rollout'].get(key)!=baseline['actor_rollout_ref']['rollout'].get(key):
            raise RuntimeError(f'Baseline sampling configuration differs: {key}')
    manifest=Path(config.data.train_files[0])
    if digest(manifest)!=MANIFEST_SHA:raise RuntimeError('Training manifest changed')
    dataset=LiberoDataset(config.data.train_files)
    loader=StatefulDataLoader(dataset,batch_size=32,drop_last=True,num_workers=0,
                             collate_fn=collate_fn,sampler=create_rl_sampler(config.data,dataset))
    evidence=[];schedule=[];turn_count=0
    for step,batch in zip(range(1,7),loader):
        extras=list(batch['extra_info'])
        uids=[group_identity(config,step,i,e['cell_key']) for i,e in enumerate(extras)]
        verify_step(config,step,extras,uids)
        jobs=reference_jobs(config,step)
        for path,job in jobs:
            evidence.append(dict(path=str(path),sha256=digest(path)))
            # Compare recorded generation seeds, not only the reconstructed formula.
            generations=path.with_suffix('').with_suffix('')/'generations.jsonl.gz'
            with gzip.open(generations,'rt') as stream:
                for line in stream:
                    decision=json.loads(line)
                    expected=seed_for(42,step-1,job['group_uid'],job['trial_index'],decision['turn_id'])
                    if decision['sampling']['seed']!=expected:raise RuntimeError(f'Baseline RNG mismatch: {generations}')
                    turn_count+=1
        schedule.append(dict(step=step,groups=[dict(cell=e['cell'],cell_key=e['cell_key'],group_uid=u)
                                              for e,u in zip(extras,uids)],episodes=256))
    if len(schedule)!=6:raise RuntimeError('Incomplete comparison schedule')
    # The changed kernels and micro-batches may change generated trajectories;
    # the task/init order, RNG inputs, reward definition and curve axes stay fixed.
    report=dict(passed=True,reference_run=reference.name,reference_config_sha256=digest(reference/'resolved_config.json'),
        manifest=str(manifest),manifest_sha256=MANIFEST_SHA,training_cells=840,sampler_seed=42,
        groups_per_step=32,rollout_n=8,episodes_per_step=256,total_steps=6,
        initial_model=config.actor_rollout_ref.model.path,baseline_generation_seeds_verified=turn_count,
        generation_seed_identity=reference.name,schedule=schedule,reference_jobs=evidence,
        metrics_axis='outer step 1..6; each step contains 256 valid episodes',
        reward_key='rollout/reward_mean',entropy_key='actor/entropy',independent_swanlab_run=config.simplevla.run_id)
    write_json(Path(out)/'baseline_alignment.json',report)
    return report
