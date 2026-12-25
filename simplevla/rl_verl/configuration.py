"""Compose pinned verl defaults with the four-A800 P13/H1 contract."""
import json
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from .contracts import VERL_SHA, MANIFEST_SHA, digest
from .deployment import HOST, PATHS, LOCATIONS

ROBOCASA = LOCATIONS.get("benchmark") == "robocasa365"

PROJECT=Path(__file__).resolve().parents[2]
WORK=Path(LOCATIONS['checkpoints']).parent if LOCATIONS else PROJECT.parent.parent
STORAGE=Path(LOCATIONS['storage']) if LOCATIONS else PROJECT.parent/'dualsys-storage'
VERL=Path(LOCATIONS['verl']) if LOCATIONS else PROJECT.parent/'verl-simplevla'


def build(run_id,micro=None,total_steps=30,pi_gpu=0,sam_gpu=1,render_gpus=(2,3),overrides=(),batch_size=32,rollout_n=8):
    micro=(1 if HOST else 4) if micro is None else micro
    if micro not in (1,2,4,8,16) or 64%micro:raise ValueError('micro must divide local mini=64')
    model=LOCATIONS['model'] if LOCATIONS else json.loads((WORK/'ckpt/retained_models.json').read_text())['retained_qwen_models']['qwen4b_sft_epoch10_best']
    manifest=Path(LOCATIONS['manifest']) if LOCATIONS else STORAGE/'runs/grpo30-gpu23-20261205-183400/manifest.tsv'
    expected_manifest = LOCATIONS['manifest_sha256'] if ROBOCASA else MANIFEST_SHA
    if digest(manifest)!=expected_manifest:raise ValueError('Training manifest changed')
    if not run_id or '/' in run_id or run_id in ('.','..'):raise ValueError('Invalid run ID')
    with initialize_config_dir(config_dir=str(VERL/'verl/trainer/config'),version_base=None):
        c=compose(config_name='ppo_trainer')
    values={
      'algorithm.adv_estimator':'grpo_trajectory','algorithm.use_kl_in_reward':False,
      'algorithm.rollout_correction':None,
      'data.train_files':[str(manifest)],'data.val_files':[str(manifest)],'data.train_batch_size':batch_size,
      'data.max_prompt_length':7424,'data.max_response_length':768,'data.filter_overlong_prompts':False,
      'data.truncation':'error','data.return_raw_chat':True,'data.shuffle':True,'data.seed':42,
      'data.dataloader_num_workers':0,
      'data.custom_cls.path':'pkg://simplevla.rl_verl.dataset','data.custom_cls.name':'LiberoDataset',
      'actor_rollout_ref.model.path':model,'actor_rollout_ref.model.use_remove_padding':False,
      'actor_rollout_ref.model.use_fused_kernels':False,'actor_rollout_ref.model.enable_gradient_checkpointing':True,
      'actor_rollout_ref.model.override_config':{'use_cache':False,'text_config':{'use_cache':False},'attn_implementation':'flash_attention_2','head_dtype':'float32'},
      'actor_rollout_ref.actor.strategy':'fsdp','actor_rollout_ref.actor.optim.lr':5e-7,
      'actor_rollout_ref.actor.optim.weight_decay':.01,'actor_rollout_ref.actor.optim.clip_grad':1.,
      'actor_rollout_ref.actor.optim.lr_scheduler_type':'constant','actor_rollout_ref.actor.optim.lr_warmup_steps':0,
      'actor_rollout_ref.actor.ppo_mini_batch_size':batch_size,'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu':micro,
      'actor_rollout_ref.actor.use_dynamic_bsz':False,'actor_rollout_ref.actor.ppo_epochs':1,
      'actor_rollout_ref.actor.shuffle':False,'actor_rollout_ref.actor.use_kl_loss':False,
      'actor_rollout_ref.actor.entropy_coeff':0.,'actor_rollout_ref.actor.calculate_entropy':True,'actor_rollout_ref.actor.loss_agg_mode':'token-mean',
      'actor_rollout_ref.actor.clip_ratio_low':.2,'actor_rollout_ref.actor.clip_ratio_high':.2,
      'actor_rollout_ref.actor.clip_ratio_c':3.,'actor_rollout_ref.actor.policy_loss.loss_mode':'vanilla',
      'actor_rollout_ref.actor.fsdp_config.fsdp_size':4,'actor_rollout_ref.actor.fsdp_config.model_dtype':'fp32',
      'actor_rollout_ref.actor.fsdp_config.param_offload':False,
      'actor_rollout_ref.actor.fsdp_config.optimizer_offload':False,
      'actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size':1,
      'actor_rollout_ref.actor.fsdp_config.use_torch_compile':False,
      'actor_rollout_ref.actor.fsdp_config.mixed_precision':{'param_dtype':'bf16','reduce_dtype':'fp32','buffer_dtype':'fp32'},
      'actor_rollout_ref.actor.checkpoint.save_contents':['model','optimizer','extra'],
      'actor_rollout_ref.rollout.name':'vllm','actor_rollout_ref.rollout.mode':'async',
      'actor_rollout_ref.rollout.tensor_model_parallel_size':4,'actor_rollout_ref.rollout.data_parallel_size':1,
      'actor_rollout_ref.rollout.pipeline_model_parallel_size':1,
      'actor_rollout_ref.rollout.n':rollout_n,'actor_rollout_ref.rollout.temperature':.6,
      'actor_rollout_ref.rollout.logprobs_mode':'processed_logprobs',
      'actor_rollout_ref.rollout.top_p':1.,'actor_rollout_ref.rollout.top_k':-1,
      'actor_rollout_ref.rollout.max_model_len':8192,'actor_rollout_ref.rollout.max_num_seqs':32,
      'actor_rollout_ref.rollout.max_num_batched_tokens':8192,
      'actor_rollout_ref.rollout.gpu_memory_utilization':.35,
      'actor_rollout_ref.rollout.enforce_eager':False,'actor_rollout_ref.rollout.free_cache_engine':True,
      'actor_rollout_ref.rollout.enable_prefix_caching':True,
      'actor_rollout_ref.rollout.enable_chunked_prefill':True,
      'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu':micro,
      'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz':False,
      'actor_rollout_ref.rollout.agent.num_workers':32,
      'actor_rollout_ref.rollout.agent.agent_loop_manager_class':'simplevla.rl_verl.rollout_manager.H1RolloutManager',
      'actor_rollout_ref.rollout.checkpoint_engine.backend':'naive',
      'actor_rollout_ref.rollout.engine_kwargs.vllm':{'disable_custom_all_reduce':True,'hf_overrides':{'head_dtype':'float32'},'attention_config':{'backend':'FLASH_ATTN','flash_attn_version':2},'limit_mm_per_prompt':{'image':6,'video':0}},
      'trainer.n_gpus_per_node':4,'trainer.nnodes':1,'trainer.balance_batch':False,
      'trainer.total_epochs':max(2,(total_steps+25)//26),'trainer.total_training_steps':total_steps,
      'trainer.logger':['console','swanlab'],'trainer.project_name':'simplevla-rl-verl',
      'trainer.experiment_name':run_id,'trainer.val_before_train':False,'trainer.test_freq':-1,
      'trainer.save_freq':1,'trainer.max_actor_ckpt_to_keep':None,'trainer.resume_mode':'auto',
      'trainer.default_local_dir':str(WORK/'ckpt/rl-verl'/run_id),
      'ray_kwargs.ray_init.num_cpus':48,'ray_kwargs.ray_init.num_gpus':4,
      'ray_kwargs.ray_init.include_dashboard':False,'ray_kwargs.ray_init.object_store_memory':4*2**30,
    }
    for key,value in values.items():OmegaConf.update(c,key,value,force_add=True)
    OmegaConf.set_struct(c, False)
    c.simplevla=OmegaConf.create(dict(run_id=run_id,run_dir=str(STORAGE/'runs'/run_id),
       project_root=str(PROJECT),env_python=str(STORAGE/'envs/rpent/bin/python'),
       egl_library_path=str(STORAGE/'nvidia-egl-535.183.06'),
       gpus=[0,1,2,3],envs=32,pi_gpu=pi_gpu,sam_gpu=sam_gpu,render_gpus=list(render_gpus),
       sam_checkpoint=str(STORAGE/'models/sam3/sam3.pt'),openpi_root=str(PROJECT/'openpi'),
       pi_checkpoint=str(STORAGE/'cache/openpi/openpi-assets/checkpoints/pi05_libero'),
       sam_port=19314,pi_port=19321,sam_url='http://127.0.0.1:19314',
       batch_layout='p13_dp8',source_verl_sha=VERL_SHA,min_free_gib=20,project_budget_bytes=270_000_000_000,
       checkpoint_estimated_bytes=48*(2**30),inference_estimated_bytes=9*(2**30),placement_status='candidate_requires_measurement'))
    if PATHS:
        for name in ('env_python', 'egl_library_path', 'sam_checkpoint', 'openpi_root', 'pi_checkpoint'):
            c.simplevla[name] = PATHS[name]
        c.trainer.default_local_dir = str(Path(PATHS['checkpoints'])/'rl-verl'/run_id)
        c.simplevla.storage_scope = [str(STORAGE/'runs'/run_id), c.trainer.default_local_dir]
        c.simplevla.evaluation_manifests = PATHS['evaluation_manifests']
        # A800 keeps the latest native checkpoint only. No 3090 memory overrides.
        c.simplevla.group_identity_namespace = 'p13-h1-four-a800'
        c.simplevla.project_budget_bytes = 300_000_000_000
        c.simplevla.min_free_gib = 10
        c.simplevla.checkpoint_estimated_bytes = 56 * 2**30
        c.simplevla.checkpoint_policy = 'async_raw_each_step_latest_only'
        c.simplevla.inference_save_freq = 5
        c.simplevla.evaluation_steps = sorted(set(range(5, total_steps+1, 5)) | {total_steps})
        c.simplevla.evaluation_datasets = ['libero160']
        c.simplevla.final_evaluation_datasets = ['libero160','pro800']
        c.simplevla.evaluation_expected = 160
        c.simplevla.final_evaluation_expected = 960
        c.simplevla.evaluation_ports = [19500,19514,19521]
        c.data.simplevla_evaluation_manifests = PATHS['evaluation_manifests']
        if PATHS.get('experiment') == 'a800-2b-round2-gpu0123':
            c.simplevla.deployment = PATHS['experiment']
            c.simplevla.gpus = [0,1,2,3]
            c.simplevla.pi_gpu, c.simplevla.sam_gpu = 0, 1
            c.simplevla.evaluation_parallel = 32
            c.simplevla.evaluation_tool_gpu = 1
            c.simplevla.model_label = 'qwen35-2b-round2'
            c.simplevla.evaluation_datasets = ['libero160','pro800']
            c.simplevla.evaluation_expected = 960
            c.simplevla.checkpoint_estimated_bytes = 28 * 2**30
            c.simplevla.inference_estimated_bytes = 5 * 2**30
    if HOST:
        # Short infra probes stay local; enable cloud metrics for the formal 30-step run.
        c.trainer.logger=['console','swanlab'] if total_steps>=30 else ['console']
        c.simplevla.deployment=HOST['name']
        for name in ('env_python','egl_library_path','sam_checkpoint','openpi_root','pi_checkpoint'):
            c.simplevla[name]=HOST[name]
        c.simplevla.envs=HOST['envs']
        c.simplevla.sam_port=19814
        c.simplevla.pi_port=19821
        c.simplevla.sam_url='http://127.0.0.1:19814'
        c.simplevla.project_budget_bytes=300_000_000_000
        c.simplevla.checkpoint_estimated_bytes=28*2**30
        c.simplevla.inference_estimated_bytes=6*2**30
        c.simplevla.storage_scope=[str(STORAGE/'runs'/run_id),str(Path(HOST['checkpoints'])/'rl-verl'/run_id)]
        c.simplevla.evaluation_manifests=HOST['evaluation_manifests']
        c.simplevla.inference_save_freq=5
        c.simplevla.evaluation_steps=list(range(5,total_steps+1,5))
        c.simplevla.evaluation_datasets=['libero160']
        c.simplevla.evaluation_expected=160
        c.simplevla.evaluation_smoke_expected=1
        c.simplevla.evaluation_ports=[19800,19814,19821]
        c.simplevla.checkpoint_policy='async_raw_each_step_keep_hf_every5'
        # Retain all five-step exports; budget scales with the requested horizon.
        c.simplevla.project_budget_bytes=max(300_000_000_000,
            3*c.simplevla.checkpoint_estimated_bytes+
            (total_steps//5+1)*c.simplevla.inference_estimated_bytes+50*2**30)
        c.data.simplevla_evaluation_manifests=HOST['evaluation_manifests']
        c.trainer.default_local_dir=str(Path(HOST['checkpoints'])/'rl-verl'/run_id)
        c.actor_rollout_ref.rollout.agent.num_workers=HOST['envs']
        c.actor_rollout_ref.rollout.gpu_memory_utilization=HOST['vllm_memory_fraction']
        # DP4 placement groups reserve 12 CPUs; 32 H1 actors plus the driver
        # need a larger logical pool or 13 environment slots stay pending.
        c.ray_kwargs.ray_init.num_cpus=48
    if ROBOCASA:
        from simplevla.robocasa.rl.configuration import configure
        configure(c, LOCATIONS)
    if overrides:c=OmegaConf.merge(c,OmegaConf.from_dotlist(list(overrides)))
    validate(c)
    return c


def validate(c):
    a=c.actor_rollout_ref.actor;r=c.actor_rollout_ref.rollout;s=c.simplevla
    checks=[c.trainer.n_gpus_per_node==4,c.trainer.nnodes==1,a.strategy=='fsdp',a.fsdp_config.fsdp_size==4,
       r.tensor_model_parallel_size==4,r.data_parallel_size==1,r.pipeline_model_parallel_size==1,
       c.data.train_batch_size in (8,32),r.n in (4,8),s.envs in ((16,32) if HOST else (32,)),
       a.ppo_mini_batch_size==c.data.train_batch_size,
       (a.ppo_mini_batch_size*r.n)%(4*a.ppo_micro_batch_size_per_gpu)==0,
       not a.shuffle,not c.trainer.balance_batch,not c.algorithm.use_kl_in_reward,not a.use_kl_loss,
       not c.actor_rollout_ref.model.use_remove_padding,not c.actor_rollout_ref.model.use_fused_kernels,
       not a.fsdp_config.use_torch_compile,
       s.pi_gpu in s.gpus,s.sam_gpu in s.gpus,all(x in s.gpus for x in s.render_gpus),
       26*c.trainer.total_epochs>=c.trainer.total_training_steps]
    if not all(checks):raise ValueError('Override violates the four-GPU correctness contract')
    if ROBOCASA:
        from simplevla.robocasa.rl.configuration import validate as validate_robocasa
        validate_robocasa(c)
    if PATHS and not ROBOCASA:
        total = c.trainer.total_training_steps
        if (c.trainer.save_freq != 1 or s.inference_save_freq != 5 or
                list(s.evaluation_steps) != sorted(set(range(5, total+1, 5)) | {total}) or
                list(s.evaluation_datasets) != (['libero160','pro800'] if PATHS.get('experiment') else ['libero160']) or
                list(s.final_evaluation_datasets) != ['libero160','pro800'] or
                s.checkpoint_policy != 'async_raw_each_step_latest_only'):
            raise ValueError('A800 requires latest recovery and the five-step/final evaluation schedule')
        if PATHS.get('experiment') and (list(s.gpus) != [0,1,2,3] or
                s.pi_gpu != 0 or s.sam_gpu != 1 or list(s.render_gpus) != [2,3] or
                s.evaluation_parallel != 32 or s.evaluation_tool_gpu != 1 or
                s.evaluation_expected != 960 or s.final_evaluation_expected != 960):
            raise ValueError('Round2 requires DP4/TP4 on 0–3, PI0/SAM1, evaluation tools1 and 32 slots')
    if HOST:
        if list(s.gpus)!=[0,1,2,3] or s.pi_gpu!=0 or s.sam_gpu!=1 or list(s.render_gpus)!=[2,3]:
            raise ValueError('3090 deployment requires PI0/SAM1/EGL2,3 and DP4/TP4')
        if r.log_prob_micro_batch_size_per_gpu != a.ppo_micro_batch_size_per_gpu:
            raise ValueError('Old-policy/update micro shapes must match')
        if r.agent.num_workers != s.envs or r.gpu_memory_utilization > .35:
            raise ValueError('Unvalidated rollout concurrency or memory budget')
        if c.ray_kwargs.ray_init.num_cpus < s.envs+13:
            raise ValueError('Ray CPU pool cannot schedule all H1 slots plus DP4 and driver')
        if (c.trainer.save_freq!=1 or s.inference_save_freq!=5 or
                list(s.evaluation_steps)!=list(range(5,c.trainer.total_training_steps+1,5)) or
                list(s.evaluation_datasets)!=['libero160']):
            raise ValueError('3090 saves recovery each step and evaluates only LIBERO-160 every five steps')
