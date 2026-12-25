"""Benchmark settings; preserve the A800 numerical and checkpoint recipe."""
import math
from omegaconf import OmegaConf


def configure(c, paths):
    s = c.simplevla
    c.data.custom_cls.path = 'pkg://simplevla.robocasa.rl.dataset'
    c.data.custom_cls.name = 'RoboCasaDataset'
    c.data.robocasa_contract = {k: paths[k] for k in
        ('manifest_sha256', 'training_cells', 'evaluation_manifests')}
    steps_per_epoch = paths['training_cells'] // c.data.train_batch_size
    if steps_per_epoch < 1:
        raise ValueError('Training data must contain a complete batch')
    c.trainer.total_epochs = math.ceil(c.trainer.total_training_steps/steps_per_epoch)
    s.benchmark = 'robocasa365'
    s.group_identity_namespace = 'robocasa365-h1-epoch12-a800'
    s.env_module = 'simplevla.robocasa.rl.env_server'
    s.robocasa_host = paths['robocasa_host']
    s.env_python = paths['robocasa_host']['python']
    s.sam_python = paths['robocasa_host']['sam_python']
    s.pi_checkpoint = paths['robocasa_host']['rldx_checkpoint']
    s.sam_port, s.pi_port = 27314, 27321
    s.sam_url, s.vla_url = 'http://127.0.0.1:27314', 'http://127.0.0.1:27321'
    s.evaluation_steps = sorted(set(range(paths.get('eval_every',5), c.trainer.total_training_steps+1,
                                              paths.get('eval_every',5))) | {c.trainer.total_training_steps})
    s.inference_save_freq = paths.get('eval_every',5)
    s.evaluation_datasets = s.final_evaluation_datasets = ['robocasa340']
    s.evaluation_expected = s.final_evaluation_expected = 340
    s.evaluation_parallel = 32
    s.evaluation_ports = [27400, 27414, 27421]
    s.checkpoint_estimated_bytes = 56*2**30
    s.inference_estimated_bytes = 9*2**30
    s.placement_status = 'RLDX0_SAM1_EGL23; native DP4/TP4'
    s.training_cells = paths['training_cells']
    s.evaluation_settings = paths['evaluation_settings']


def validate(c):
    s = c.simplevla
    assert list(s.gpus) == [0,1,2,3] and (s.pi_gpu,s.sam_gpu) == (0,1)
    assert list(s.render_gpus) == [2,3] and s.envs == 32
    assert s.checkpoint_policy == 'async_raw_each_step_latest_only' and c.trainer.save_freq == 1
    assert s.training_cells // c.data.train_batch_size * c.trainer.total_epochs >= c.trainer.total_training_steps
    assert list(s.evaluation_datasets) == list(s.final_evaluation_datasets) == ['robocasa340']
    assert s.evaluation_expected == s.final_evaluation_expected == 340
    assert c.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu == c.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
