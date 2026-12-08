"""One on-policy GRPO update using two GPUs, BF16 and DeepSpeed ZeRO-2/3.

Batch complete decisions per GPU; accumulate all decisions from the selected groups
into exactly one optimizer update. No inference service may remain on these GPUs.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

from simplevla.eval.contract import write_json
from simplevla.rl.data import encode_microbatch
from simplevla.rl.loss import clipped_surrogate
from simplevla.rl.metrics import Metrics


def ds_config(settings, accumulation, world=2):
    micro = settings.get('micro_batch_per_gpu', 1)
    stage = settings.get('zero_stage', 3)
    if type(stage) is not int or stage not in (2, 3):
        raise ValueError('zero_stage must be 2 or 3')
    zero = dict(stage=stage, overlap_comm=False, contiguous_gradients=True,
                reduce_bucket_size=50_000_000)
    if stage == 3:
        zero.update(stage3_prefetch_bucket_size=50_000_000,
                    stage3_param_persistence_threshold=100_000,
                    stage3_gather_16bit_weights_on_model_save=True)
    return dict(train_micro_batch_size_per_gpu=micro, gradient_accumulation_steps=accumulation,
        train_batch_size=world * micro * accumulation, gradient_clipping=settings['max_grad_norm'],
        bf16={'enabled': True}, steps_per_print=100000,
        zero_optimization=zero, zero_allow_untested_optimizer=True)


def parameter_storage(parameter):
    """Local parameter shard for ZeRO-3, complete parameter for ZeRO-2."""
    return getattr(parameter, 'ds_tensor', parameter).detach().reshape(-1)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--verify-resume-state', action='store_true')
    p.add_argument('--resume-save-dir', type=Path,
                   help='optional separate checkpoint storage (e.g. RAM filesystem for acceptance tests)')
    a = p.parse_args()
    import numpy as np
    import torch
    import torch.distributed as dist
    import deepspeed
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.integrations import HfDeepSpeedConfig

    config = json.loads(a.config.read_text())
    settings = config['training']
    rows = [json.loads(line) for line in a.batch.read_text().splitlines()]
    if not rows or any(r['policy_version'] != config['policy_version'] for r in rows):
        raise ValueError('empty or stale on-policy batch')
    micro = settings['micro_batch_per_gpu']
    if not isinstance(micro, int) or micro < 1 or settings['kl_coefficient'] != 0:
        raise ValueError('two-GPU backend requires a positive microbatch and no reference-model KL')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed()
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise ValueError('this configuration is specifically for two GPUs')
    recorder = Metrics(config, a.out) if rank == 0 else None
    started = time.monotonic()
    if rank == 0:
        rollout_summary = a.batch.parent / 'rollout_summary.json'
        if rollout_summary.is_file():
            sampled = json.loads(rollout_summary.read_text())
            recorder.log({'micro_step': 0, 'rollout/collected_episodes': sampled['episodes'],
                          'rollout/collected_groups': sampled['groups'],
                          'rollout/collected_success_rate': sampled['successes'] / sampled['episodes'],
                          'rollout/samples_per_group': sampled['samples_per_group'],
                          'rollout/parallel': sampled['parallel'],
                          'rollout/kept_group_fraction': sampled['kept_groups'] / sampled['groups'],
                          'rollout/dynamic_sampling': int(sampled['dynamic_sampling'])})
        episodes = {row['episode_path']: row['reward'] for row in rows}
        recorder.log({'micro_step': 0, 'rollout/episodes': len(episodes),
                      'rollout/success_rate': sum(episodes.values()) / len(episodes),
                      'rollout/mixed_groups': len({row['group_id'] for row in rows}),
                      'rollout/decisions': len(rows),
                      'rollout/mean_turns': len(rows) / len(episodes)})
    random.seed(settings['seed']); np.random.seed(settings['seed']); torch.manual_seed(settings['seed'])
    random.Random(settings['seed'] + config['update_index']).shuffle(rows)
    accumulation = math.ceil(len(rows) / (world * micro))
    deepspeed_settings = ds_config(settings, accumulation, world)
    hf_ds_config = HfDeepSpeedConfig(deepspeed_settings)  # keep alive during model construction
    processor = AutoProcessor.from_pretrained(config['checkpoint'], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(config['checkpoint'], dtype=torch.bfloat16,
                                                      local_files_only=True)
    model.config.use_cache = False
    # Policy likelihoods must have no training-time dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=deepspeed_settings)
    if rank == 0:
        print('GRPO model and optimizer ready', flush=True)
    if a.resume:
        loaded, state = engine.load_checkpoint(str(a.resume / 'resume'), load_lr_scheduler_states=False)
        if loaded is None or state['next_update'] != config['update_index']:
            raise ValueError('optimizer checkpoint does not match update number')
        rng = torch.load(a.resume / f'rng-rank{rank}.pt', weights_only=False, map_location='cpu')
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda'], local_rank)
        if a.verify_resume_state:
            from simplevla.rl.acceptance import verify_optimizer
            verification = verify_optimizer(engine, a.resume, rank)
            np_state = np.random.get_state()
            numpy_equal = (np_state[0] == rng['numpy'][0]
                           and np.array_equal(np_state[1], rng['numpy'][1])
                           and np_state[2:] == rng['numpy'][2:])
            if (not torch.equal(torch.get_rng_state(), rng['torch'])
                    or not torch.equal(torch.cuda.get_rng_state(local_rank), rng['cuda'])
                    or random.getstate() != rng['python'] or not numpy_equal):
                raise ValueError('restored RNG state differs')
            verification['rng_equal'] = True
            write_json(a.out / f'resume_verification_rank{rank}.json', verification)
        if rank == 0:
            print(f'Restored optimizer at global step {engine.global_steps}', flush=True)
    engine.train()
    step_before = engine.global_steps
    skipped_before = engine.skipped_steps
    probe = next(p for p in engine.module.parameters() if parameter_storage(p).numel() > 0)
    probe_before = parameter_storage(probe)[:4096].float().clone()
    total_tokens = sum(sum(r['response_mask']) for r in rows)
    metrics = torch.zeros(4, device=engine.device, dtype=torch.float64)
    torch.cuda.synchronize()
    training_started = time.monotonic()
    for step in range(accumulation):
        step_started = time.monotonic()
        indices = [(step * world + rank) * micro + i for i in range(micro)]
        batch_rows = [rows[min(index, len(rows) - 1)] for index in indices]
        features, targets = encode_microbatch(processor, batch_rows, settings['max_length'],
                                               [index >= len(rows) for index in indices])
        features = {k: v.to(engine.device) for k, v in features.items()}
        targets = {k: v.to(engine.device) for k, v in targets.items()}
        response = targets['response_ids']
        # Full sequences and response targets share a right edge; padding has zero loss.
        logits = engine(**features, logits_to_keep=response.shape[1] + 1).logits[:, :-1].float()
        logprobs = logits.log_softmax(dim=-1).gather(-1, response[..., None]).squeeze(-1)
        loss_sum, stats = clipped_surrogate(logprobs, targets['old_logprobs'], targets['advantages'], targets['mask'],
                                            settings['clip_low'], settings['clip_high'])
        if not torch.isfinite(loss_sum):
            raise FloatingPointError('nonfinite policy loss')
        # DeepSpeed divides by GAS and averages across ranks. Undo both for token-mean loss.
        engine.backward(loss_sum * (world * accumulation / total_tokens))
        engine.step()
        metrics += torch.stack((loss_sum.detach().double(), stats['tokens'].double(),
                                stats['clip_fraction'].double(), stats['log_ratio_abs_sum'].double()))
        if step == 0 or (step + 1) % 5 == 0 or step + 1 == accumulation:
            aggregate = metrics.clone()
            dist.all_reduce(aggregate)
            gpu_memory = torch.tensor([torch.cuda.max_memory_allocated() / 2**30,
                                       torch.cuda.max_memory_reserved() / 2**30], device=engine.device)
            dist.all_reduce(gpu_memory, op=dist.ReduceOp.MAX)
            if rank == 0:
                progress = {'micro_step': step + 1, 'train/update': config['update_index'],
                    'train/loss': float(aggregate[0] / aggregate[1]),
                    'train/clip_fraction': float(aggregate[2] / aggregate[1]),
                    'train/mean_abs_log_ratio': float(aggregate[3] / aggregate[1]),
                    'train/response_tokens': int(aggregate[1]),
                    'train/learning_rate': settings['learning_rate'],
                    'train/micro_batch_per_gpu': micro,
                    'train/zero_stage': deepspeed_settings['zero_optimization']['stage'],
                    'system/decisions_per_second': min((step + 1) * world * micro, len(rows)) / (time.monotonic() - training_started),
                    'system/max_allocated_gib': float(gpu_memory[0]),
                    'system/max_reserved_gib': float(gpu_memory[1]),
                    'system/last_micro_step_seconds': time.monotonic() - step_started,
                    'system/elapsed_seconds': time.monotonic() - started}
                recorder.log(progress)
                print(json.dumps(progress), flush=True)
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - training_started
    dist.all_reduce(metrics)
    gradient_norm = float(engine.get_global_grad_norm())
    if not math.isfinite(gradient_norm) or gradient_norm <= 0:
        raise FloatingPointError(f'invalid gradient norm: {gradient_norm}')
    delta = (parameter_storage(probe)[:4096].float() - probe_before).abs().max()
    dist.all_reduce(delta, op=dist.ReduceOp.MAX)
    if engine.global_steps != step_before + 1 or engine.skipped_steps != skipped_before:
        raise RuntimeError('expected exactly one non-skipped optimizer update')
    a.out.mkdir(parents=True, exist_ok=True)
    if a.resume_save_dir:
        if rank == 0:
            a.resume_save_dir.mkdir(parents=True, exist_ok=False)
            (a.out / 'resume').symlink_to(a.resume_save_dir.resolve(), target_is_directory=True)
        dist.barrier()
    engine.save_checkpoint(str(a.out / 'resume'), tag=f"update-{config['update_index']:06d}",
                           client_state={'next_update': config['update_index'] + 1,
                                         'source_policy_version': config['policy_version']})
    torch.save({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state(local_rank)}, a.out / f'rng-rank{rank}.pt')
    saved = engine.save_16bit_model(str(a.out), 'pytorch_model.bin')
    if rank == 0:
        if not saved or not (a.out / 'pytorch_model.bin').is_file():
            raise RuntimeError('standalone actor checkpoint was not saved')
        engine.module.config.save_pretrained(a.out)
        if engine.module.generation_config is not None:
            engine.module.generation_config.save_pretrained(a.out)
        processor.save_pretrained(a.out)
        summary = dict(update_index=config['update_index'], decisions=len(rows),
            response_tokens=int(metrics[1]), loss=float(metrics[0] / metrics[1]),
            clip_fraction=float(metrics[2] / metrics[1]), mean_abs_log_ratio=float(metrics[3] / metrics[1]),
            gradient_norm=gradient_norm, accumulation=accumulation, world_size=world,
            micro_batch_per_gpu=micro, zero_stage=deepspeed_settings['zero_optimization']['stage'],
            training_seconds=training_seconds,
            decisions_per_second=len(rows) / training_seconds,
            parameter_probe_max_delta=float(delta), optimizer_steps=engine.global_steps - step_before,
            resumed_from=str(a.resume) if a.resume else None,
            elapsed_seconds=time.monotonic() - started,
            next_update=config['update_index'] + 1, policy_version=f"grpo-update-{config['update_index']:06d}")
        write_json(a.out / 'update.json', summary)
        recorder.log({'micro_step': accumulation, 'train/gradient_norm': gradient_norm,
                      'train/parameter_probe_max_delta': float(delta), 'train/optimizer_steps': 1})
        recorder.finish(summary)
        print(json.dumps(summary), flush=True)
    dist.barrier()


if __name__ == '__main__':
    main()
