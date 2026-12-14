"""Train one resumable Qwen3.5 SFT epoch with the full-run LR schedule."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

from simplevla.eval.contract import write_json
from simplevla.sft.data import Collator, load_training_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings', required=True, type=Path)
    p.add_argument('--epoch', required=True, type=int)
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke-steps', type=int, default=0)
    a = p.parse_args()
    run = json.loads(a.settings.read_text())
    out = Path(run['out'])
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments
    historical = run.get('recipe') == 'a800-sft554'
    if historical:
        # The original SFT554 used the transformers defaults, without the RL kernels.
        from importlib.util import find_spec
        if any(find_spec(pkg) is not None for pkg in ('fla', 'causal_conv1d', 'flash_attn')):
            raise RuntimeError('Use the separate sft-a800 environment for SFT554')
    else:
        from simplevla.rl_verl.runtime import kernel_dispatch
    torch.set_num_threads(4)
    rank = int(os.environ.get('RANK', '0'))
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True
        Path(run['stop_files'][-1]).touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    opt = run['optimizer']
    rows = load_training_rows(Path(run['data']), Path(run['validation']),
                              allow_legacy_task_holdout=run.get('allow_legacy_task_holdout', False))
    if a.smoke_steps:
        audit = json.loads(Path(run['token_audit']).read_text())['rows']
        indices = list(dict.fromkeys(
            sorted(range(len(rows)), key=lambda i: audit[i]['tokens'], reverse=True)[:8]
            + sorted(range(len(rows)), key=lambda i: audit[i]['target_tokens'], reverse=True)[:8]))
        rows = [rows[i] for i in indices]
    training = TrainingArguments(
        output_dir=run['checkpoint_dir'], num_train_epochs=run['epochs'],
        max_steps=a.smoke_steps or -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=opt['accumulation'],
        learning_rate=opt['learning_rate'], warmup_steps=opt['warmup_ratio'],
        lr_scheduler_type='cosine', weight_decay=0.01, max_grad_norm=1.0,
        optim=opt.get('name', 'adamw_torch_fused'), bf16=True, tf32=None if historical else True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        deepspeed=run.get('deepspeed_config'),
        save_strategy='steps' if a.smoke_steps else 'epoch',
        save_steps=a.smoke_steps or 500, save_only_model=False,
        remove_unused_columns=False, report_to=[], logging_steps=1 if a.smoke_steps else 5,
        seed=run['seed'], data_seed=run['seed'],
        dataloader_num_workers=0, dataloader_pin_memory=historical,
        ddp_find_unused_parameters=False,
    )
    processor = AutoProcessor.from_pretrained(run['base_model'], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        run['base_model'], dtype=torch.bfloat16 if run.get('deepspeed_config') else torch.float32,
        local_files_only=True, **({} if historical else {'attn_implementation':'flash_attention_2'}))
    model.config.use_cache = False
    if not historical:
        model.config.text_config.use_cache = False
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError('full-parameter training required')
    if rank == 0:
        write_json(out / 'training_runtime.json', {
            'model':run['base_model'], 'parameters':sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters()),
            'routes':({'attention': model.config.text_config._attn_implementation, 'gdn':'torch'}
                      if historical else kernel_dispatch()), 'torch':torch.__version__,
            'precision':'BF16 ZeRO mixed precision' if run.get('deepspeed_config')
                        else 'FP32 parameters/Adam states with BF16 autocast',
            'smoke_steps':a.smoke_steps,
        })
    started = time.monotonic()

    class Callback(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if interrupted or any(Path(f).exists() for f in run['stop_files']):
                control.should_training_stop = True
                control.should_save = True
            if state.global_step % 5 == 0 or a.smoke_steps:
                write_json(out / f'worker-rank-{rank}.json', {
                    'pid':os.getpid(), 'rank':rank, 'step':state.global_step, 'epoch':state.epoch,
                    'elapsed_s':time.monotonic()-started,
                    'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                    'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
                })
            return control

        def on_epoch_end(self, args, state, control, **kw):
            if a.smoke_steps:
                return control
            if control.should_training_stop and not math.isclose(state.epoch, a.epoch, abs_tol=1e-6):
                control.should_save = True
                return control
            if not math.isclose(state.epoch, a.epoch, abs_tol=1e-6):
                raise RuntimeError(f'unexpected epoch boundary {state.epoch}, expected {a.epoch}')
            control.should_save = True
            control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            if rank == 0 and logs:
                record = dict(logs, step=state.global_step, epoch=state.epoch)
                if any(isinstance(v, (int,float)) and not math.isfinite(v) for v in record.values()):
                    raise RuntimeError(f'nonfinite training metric: {record}')
                with (out / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record)+'\n')

    trainer = Trainer(model=model, args=training, train_dataset=rows,
                      data_collator=Collator(processor, 8192), processing_class=processor,
                      callbacks=[Callback()])
    result = trainer.train(resume_from_checkpoint=str(a.resume) if a.resume else None)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if trainer.is_world_process_zero():
        ckpt = Path(run['checkpoint_dir']) / f'checkpoint-{trainer.state.global_step}'
        if not (ckpt/'trainer_state.json').exists() or not list(ckpt.glob('model*.safetensors')):
            raise RuntimeError(f'incomplete HF checkpoint: {ckpt}')
        state = dict(epoch=trainer.state.epoch, requested_epoch=a.epoch,
                     step=trainer.state.global_step, checkpoint=str(ckpt.resolve()),
                     train_metrics=result.metrics)
        name = ('smoke.json' if a.smoke_steps else f'epoch-{a.epoch:03d}.json'
                if math.isclose(trainer.state.epoch, a.epoch, abs_tol=1e-6) else 'paused_checkpoint.json')
        write_json(out / name, state)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
