"""Check representative and longest examples using the training ZeRO-3 path."""

import argparse
import math
from pathlib import Path

from simplevla.eval.contract import ROOT, read_result, write_json
from simplevla.sft.data import Collator, load_training_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base-model', default='/mnt/disk3/cs25-chenjy/models/Qwen3.5-4B')
    parser.add_argument('--engineering-two-gpu', action='store_true')
    args = parser.parse_args()
    import torch
    from transformers import (AutoModelForImageTextToText, AutoProcessor,
                              Trainer, TrainingArguments)
    report = read_result(args.root / 'preflight.json')
    if report.get('status') not in {'tokens_passed', 'passed'}:
        raise ValueError('all-row token/mask preflight must pass first')
    rows = load_training_rows(args.root / 'train.jsonl', args.root / 'libero160.tsv')
    selected = [report.get('longest_row_index', 0)]
    for tool in ('sam', 'move_to', 'vla', 'stop'):
        index = next((i for i, row in enumerate(rows) if row['tool'] == tool), None)
        if index is not None and index not in selected:
            selected.append(index)
    training = TrainingArguments(
        output_dir=str(args.root / 'backward_scratch'), max_steps=len(selected),
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=0., optim='sgd' if args.engineering_two_gpu else 'adamw_torch',
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        deepspeed=str(ROOT / 'VLN/LLaMA-Factory/examples/deepspeed/ds_z3_config.json'),
        save_strategy='no', report_to=[], remove_unused_columns=False,
        logging_steps=1, logging_nan_inf_filter=False, seed=42,
        ddp_find_unused_parameters=False, dataloader_num_workers=0,
        accelerator_config={'dispatch_batches': False})
    processor = AutoProcessor.from_pretrained(args.base_model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.bfloat16, local_files_only=True)
    model.config.use_cache = False
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError('full-model backward check requires every parameter trainable')

    class VerifiedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            loss = result[0] if return_outputs else result
            if not torch.isfinite(loss.detach()).all():
                raise ValueError('nonfinite distributed preflight loss')
            return result

    # No shuffle: at step i EVERY rank sees the same representative example, so
    # the longest multimodal sample is guaranteed to exercise backward on every GPU.
    class RepresentativeData(torch.utils.data.IterableDataset):
        def __iter__(self):
            for index in selected:
                for _ in range(training.world_size):
                    yield rows[index]

    trainer = VerifiedTrainer(model=model, args=training, train_dataset=RepresentativeData(),
                              data_collator=Collator(processor, 8192), processing_class=processor)
    trainer.train()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if trainer.is_world_process_zero():
        history = [r for r in trainer.state.log_history if 'loss' in r]
        if len(history) != len(selected) or any(
                not math.isfinite(r['loss']) or not math.isfinite(r.get('grad_norm', float('nan')))
                for r in history):
            raise ValueError('distributed forward/backward metrics incomplete or nonfinite')
        report.update(status='passed', distributed_backward={
            'world_size': training.world_size, 'zero_stage': 3,
            'optimizer': str(training.optim), 'selected_rows': selected,
            'tools': [rows[i]['tool'] for i in selected], 'history': history,
            'engineering_two_gpu': args.engineering_two_gpu})
        write_json(args.root / 'preflight.json', report)


if __name__ == '__main__':
    main()
