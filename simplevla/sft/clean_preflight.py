"""Validate every actual multimodal sample and run a real BF16 backward pass."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from simplevla.eval.contract import write_json
from simplevla.sft.clean_teacher import file_hash, read_rows
from simplevla.sft.data import Collator, load_training_rows, render_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base-model', default='/mnt/disk3/cs25-chenjy/models/Qwen3.5-4B')
    parser.add_argument('--tokens-only', action='store_true')
    parser.add_argument('--single-gpu', action='store_true', help='small engineering smoke only')
    args = parser.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    root = args.root
    rows = load_training_rows(root / 'train.jsonl', root / 'libero160.tsv')
    processor = AutoProcessor.from_pretrained(args.base_model, local_files_only=True)
    collate = Collator(processor, 8192)
    lengths, targets = [], []
    image_shapes = {}
    for index, row in enumerate(rows):
        # One full encoding per row. Prefix encoding checks and the real collator are
        # also used for all rows; no estimates or silent truncation at the tool answer.
        batch = collate([row])
        length = batch['input_ids'].shape[1]
        target = int((batch['labels'] != -100).sum())
        if not target or (batch['labels'][:, :1] != -100).any():
            raise ValueError('assistant boundary/loss mask check failed')
        lengths.append(length)
        targets.append(target)
        if index % 100 == 0:
            print(f'template/token/mask validation {index}/{len(rows)}, max={max(lengths)}', flush=True)
    # Freeze sources and every referenced media byte after all rewriting has finished.
    checked = set()
    for candidate in read_rows(root / 'candidate_manifest.jsonl'):
        for path, sha in {**candidate['source_files'], **candidate['image_hashes']}.items():
            if path not in checked:
                if file_hash(path) != sha:
                    raise ValueError(f'frozen source changed: {path}')
                checked.add(path)
    report = {'status': 'tokens_passed', 'rows': len(rows), 'cutoff_len': 8192,
              'longest_row_index': max(range(len(rows)), key=lengths.__getitem__),
              'max_tokens': max(lengths), 'min_tokens': min(lengths),
              'mean_tokens': sum(lengths) / len(lengths), 'min_target_tokens': min(targets),
              'max_target_tokens': max(targets), 'all_sources_unchanged': True,
              'files_verified': len(checked), 'template_sha256': file_hash(
                  Path(args.base_model) / 'chat_template.jinja'),
              'train_sha256': file_hash(root / 'train.jsonl'),
              'validation_sha256': file_hash(root / 'libero160.tsv')}
    write_json(root / 'preflight.json', report)
    if args.tokens_only:
        return
    if not args.single_gpu:
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc-per-node', '6', '--module', 'simplevla.sft.clean_backward',
                        '--root', str(root), '--base-model', args.base_model], check=True,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5'})
        if json.loads((root / 'preflight.json').read_text()).get('status') != 'passed':
            raise RuntimeError('distributed backward preflight did not pass')
        return
    # Exercise the longest sample and each actual tool, including the multimodal encoder.
    indices = [max(range(len(rows)), key=lengths.__getitem__)]
    for tool in ('sam', 'move_to', 'vla', 'stop'):
        match = next((i for i, row in enumerate(rows) if row['tool'] == tool), None)
        if match is not None and match not in indices:
            indices.append(match)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError('all model parameters must be trainable')
    losses = []
    for i in indices:
        batch = {k: v.to('cuda') if hasattr(v, 'to') else v for k, v in collate([rows[i]]).items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(**batch)
        loss = output.loss
        if not torch.isfinite(loss):
            raise ValueError('nonfinite preflight loss')
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise ValueError('missing/nonfinite gradients')
        losses.append({'row': i, 'tool': rows[i]['tool'], 'loss': float(loss.detach()),
                       'tokens': lengths[i], 'gradient_tensors': len(gradients)})
        model.zero_grad(set_to_none=True)
        del batch, output, loss, gradients
        torch.cuda.empty_cache()
        print(f'forward/backward passed: {losses[-1]}', flush=True)
    report.update(status='passed', backward_checks=losses,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write_json(root / 'preflight.json', report)


if __name__ == '__main__':
    main()
