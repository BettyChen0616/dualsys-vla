#!/usr/bin/env python3
"""Check split isolation, multimodal templates, and untruncated SFT targets on CPU."""
import argparse
import json
from pathlib import Path
from simplevla.sft.data import Collator, load_training_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings', type=Path, required=True)
    a = p.parse_args()
    settings = json.loads(a.settings.read_text())
    rows = load_training_rows(Path(settings['data']), Path(settings['validation']),
                              allow_legacy_task_holdout=settings.get('allow_legacy_task_holdout', False))
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(settings['base_model'], local_files_only=True)
    collator = Collator(processor, 8192)
    entries = []
    for i, row in enumerate(rows):
        batch = collator([row])
        targets = int((batch['labels'] != -100).sum())
        if targets <= 0:
            raise ValueError(f'No supervised tokens: row {i}')
        entries.append(dict(row=i, tokens=batch['input_ids'].shape[1], target_tokens=targets))
        if i % 500 == 0:
            print(f'{i}/{len(rows)}', flush=True)
    Path(settings['token_audit']).write_text(json.dumps(dict(status='passed', rows=entries,
        episodes=len({r['source']['cell'] for r in rows}), max_tokens=max(e['tokens'] for e in entries)), indent=2)+'\n')
    print(settings['token_audit'])


if __name__ == '__main__':
    main()
