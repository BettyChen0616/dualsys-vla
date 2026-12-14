"""Freeze accepted H1 trajectories from multiple teachers into one SFT dataset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from simplevla.eval.contract import ROOT, read_cells, write_json
from simplevla.sft.audit_teacher_compat import audit
from simplevla.sft.data import Collator, load_training_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices', nargs='+', type=Path)
    p.add_argument('--bank', type=Path)
    p.add_argument('--validation', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--audit-model', type=Path)
    a = p.parse_args()
    if a.audit_model:
        from transformers import AutoProcessor
        rows = load_training_rows(a.out / 'train.jsonl', a.out / 'libero160.tsv')
        processor = AutoProcessor.from_pretrained(a.audit_model, local_files_only=True)
        collator = Collator(processor, 8192)
        entries = []
        for i, row in enumerate(rows):
            batch = collator([row])
            target = int((batch['labels'] != -100).sum())
            if target <= 0 or (batch['labels'][:, :1] != -100).any():
                raise ValueError(f'invalid supervision at row {i}')
            entries.append(dict(row=i, tokens=batch['input_ids'].shape[1], target_tokens=target,
                                images=len(row['images']), tool=row['tool']))
            if i % 500 == 0:
                print(f'{a.audit_model.name}: encoded {i}/{len(rows)}', flush=True)
        result = dict(status='passed', model=str(a.audit_model), rows=entries,
                      max_tokens=max(r['tokens'] for r in entries),
                      max_target_tokens=max(r['target_tokens'] for r in entries),
                      mean_tokens=sum(r['tokens'] for r in entries) / len(entries),
                      train_sha256=digest(a.out / 'train.jsonl'),
                      template_sha256=digest(a.audit_model / 'chat_template.jinja'))
        write_json(a.out / f'token_audit_{a.audit_model.name}.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'rows'}), flush=True)
        return
    if not a.indices or not a.bank or not a.validation:
        p.error('export requires indices, bank and validation')
    a.out.mkdir(parents=True, exist_ok=False)
    selected, duplicates, seen = [], [], set()
    for index in a.indices:
        for line in index.read_text().splitlines():
            row = json.loads(line)
            row['teacher'] = 'gpt' if 'pro_astra' in str(index) else 'qwen27'
            row['accepted_index'] = str(index.resolve())
            if row['init_sha256'] in seen:
                duplicates.append(row)
                continue
            seen.add(row['init_sha256'])
            selected.append(row)
    selected_index = a.out / 'episodes.jsonl'
    selected_index.write_text(''.join(json.dumps(r) + '\n' for r in selected))
    held = {c.init_sha256 for c in read_cells(a.validation)}
    held |= {c.init_sha256 for c in read_cells(a.bank / 'eval-seeds1-10.tsv')}
    held |= set(json.loads((ROOT / 'docs/collection_pro1600/captain-pro800-state-hashes.json').read_text())['state_hashes'])
    report, rows = audit(selected_index, eval_hashes=held)
    write_json(a.out / 'source_audit.json', report)
    write_json(a.out / 'duplicate_episodes.json', duplicates)
    if report['failed_episodes']:
        raise ValueError(f"{report['failed_episodes']} episodes failed audit; see source_audit.json")
    images = a.out / 'images'
    images.mkdir()
    copied, source_hashes = {}, {}
    by_cell = {e['episode_dir']:e for e in selected}
    for row in rows:
        entry = by_cell[row['source']['episode_dir']]
        row['source'].update(teacher=entry['teacher'], accepted_index=entry['accepted_index'])
        for im in row['images']:
            source = Path(im['path'])
            if str(source) not in copied:
                sha = digest(source)
                dest = images / f'{sha}{source.suffix.lower()}'
                if not dest.exists():
                    shutil.copy2(source, dest)
                copied[str(source)] = str(dest.resolve())
                source_hashes[str(source)] = sha
            im['path'] = copied[str(source)]
    for entry in selected:
        folder = Path(entry['episode_dir'])
        for name in ('trajectory.jsonl','result.json','config.json','system.txt','tools.json'):
            source_hashes[str(folder / name)] = digest(folder / name)
    train = a.out / 'train.jsonl'
    train.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    shutil.copy2(a.validation, a.out / 'libero160.tsv')
    checked = load_training_rows(train, a.out / 'libero160.tsv')
    assert len(checked) == len(rows)
    write_json(a.out / 'source_sha256.json', source_hashes)
    summary = dict(status='frozen', episodes=len(selected), supervised_turns=len(rows),
                   duplicate_episodes=len(duplicates),
                   teachers=dict(Counter(e['teacher'] for e in selected)),
                   by_suite=dict(Counter(e['suite'] for e in selected)),
                   tool_counts=dict(Counter(r['tool'] for r in rows)),
                   unique_images=len(list(images.iterdir())),
                   train_sha256=digest(train), validation_sha256=digest(a.out / 'libero160.tsv'),
                   evaluation_state_overlap=0, harness_framework=4, behavior_profile='h1',
                   protocol_version=1, policy='Strict accepted successes; first accepted source per state; '
                   'original decisions/context retained; copied and hashed images; no reasoning rewrite.',
                   semantic_review='Structural and strict environment-success checks; no new visual semantic review.')
    write_json(a.out / 'dataset_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
