"""Restore frozen successful sources using the minimal SFT-217 export rules."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

from simplevla.eval.contract import COLUMNS, Cell, read_cells, read_result, write_json
from simplevla.harness.protocol import parse_call
from simplevla.sft.clean_teacher import file_hash, read_rows, write_rows
from simplevla.sft.data import load_training_rows, reserved_task


def export_episode(candidate):
    """Keep original decisions/history; repair examples supervise only approved stops."""
    folder = Path(candidate['episode_dir']).resolve()
    rows, audit = [], []
    for turn in read_rows(folder / 'trajectory.jsonl'):
        reason = None
        if candidate['stop_repair_only'] and turn['turn'] not in candidate['allowed_turns']:
            reason = 'repair_prefix_not_supervised'
        elif turn.get('arguments') is None:
            reason = 'no_parsed_arguments'
        elif turn.get('receipt', {}).get('executed') is False:
            reason = 'tool_not_executed'
        if reason:
            audit.append({'cell': candidate['cell'], 'turn': turn['turn'],
                          'supervised': False, 'reason': reason})
            continue
        if turn.get('receipt', {}).get('status') == 'tool_error':
            raise ValueError(f"tool execution error: {candidate['cell']} turn {turn['turn']}")
        if parse_call(turn['tool'], turn['raw_arguments']) != turn['arguments']:
            raise ValueError(f"parsed arguments changed: {candidate['cell']}")
        if candidate['stop_repair_only'] and turn['tool'] != 'stop':
            raise ValueError('stop repair cannot supervise an action prefix')
        images = []
        for picture in turn['images']:
            path = (folder / picture['path']).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError(f'invalid source image: {path}')
            images.append({'label': picture['label'], 'path': str(path)})
        context = turn['context']
        rows.append({
            'harness_version': context.get('harness_version', 2 if 'goal_state' in context else 1),
            'context': context, 'images': images, 'decision': turn['decision'],
            'tool': turn['tool'], 'arguments': json.loads(turn['raw_arguments']),
            'source': {'cell': candidate['cell'], 'init_sha256': candidate['init_sha256'],
                       'turn': turn['turn'], 'episode_dir': str(folder),
                       'source_group': candidate['source_group'],
                       'stop_repair_only': candidate['stop_repair_only']},
        })
        if context.get('final_step_check'):
            audit.append({'cell': candidate['cell'], 'turn': turn['turn'],
                          'supervised': True, 'reason': 'legacy_budget_prompt_retained_verbatim'})
    if not rows or rows[-1]['tool'] != 'stop':
        raise ValueError(f"no terminal stop target: {candidate['cell']}")
    if candidate['stop_repair_only'] and len(rows) != len(candidate['allowed_turns']):
        raise ValueError('approved repair turn missing')
    return rows, audit


def check_original_217(rows, original):
    lookup = {(r['source']['init_sha256'], r['source']['turn']): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('duplicate initial-state/turn supervision')
    reference = read_rows(original)
    for old in reference:
        key = old['source']['init_sha256'], old['source']['turn']
        new = lookup[key]
        for field in ('context', 'decision', 'tool', 'arguments'):
            if new[field] != old[field]:
                raise ValueError(f'original 217 supervision changed: {key} {field}')
        old_version = old.get('harness_version', old['context'].get(
            'harness_version', 2 if 'goal_state' in old['context'] else 1))
        if old_version != new['harness_version'] or len(old['images']) != len(new['images']):
            raise ValueError(f'original 217 prompt changed: {key}')
        for a, b in zip(old['images'], new['images']):
            if a['label'] != b['label'] or file_hash(a['path']) != file_hash(b['path']):
                raise ValueError(f'original 217 frame changed: {key}')
    return {'rows_preserved_exactly': len(reference),
            'episodes_preserved': len({r['source']['init_sha256'] for r in reference}),
            'reference_sha256': file_hash(original)}


def prepare(staging, out, original):
    manifest = staging / 'candidate_manifest.jsonl'
    validation = staging / 'libero160.tsv'
    freeze = read_result(staging / 'source_freeze.json')
    if file_hash(manifest) != freeze['manifest_sha256'] or file_hash(validation) != freeze['validation_sha256']:
        raise ValueError('original source freeze changed')
    candidates = read_rows(manifest)
    held = read_cells(validation)
    held_hashes = {c.init_sha256 for c in held}
    held_keys = {(c.benchmark, c.suite, c.task_id, c.init_id) for c in held}
    seen, checked = set(), set()
    rows, episodes, audit = [], [], []
    for candidate in candidates:
        cell = Cell(**{key: candidate[key] for key in COLUMNS})
        key = cell.benchmark, cell.suite, cell.task_id, cell.init_id
        if (cell.key != candidate['cell'] or cell.init_sha256 in seen
                or cell.init_sha256 in held_hashes or key in held_keys
                or cell.init_id in range(40, 44) or reserved_task(*key[:3])):
            raise ValueError(f'duplicate/reserved/mismatched source: {cell.key}')
        seen.add(cell.init_sha256)
        for path, sha in {**candidate['source_files'], **candidate['image_hashes']}.items():
            if path not in checked:
                if file_hash(path) != sha:
                    raise ValueError(f'frozen original changed: {path}')
                checked.add(path)
        if not candidate['stop_repair_only']:
            result = read_result(Path(candidate['episode_dir']) / 'result.json')
            if (result.get('valid') is not True or result.get('success_at_stop') is not True
                    or result.get('init_state_sha256') != cell.init_sha256):
                raise ValueError(f'not a native strict successful source: {cell.key}')
        exported, notes = export_episode(candidate)
        rows.extend(exported)
        audit.extend(notes)
        episodes.append({**{k: v for k, v in candidate.items()
                            if k not in ('source_files', 'image_hashes')},
                         'supervised_turns': len(exported),
                         'tools': dict(Counter(r['tool'] for r in exported))})
    comparison = check_original_217(rows, original)
    by_suite = {}
    for suite in sorted({c['suite'] for c in candidates}):
        selected = [e for e in episodes if e['suite'] == suite]
        tools = Counter()
        for episode in selected:
            tools.update(episode['tools'])
        by_suite[suite] = {'episodes': len(selected), 'tasks': len({e['task_id'] for e in selected}),
                           'supervised_turns': sum(e['supervised_turns'] for e in selected),
                           'tools': dict(tools), 'mean_original_turns':
                           sum(e['turns'] for e in selected) / len(selected)}
    summary = {'time_beijing': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
               'policy': 'minimal_217_original_sources', 'episodes': len(episodes),
               'native_success_episodes': sum(not e['stop_repair_only'] for e in episodes),
               'stop_only_repairs': sum(e['stop_repair_only'] for e in episodes),
               'original_turns': sum(e['turns'] for e in episodes),
               'supervised_turns': len(rows), 'by_suite': by_suite,
               'tools': dict(Counter(r['tool'] for r in rows)),
               'harness_versions': dict(Counter(r['harness_version'] for r in rows)),
               'audit_counts': dict(Counter(r['reason'] for r in audit)),
               'source_files_verified': len(checked), 'original_217_comparison': comparison,
               'rewritten_decisions': 0, 'rewritten_contexts': 0,
               'validation_sha256': file_hash(validation), 'images_reference_frozen_sources': True}
    # Never overwrite a previous experiment or partially replace its data.
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, out / manifest.name)
    shutil.copyfile(validation, out / validation.name)
    shutil.copyfile(staging / 'source_freeze.json', out / 'original_source_freeze.json')
    write_rows(out / 'train.jsonl', rows)
    write_rows(out / 'episodes.jsonl', episodes)
    write_rows(out / 'export_audit.jsonl', audit)
    with (out / 'manifest.tsv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: c[k] for k in COLUMNS} for c in candidates)
    validated = load_training_rows(out / 'train.jsonl', out / 'libero160.tsv')
    if len(validated) != len(rows):
        raise ValueError('export validation row count changed')
    summary['train_sha256'] = file_hash(out / 'train.jsonl')
    write_json(out / 'dataset_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--original-217', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.staging.resolve(), args.out.absolute(), args.original_217.resolve())


if __name__ == '__main__':
    main()
