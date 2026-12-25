"""Pinned mixed pass@4 groups, disjoint from frozen task/initial-state evaluation."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from simplevla.rl_verl.contracts import digest


def read_cells(path, contract):
    if digest(path) != contract['manifest_sha256']:
        raise ValueError('Training manifest hash mismatch')
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(rows) != contract['training_cells'] or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Training manifest count/identity mismatch')
    evaluation = set()
    for item in contract['evaluation_manifests']:
        if digest(item['path']) != item['sha256']:
            raise ValueError('Evaluation manifest changed')
        for row in json.loads(Path(item['path']).read_text()):
            evaluation.add((row['task_name'],row['initial_state_sha256']))
    for r in rows:
        expected_key = f"{r['split']}/{r['task_name']}/seed-{r['seed']:02d}"
        if (r['benchmark'] != 'robocasa365' or r['key'] != expected_key or not 11 <= r['seed'] <= 49
                or r['successes'] not in (1,2,3) or len(r['initial_state_sha256']) != 64):
            raise ValueError(f'Invalid training group: {r["key"]}')
        if (r['task_name'],r['initial_state_sha256']) in evaluation:
            raise ValueError(f'Evaluation initial state in training: {r["key"]}')
    return rows


class RoboCasaDataset(Dataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples=-1):
        from simplevla.rl_verl.deployment import LOCATIONS
        paths = [data_files] if isinstance(data_files,str) else list(data_files)
        if len(paths) != 1 or max_samples != -1:
            raise ValueError('Use the complete frozen RoboCasa manifest')
        self.cells = read_cells(paths[0], LOCATIONS if config is None else config.robocasa_contract)

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, index):
        row = self.cells[index]
        cell = {k:row[k] for k in ('benchmark','split','task_name','seed','key','task_language')}
        cell['init_sha256'] = row['initial_state_sha256']
        return dict(input_ids=torch.tensor([0],dtype=torch.long),
                    raw_prompt=[{'role':'user','content':'online RoboCasa H1 observation'}],
                    data_source='robocasa365',agent_name='simplevla_h1',
                    extra_info={'cell':cell,'cell_key':cell['key']})
