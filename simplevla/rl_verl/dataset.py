"""Frozen task-init cells; StatefulDataLoader owns epoch sampling and recovery."""
from dataclasses import asdict
from pathlib import Path
import torch
from torch.utils.data import Dataset
from simplevla.eval.contract import read_cells
from .contracts import MANIFEST_SHA, digest
from .deployment import LOCATIONS


class LiberoDataset(Dataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples=-1):
        paths = [data_files] if isinstance(data_files, str) else list(data_files)
        if len(paths) != 1 or digest(paths[0]) != MANIFEST_SHA:
            raise ValueError('First migration run requires the frozen 840-cell manifest')
        self.cells = list(read_cells(Path(paths[0])))
        if len(self.cells) != 840 or len({c.key for c in self.cells}) != 840:
            raise ValueError('Manifest identity/count mismatch')
        if any(c.init_id in (40,41,42,43) for c in self.cells):
            raise ValueError('Evaluation init in training manifest')
        storage=Path(__file__).resolve().parents[3]/'dualsys-storage'
        eval_files=[(storage/'runs/sft_554-10ep-20261203-151032/libero-epoch-010/manifest.tsv',
                     '512af63b1ac5e14acaac1b60dba222c3bc77d17828967eb6c3b2a93f802b2030'),
                    (storage/'data/captain-pro-800/manifest.tsv',
                     '22b986ac33ca64f7ece100ef2c9f73bbd53023fd9e2723d164eacbf45294150f')]
        if LOCATIONS:
            eval_files=[(Path(item['path']),item['sha256']) for item in LOCATIONS['evaluation_manifests']]
        train_states={(c.benchmark,c.suite,c.task_id,c.init_sha256) for c in self.cells}
        for path,sha in eval_files:
            if digest(path)!=sha:raise ValueError('Frozen evaluation manifest changed')
            overlap=train_states & {(c.benchmark,c.suite,c.task_id,c.init_sha256) for c in read_cells(path)}
            if overlap:raise ValueError(f'Train/evaluation initial-state overlap: {overlap}')
        if max_samples != -1:
            raise ValueError('Do not silently subset the frozen training manifest')

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, index):
        c = self.cells[index]
        return {'input_ids':torch.tensor([0],dtype=torch.long), 'raw_prompt': [{'role':'user','content':'online H1 observation'}],
                'data_source':'libero', 'agent_name':'simplevla_h1',
                'extra_info': {'cell': asdict(c), 'cell_key': c.key}}
