"""Exact ZeRO-2/3 resume checks used by the GPU acceptance run."""
from pathlib import Path


def verify_optimizer(engine, checkpoint, rank):
    import torch
    root = Path(checkpoint) / 'resume'
    tag = (root / 'latest').read_text().strip()
    source = root / tag / f'bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt'
    saved = torch.load(source, map_location='cpu', weights_only=False, mmap=True)['optimizer_state_dict']
    live = engine.optimizer.state_dict()
    count = elements = 0

    def equal(a, b, name):
        nonlocal count, elements
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f'restored tensor metadata differs: {name}')
            if not torch.equal(a.detach().cpu(), b.detach().cpu()):
                raise ValueError(f'restored optimizer tensor differs: {name}')
            count += 1; elements += a.numel()
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f'restored state keys differ: {name}')
            for k in a:
                equal(a[k], b[k], f'{name}.{k}')
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                raise ValueError(f'restored list length differs: {name}')
            for i, (x, y) in enumerate(zip(a, b)):
                equal(x, y, f'{name}.{i}')
        elif a != b:
            raise ValueError(f'restored optimizer metadata differs: {name}')

    if 'fp32_flat_groups' in saved:
        optimizer_key, master_key = 'optimizer_state_dict', 'fp32_flat_groups'
    else:
        optimizer_key, master_key = 'base_optimizer_state', 'single_partition_of_fp32_groups'
    if optimizer_key not in live or master_key not in live:
        raise ValueError('optimizer checkpoint ZeRO stage differs from live optimizer')
    equal(live[optimizer_key], saved[optimizer_key], 'adam')
    equal(live[master_key], saved[master_key], 'fp32_master_weights')
    return {'rank': rank, 'tensors': count, 'elements': elements, 'exactly_equal': True,
            'checkpoint': str(source)}
