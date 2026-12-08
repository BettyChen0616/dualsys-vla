"""Reconstruct image inputs lazily and verify against the native sampling record."""
from pathlib import Path
import torch
from PIL import Image
from tensordict.tensorclass import NonTensorData, NonTensorStack
from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids
from .contracts import digest


def unwrap(v):
    return v.data if isinstance(v,NonTensorData) else v


def materialize(engine, batch):
    if 'images' not in batch or 'multi_modal_inputs' in batch:
        return False
    processor = engine.model_config.get_processor()
    values = []
    for i in range(batch.batch_size[0]):
        images = unwrap(batch['images'][i])
        if not images:
            values.append({})
            continue
        for entry in images:
            if digest(entry['path']) != entry['sha256']:
                raise ValueError(f"Image mutated since rollout: {entry['path']}")
        pil = [Image.open(e['path']).convert('RGB') for e in images]
        mm = build_multimodal_processor_inputs(processor,
            text=[unwrap(batch['raw_prompt'][i])], images=pil,
            mm_processor_kwargs=unwrap(batch['mm_processor_kwargs'][i]))
        if normalize_token_ids(mm) != list(unwrap(batch['prompt_ids'][i])):
            raise ValueError('Processor prompt token reconstruction drift')
        if mm['image_grid_thw'].tolist() != list(unwrap(batch['image_grid_thw'][i])):
            raise ValueError('Processor image grid drift')
        for key in ('input_ids','attention_mask','mm_token_type_ids'):
            mm.pop(key,None)
        grid = mm['image_grid_thw']
        mm['images_seqlens'] = torch.repeat_interleave(grid[:,1]*grid[:,2],grid[:,0])
        device = batch['input_ids'].device
        values.append({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in mm.items()})
        for img in pil:
            img.close()
    batch['multi_modal_inputs'] = NonTensorStack.from_list([NonTensorData(v) for v in values])
    return True
