"""Flatten fresh full episodes; retain original behavior-policy response tokens."""
import gzip
import json
import math
from pathlib import Path

from simplevla.rl.reward import group_advantages


def flatten_groups(groups, policy_version, samples_per_group=4):
    if samples_per_group < 2:
        raise ValueError('GRPO needs at least two trajectories per group')
    rows = []
    for group in groups:
        if group['category'] != 'mixed' or not group['rl_eligible']:
            raise ValueError('only mixed, non-validation groups can update the actor')
        episodes = group['episodes']
        if (len(episodes) != samples_per_group
                or {e['sample_index'] for e in episodes} != set(range(samples_per_group))
                or len({e['sample_seed'] for e in episodes}) != samples_per_group):
            raise ValueError(f'expected {samples_per_group} distinct trajectories and sampling seeds')
        advantages = group_advantages([e['reward'] for e in episodes])
        for episode, advantage in zip(episodes, advantages):
            path = Path(episode['path'])
            result = json.loads((path / 'result.json').read_text())
            if (result.get('valid') is not True or result['policy_version'] != policy_version
                    or result['init_state_sha256'] != group['cell']['init_sha256']
                    or result['group_id'] != group['group_id']
                    or result['sample_index'] != episode['sample_index']
                    or result['sample_seed'] != episode['sample_seed']
                    or result['environment_seed'] != group['cell']['seed']
                    or int(result['success_at_stop']) != episode['reward']):
                raise ValueError('stale policy, infrastructure failure or mismatched initial state')
            with gzip.open(path / 'generations.jsonl.gz', 'rt') as source:
                generations = [json.loads(line) for line in source]
            if not generations:
                raise ValueError('valid trajectory has no sampled decisions')
            for row in generations:
                if (row['policy_version'] != policy_version or row['temperature'] != 1.0
                        or row['sample_seed'] != episode['sample_seed']
                        or row['top_p'] != 1.0 or row['top_k'] != -1):
                    raise ValueError('updates require fresh, untempered policy log probabilities')
                size = len(row['response_ids'])
                if size == 0 or size != len(row['response_logprobs']) or row['response_mask'] != [1] * size:
                    raise ValueError('response IDs, logprobs and mask must align')
                if not all(math.isfinite(x) for x in row['response_logprobs']):
                    raise ValueError('nonfinite behavior log probabilities')
                rows.append({**row, 'advantage': advantage, 'reward': episode['reward'],
                             'group_id': group['group_id'], 'episode_path': str(path)})
    return rows


def encode_decision(processor, row, max_length=8192):
    """Verify the multimodal prompt against vLLM, then append exact sampled IDs."""
    import torch
    from PIL import Image
    from simplevla.harness_v4.protocol import context_text, system_prompt, tool_schemas
    parts = [{'type': 'text', 'text': context_text(row['context'])}]
    images = []
    for item in row['images']:
        parts += [{'type': 'text', 'text': item['label']}, {'type': 'image'}]
        with Image.open(item['path']) as image:
            images.append(image.convert('RGB'))
    messages = [{'role': 'system', 'content': system_prompt('h1')}, {'role': 'user', 'content': parts}]
    prompt = processor.apply_chat_template(messages, tools=tool_schemas(1), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    features = processor(text=[prompt], images=images, return_tensors='pt', add_special_tokens=False)
    expected = torch.tensor([row['prompt_ids']], dtype=torch.long)
    if not torch.equal(features['input_ids'], expected):
        raise ValueError(f"vLLM / training prompt token mismatch in {row.get('episode_path', '?')} turn {row['turn']}")
    response = torch.tensor([row['response_ids']], dtype=torch.long)
    if expected.shape[1] + response.shape[1] > max_length:
        raise ValueError('trajectory exceeds model context; refusing target truncation')
    # Preserve image tensors; extend all token-aligned auxiliary tensors to the raw response.
    for name, value in list(features.items()):
        if name == 'input_ids':
            features[name] = torch.cat((value, response), dim=1)
        elif name == 'attention_mask':
            features[name] = torch.cat((value, torch.ones_like(response)), dim=1)
        elif name in ('token_type_ids', 'mm_token_type_ids'):
            features[name] = torch.cat((value, torch.zeros_like(response)), dim=1)
    return dict(features)


def collate_encoded_decisions(encoded, rows, pad_token_id, padding_rows=None):
    """Left-pad full multimodal decisions; right-align response-only targets."""
    import torch
    import torch.nn.functional as F
    if not rows or len(encoded) != len(rows):
        raise ValueError('need one encoded decision per row')
    padding_rows = [False] * len(rows) if padding_rows is None else padding_rows
    if len(padding_rows) != len(rows):
        raise ValueError('padding row flags differ from batch size')
    keys = set(encoded[0])
    if any(set(features) != keys for features in encoded):
        raise ValueError('multimodal features differ across rows')
    length = max(features['input_ids'].shape[1] for features in encoded)
    token_keys = {'input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids'}
    image_keys = {'pixel_values', 'image_grid_thw'}
    if keys - token_keys - image_keys:
        raise ValueError(f'unsupported batched features: {keys - token_keys - image_keys}')
    features = {}
    for key in keys:
        if key in token_keys:
            value = pad_token_id if key == 'input_ids' else 0
            features[key] = torch.cat([F.pad(item[key], (length - item[key].shape[1], 0), value=value)
                                       for item in encoded], dim=0)
        else:
            features[key] = torch.cat([item[key] for item in encoded], dim=0)
    width = max(len(row['response_ids']) for row in rows)
    targets = dict(response_ids=torch.zeros((len(rows), width), dtype=torch.long),
                   old_logprobs=torch.zeros((len(rows), width), dtype=torch.float32),
                   mask=torch.zeros((len(rows), width), dtype=torch.float32),
                   advantages=torch.tensor([row['advantage'] for row in rows], dtype=torch.float32)[:, None])
    for index, (row, padded) in enumerate(zip(rows, padding_rows)):
        size = len(row['response_ids'])
        targets['response_ids'][index, -size:] = torch.tensor(row['response_ids'])
        targets['old_logprobs'][index, -size:] = torch.tensor(row['response_logprobs'])
        if not padded:
            targets['mask'][index, -size:] = torch.tensor(row['response_mask'])
    return features, targets


def encode_microbatch(processor, rows, max_length=8192, padding_rows=None):
    encoded = [encode_decision(processor, row, max_length) for row in rows]
    return collate_encoded_decisions(encoded, rows, processor.tokenizer.pad_token_id, padding_rows)
