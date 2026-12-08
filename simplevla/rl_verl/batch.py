"""Decision flattening: immutable image paths, strict lengths, masked dummy rows."""
import numpy as np
import torch
from tensordict import TensorDict
from verl.protocol import DataProto
from .contracts import validate_trajectories


def object_array(items):
    a = np.empty(len(items), dtype=object)
    a[:] = items
    return a


def flatten(trajectories, groups=32, n=8, policy_version=0, pad_token=0, meta=None, mini=256):
    if mini<=0 or mini%8:raise ValueError('Global mini must be a positive multiple of 8')
    validate_trajectories(trajectories, groups, n, policy_version)
    rows = []
    for t in trajectories:
        for d in t['decisions']:
            rows.append({**d, 'uid':t['group_uid'], 'trajectory_uid':t['trajectory_uid'],
                         'trajectory_reward':t['reward'], 'is_padding':False})
    real = len(rows)
    size = ((real+mini-1)//mini)*mini
    # Keep the multimodal forward path identical on every FSDP rank, even for
    # masked rows. A text-only dummy could skip vision collectives and deadlock.
    exemplar=min(rows,key=lambda d:len(d['prompt_ids'])+len(d['response_ids']))
    for i in range(size-real):
        rows.append({**exemplar,'uid':f'__padding__{i}','trajectory_uid':f'__padding__{i}',
                     'trajectory_reward':0.,'turn_id':-1,'is_padding':True})
    # Lengths are per-batch maxima, never silent truncation to a configured cap.
    pmax = max(len(d['prompt_ids']) for d in rows)
    rmax = max(len(d['response_ids']) for d in rows)
    prompts = torch.full((size,pmax),pad_token,dtype=torch.long)
    responses = torch.full((size,rmax),pad_token,dtype=torch.long)
    mask = torch.zeros(size,pmax+rmax,dtype=torch.long)
    rm = torch.zeros(size,rmax,dtype=torch.float32)
    resp_mask = torch.zeros(size,rmax,dtype=torch.long)
    logs = torch.zeros(size,rmax,dtype=torch.float32)
    pos = torch.zeros(size,4,pmax+rmax,dtype=torch.long)
    for i,d in enumerate(rows):
        p,r = len(d['prompt_ids']),len(d['response_ids'])
        prompts[i,pmax-p:] = torch.tensor(d['prompt_ids'])
        mask[i,pmax-p:pmax+r] = 1
        positions = torch.tensor(d['position_ids'])
        pos[i,:,pmax-p:pmax] = positions[:,:p]
        if r:
            responses[i,:r] = torch.tensor(d['response_ids'])
            if not d['is_padding']:resp_mask[i,:r] = 1
            logs[i,:r] = torch.tensor(d['response_logprobs'])
            rm[i,r-1] = d['trajectory_reward']
            pos[i,:,pmax:pmax+r] = positions[:,p:]
    fields = {k:object_array([d.get(k) for d in rows]) for k in
              ('uid','trajectory_uid','trajectory_reward','turn_id','is_padding','raw_prompt',
               'images','image_grid_thw','mm_processor_kwargs','prompt_ids')}
    fields['row_id'] = object_array([f"{d['trajectory_uid']}:{d['turn_id']}" for d in rows])
    tensors = TensorDict(dict(prompts=prompts,responses=responses,input_ids=torch.cat((prompts,responses),1),
                              attention_mask=mask,response_mask=resp_mask,rm_scores=rm,
                              rollout_log_probs=logs,position_ids=pos),batch_size=[size])
    info = dict(meta or {})
    rewards = [t['reward'] for t in trajectories]
    categories = [sum(t['reward'] for t in trajectories if t['group_uid']==g)
                  for g in dict.fromkeys(t['group_uid'] for t in trajectories)]
    info.update(simplevla_flattened=True, policy_version=policy_version,
                real_decisions=real,seqlen_sorted_indices=list(range(size)),
                vln_metrics={'rollout/reward_mean':sum(rewards)/len(rewards),
                             'rollout/valid_episodes':len(rewards),'rollout/groups':groups,
                             'rollout/mixed_groups':sum(0<x<n for x in categories),
                             'rollout/all_success':categories.count(n),'rollout/all_failure':categories.count(0),
                             'rollout/mean_turns':real/len(rewards),'update/real_decisions':real,
                             'update/padded_decisions':size-real, 'update/optimizer_steps':size//mini})
    return DataProto(batch=tensors,non_tensor_batch=fields,meta_info=info)
