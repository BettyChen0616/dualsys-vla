"""Fail-closed identities, complete groups and canonical P13 decision layout."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

VERL_SHA = '60c9749c82cedacf968ba28acdef2f4ba023e5e7'
MANIFEST_SHA = '764daf49ce121b900347b79a33e454f0ba619be98804bd4f731dd4ee39f7cc67'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def seed_for(run_seed, step, group, trial, turn):
    key = f'v1:{run_seed}:{step}:{group}:{trial}:{turn}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'big') & 0x7fffffff


def p13_minibatches(size, mini=256):
    if size <= 0 or size % mini or mini % 8:
        raise ValueError('Decision count must be positive and padded to mini divisible by 8')
    return [[i for r in range(8)
             for i in range(r*(size//8)+k*(mini//8), r*(size//8)+(k+1)*(mini//8))]
            for k in range(size//mini)]


def p13_dispatch_order(size, dp, mini=256):
    if dp not in (2, 4, 8) or mini % dp:
        raise ValueError('Unsupported DP/mini topology')
    batches = p13_minibatches(size, mini)
    return [i for rank in range(dp) for batch in batches
            for i in batch[rank*(mini//dp):(rank+1)*(mini//dp)]]


def validate_trajectories(trajectories, groups, n, policy_version):
    if len(trajectories) != groups*n:
        raise ValueError(f'Incomplete rollout: {len(trajectories)} != {groups*n}')
    group_trials, ids = defaultdict(set), set()
    for t in trajectories:
        uid = t['trajectory_uid']
        if uid in ids or t['policy_version'] != policy_version or not t['result'].get('valid'):
            raise ValueError(f'Invalid/duplicate/stale trajectory: {uid}')
        ids.add(uid)
        g, trial = t['group_uid'], t['trial_index']
        if trial in group_trials[g]:
            raise ValueError(f'Duplicate group trial: {g}/{trial}')
        group_trials[g].add(trial)
        if not t['decisions'] or t['reward'] != float(t['result']['success_at_stop']):
            raise ValueError(f'Empty trajectory or wrong strict reward: {uid}')
        for idx, d in enumerate(t['decisions']):
            if d['turn_id'] != idx:
                raise ValueError('Turn order mismatch')
            validate_decision(d)
    if len(group_trials) != groups or any(v != set(range(n)) for v in group_trials.values()):
        raise ValueError('Missing/extra GRPO group or trial')


def validate_decision(d, prompt_limit=7424, response_limit=768):
    p, r = d['prompt_ids'], d['response_ids']
    if not p or not r or len(p)>prompt_limit or len(r)>response_limit:
        raise ValueError('Empty/overlong generation; truncation is forbidden')
    if d['response_mask'] != [1]*len(r):
        raise ValueError('Every native sampled response token must be retained')
    logs = d['response_logprobs']
    if len(logs) != len(r) or not all(math.isfinite(x) for x in logs):
        raise ValueError('Missing/nonfinite rollout logprobs')
    pos = d['position_ids']
    if len(pos) != 4 or any(len(axis) != len(p)+len(r) for axis in pos):
        raise ValueError('Expected four-axis processor positions')
