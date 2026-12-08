"""Response-only clipped GRPO surrogate; token-sum supports exact global scaling."""


def clipped_surrogate(logprobs, old_logprobs, advantages, mask, clip_low=.2, clip_high=.3):
    import torch
    if not (logprobs.shape == old_logprobs.shape == mask.shape):
        raise ValueError('logprob and response mask shapes differ')
    ratio = torch.exp(logprobs - old_logprobs.detach())
    advantage = torch.as_tensor(advantages, device=logprobs.device, dtype=logprobs.dtype)
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_low, 1 + clip_high) * advantage)
    return -(objective * mask).sum(), {
        'tokens': mask.sum().detach(),
        'clip_fraction': (((ratio < 1 - clip_low) | (ratio > 1 + clip_high)) * mask).sum().detach(),
        'log_ratio_abs_sum': ((logprobs - old_logprobs).abs() * mask).sum().detach(),
    }
