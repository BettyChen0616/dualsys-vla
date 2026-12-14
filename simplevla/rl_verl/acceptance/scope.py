"""Bind deployment gates to the micro shape in the frozen numerical contract."""


def gradient_micros(config):
    if getattr(config.simplevla, 'deployment', None) in (
            'roilab201-four-3090', 'a800-2b-round2-gpu01234'):
        return (int(config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu),)
    # Preserve the original A800 release's dual-shape qualification.
    return (1, 4)
