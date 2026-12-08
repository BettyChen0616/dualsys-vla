"""Keep new model weights separate from rollout data and experiment logs."""
import hashlib
import os
from pathlib import Path


def checkpoint_root():
    return Path(os.environ.get('DUALSYS_CKPT_ROOT') or Path.home() / 'ju' / 'ckpt').expanduser().resolve()


def checkpoint_directory(out, kind):
    """Stable per-run namespace, including when two log directories share a name."""
    if kind not in ('rl', 'sft'):
        raise ValueError('checkpoint kind must be rl or sft')
    run = Path(out).resolve()
    identity = hashlib.sha256(str(run).encode()).hexdigest()[:12]
    return checkpoint_root() / kind / f'{run.name}-{identity}'
