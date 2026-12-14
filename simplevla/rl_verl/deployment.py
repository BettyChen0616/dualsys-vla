"""Optional host paths; the accepted A800 defaults remain unchanged."""
import json
import os
from pathlib import Path


def load_host(path=None):
    path = path or os.environ.get('SIMPLEVLA_RL_HOST_CONFIG')
    if not path:
        return {}
    config = json.loads(Path(path).read_text())
    if config.get('name') != 'roilab201-four-3090':
        raise ValueError('Unknown RL deployment profile')
    for key in ('model', 'manifest', 'storage', 'checkpoints', 'verl', 'python',
                'env_python', 'openpi_root', 'pi_checkpoint', 'sam_checkpoint',
                'egl_library_path', 'runtime_lock', 'fixture_source', 'cuda_home'):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f'Host profile needs an absolute {key} path')
    if config.get('gpus') != [0, 1, 2, 3]:
        raise ValueError('This profile is limited to physical GPUs 0–3')
    if config.get('envs') not in (16, 32):
        raise ValueError('Validate either 16 or 32 queue slots')
    if not 0.2 <= config.get('vllm_memory_fraction', 0) <= 0.35:
        raise ValueError('Unexpected colocated vLLM budget')
    if not config.get('evaluation_manifests'):
        raise ValueError('Frozen evaluation manifests are required')
    return config


HOST = load_host()


def load_paths():
    """Path-only relocation for A800; never enables the 3090 trainer policy."""
    path = os.environ.get('SIMPLEVLA_RL_PATHS')
    if not path:
        return {}
    value = json.loads(Path(path).read_text())
    required = ('model', 'manifest', 'storage', 'checkpoints', 'verl', 'runtime_lock',
                'fixture_source', 'env_python', 'egl_library_path', 'sam_checkpoint',
                'openpi_root', 'pi_checkpoint')
    for key in required:
        if not isinstance(value.get(key), str) or not Path(value[key]).is_absolute():
            raise ValueError(f'Expected absolute deployment path: {key}')
    if HOST:
        raise ValueError('Choose either 3090 HOST or A800 PATHS, not both')
    if value.get('experiment') not in (None, 'a800-2b-round2-gpu01234'):
        raise ValueError('Unknown A800 experiment')
    return value


PATHS = load_paths()
LOCATIONS = HOST or PATHS
