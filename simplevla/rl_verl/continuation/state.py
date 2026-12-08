"""Stable state fingerprints and driver RNG preservation across evaluation."""
from contextlib import contextmanager
import hashlib
import random
import numpy as np
import torch


def state_digest(value):
    h = hashlib.sha256()
    def visit(v):
        h.update(type(v).__name__.encode())
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().contiguous()
            h.update(str((v.dtype, tuple(v.shape))).encode())
            h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=str): visit(key); visit(v[key])
        elif isinstance(v, (list, tuple)):
            for item in v: visit(item)
        else: h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def driver_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_driver_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])


@contextmanager
def preserved_driver_rng():
    state = driver_rng()
    try: yield
    finally: restore_driver_rng(state)
