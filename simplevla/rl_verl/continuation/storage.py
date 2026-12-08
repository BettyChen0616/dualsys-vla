"""Physically reserve the next recovery point capacity and exchange it for written checkpoint blocks."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import threading
from ..configuration import WORK
from ..contracts import write_json


def check_space(c, additional=0):
    used = int(subprocess.check_output(["du", "-sx", "--block-size=1", str(WORK)], text=True).split()[0])
    free = shutil.disk_usage(WORK).free
    remaining = int(c.simplevla.project_budget_bytes) - used
    reserve = int(c.simplevla.min_free_gib) * 2**30
    report = dict(filesystem_free_bytes=free, project_used_bytes=used,
                  project_remaining_bytes=remaining, additional_bytes=int(additional),
                  filesystem_reserve_bytes=reserve)
    # The user's 10 GiB reserve protects filesystem free space. Project usage
    # separately remains <= 300 GB; it does not need another unused 10 GiB.
    if free < additional + reserve or remaining < additional:
        raise RuntimeError(f"Insufficient checkpoint capacity: {report}")
    return report


class FinalReservation:
    def __init__(self, root, capacity):
        self.root = Path(root)
        self.path = self.root / ".final_checkpoint_capacity"
        self.capacity = int(capacity)

    @classmethod
    def for_config(cls, c):
        return cls(c.trainer.default_local_dir,
                   int(c.simplevla.checkpoint_estimated_bytes) + int(c.simplevla.inference_estimated_bytes))

    def allocate(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if self.path.stat().st_size != self.capacity or self.path.stat().st_blocks * 512 < self.capacity:
                raise RuntimeError("Incomplete reservation requires inspection before reuse")
            return
        temp = self.path.with_suffix(".pending")
        try:
            with temp.open("xb") as stream:
                os.posix_fallocate(stream.fileno(), 0, self.capacity)
                os.fsync(stream.fileno())
            temp.rename(self.path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise

    def replenish(self):
        # Call only after the new checkpoint is committed and the previous checkpoint deleted.
        with self.path.open("r+b") as stream:
            os.posix_fallocate(stream.fileno(), 0, self.capacity)
            os.ftruncate(stream.fileno(), self.capacity)
            os.fsync(stream.fileno())

    @contextmanager
    def consume(self, pending, limit=None):
        """Release reserved blocks only as the output has occupied real blocks.

        The write uses the free-space buffer, while a small watcher exchanges
        allocated reservation blocks for output blocks. Other jobs cannot take
        the entire final-checkpoint allowance during the several-minute save.
        """
        pending = Path(pending)
        initial = self.path.stat().st_size
        limit = initial if limit is None else min(int(limit), initial)
        stop = threading.Event()
        errors = []
        def transfer():
            try:
                written = sum(p.stat().st_blocks * 512 for p in pending.rglob("*") if p.is_file())
            except FileNotFoundError:
                if not pending.exists(): return  # Atomic publication may race this watcher.
                raise
            if not pending.exists(): return
            target = initial - min(written, limit)
            with self.path.open("r+b") as stream:
                if target < os.fstat(stream.fileno()).st_size:
                    os.ftruncate(stream.fileno(), target)
        def watch():
            try:
                while not stop.wait(.5):
                    transfer()
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=watch, name="checkpoint-capacity", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            if pending.exists():
                transfer()
        if errors:
            raise RuntimeError("Checkpoint capacity watcher failed") from errors[0]

    def release(self):
        self.path.unlink()
