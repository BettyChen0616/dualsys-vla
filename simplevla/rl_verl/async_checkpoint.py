"""Immutable native torch snapshots; disk workers never access live CUDA state."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import time

import torch

from .contracts import write_json


class NativeSnapshotWriter:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-io')
        self.future = None
        self.buffers = []

    def begin(self):
        if self.future is not None:
            self.future.result()
        if self.buffers:
            raise RuntimeError('Previous checkpoint snapshot was not submitted')

    @contextmanager
    def capture(self, manager, folder, rank, step):
        """Start disk I/O once all native shards are immutable, ahead of BF16 export."""
        self.begin()
        result = {}
        def sink(value, path):
            if result:
                raise RuntimeError('Unexpected extra native checkpoint shard')
            self.stage(value, path)
            if len(self.buffers) == 3:
                result.update(self.submit(folder, rank, step))
        manager._simplevla_snapshot_sink = sink
        try:
            yield result
            if not result:
                raise RuntimeError('Incomplete native snapshot. Verify the verl checkpoint patch')
        finally:
            del manager._simplevla_snapshot_sink

    def stage(self, value, path):
        # Serialization fixes both tensor storage and mutable Python metadata now.
        # BytesIO avoids disk I/O and never aliases parameters/Adam after return.
        buffer = io.BytesIO()
        torch.save(value, buffer)
        self.buffers.append((Path(path), buffer))

    def submit(self, folder, rank, step):
        buffers, self.buffers = self.buffers, []
        if len(buffers) != 3:
            raise RuntimeError('Expected model, optimizer and extra-state snapshots')
        size = sum(buffer.getbuffer().nbytes for _, buffer in buffers)
        self.future = self.executor.submit(self._write, buffers, Path(folder), rank, step)
        return {'rank':rank, 'step':step, 'snapshot_bytes':size}

    @staticmethod
    def _write(buffers, folder, rank, step):
        marker = folder / f'async-save-rank-{rank}.json'
        try:
            for path, buffer in buffers:
                with path.open('xb') as stream, buffer.getbuffer() as view:
                    stream.write(view)
                    stream.flush()
                    os.fsync(stream.fileno())
                buffer.close()
            write_json(marker, {'rank':rank, 'step':step, 'status':'complete'})
        except BaseException as error:
            write_json(marker, {'rank':rank, 'step':step, 'status':'failed', 'error':repr(error)})
            raise
        finally:
            for _, buffer in buffers:
                buffer.close()

    def close(self):
        try:
            if self.future is not None:
                self.future.result()
        finally:
            self.executor.shutdown(wait=True)


def wait_for_snapshots(folder, step, world_size=4, timeout=900):
    """Poll CPU markers rather than blocking GPU actors with a Ray wait RPC."""
    folder = Path(folder)
    deadline = time.monotonic() + timeout
    while True:
        complete = 0
        for rank in range(world_size):
            path = folder / f'async-save-rank-{rank}.json'
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            if record.get('rank') != rank or record.get('step') != step:
                raise RuntimeError(f'Checkpoint marker identity mismatch: {path}')
            if record.get('status') != 'complete':
                raise RuntimeError(f'Background checkpoint failed: {record}')
            complete += 1
        if complete == world_size:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Checkpoint step {step}: only {complete}/{world_size} ranks saved')
        time.sleep(.1)
