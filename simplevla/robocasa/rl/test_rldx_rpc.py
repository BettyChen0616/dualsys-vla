"""Regression coverage for metadata starvation and private RLDX sessions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import time

import numpy as np
import pytest

from simplevla.robocasa.configuration import activate
activate()
from rpent.robots.components.vla_facade_base import BaseVLAFacade
from rpent.utils.rpc.http_rpc import HttpRpcClient
from rpent.utils.rpc.rpc_client import RpcError
from .rldx_server import FairRoboCasaVLAFacade, FifoLock


class FakePolicy:
    def __init__(self):
        self.active = 0
        self.peak = 0
        self.calls = []
        self.resets = []

    def get_action(self, obs, options):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            time.sleep(.005)
            self.calls.append(options['session_ids'][0])
            return {'label': obs['label'], 'session': options['session_ids'][0]}, {}
        finally:
            self.active -= 1

    def reset(self, options):
        assert self.active == 0
        self.resets.append(options['session_ids'][0])


class FixtureFacade(FairRoboCasaVLAFacade):
    def __init__(self):
        BaseVLAFacade.__init__(self, enable_sessions=True)
        self._dispatch_lock = FifoLock()
        self.policy = FakePolicy()
        self._vdi = np.asarray([0])
        self._hist_maxlen = 2


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.001)


def test_metadata_responds_while_inference_and_session_close_are_waiting():
    f = FixtureFacade()
    f.register_session('live')
    f.register_session('closing')
    with ThreadPoolExecutor(max_workers=2) as pool:
        with f._dispatch_lock.write():
            closing = pool.submit(f.drop_session, 'closing')
            wait_for(lambda: f._dispatch_lock.issued == 2)
            metadata = pool.submit(f._dispatch, 'vla.get_modality_config', (), {}, session_id='live')
            assert metadata.result(timeout=.5) == {'video_delta_indices': [0], 'hist_maxlen': 2}
            assert not closing.done()
        assert closing.result(timeout=2)['ok']
    assert f.policy.resets == ['closing']
    with pytest.raises(RpcError):
        f._dispatch('vla.get_modality_config', (), {}, session_id='unregistered')


def test_fifo_prevents_later_requests_overtaking_waiters():
    lock = FifoLock()
    order = []
    def use(i):
        with lock.write():
            order.append(i)
    with ThreadPoolExecutor(max_workers=32) as pool:
        with lock.write():
            pending = []
            for i in range(32):
                pending.append(pool.submit(use, i))
                wait_for(lambda: lock.issued == i + 2)
        for future in pending:
            future.result(timeout=3)
    assert order == list(range(32))
    with pytest.raises(ValueError):
        with lock.write():
            raise ValueError('release after failed inference')
    with lock.write():
        assert lock.serving + 1 == lock.issued


@contextmanager
def server(facade):
    srv = facade._bind_and_announce('http', '127.0.0.1', 0, facade._dispatch)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{srv.server_address[1]}'
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_32_http_sessions_preserve_predictions_resets_and_metadata():
    f = FixtureFacade()
    barrier = threading.Barrier(32)
    with server(f) as url:
        def run(i):
            client = HttpRpcClient(url, enable_sessions=True)
            client.call('session.register', timeout_s=10)
            barrier.wait(timeout=10)
            assert client.call('vla.get_modality_config', timeout_s=5)['hist_maxlen'] == 2
            client.call('vla.reset_session', timeout_s=10)
            result = client.call('vla.predict', args=({'label': i}, {}), timeout_s=10)
            assert result == {'label': i, 'session': client._session_id}
            client.call('session.close', timeout_s=10)
            return result
        with ThreadPoolExecutor(max_workers=32) as pool:
            results = list(pool.map(run, range(32)))
    assert len({r['session'] for r in results}) == 32
    assert f.policy.peak == 1 and len(f.policy.calls) == 32
    assert len(f.policy.resets) == 64 and not f._sessions


def test_expiry_rechecks_activity_after_waiting_for_policy():
    f = FixtureFacade()
    f._session_timeout_s = 1
    f.register_session('busy')
    f._sessions['busy'] -= 2
    with ThreadPoolExecutor(max_workers=1) as pool:
        with f._dispatch_lock.write():
            pending = pool.submit(f._expire_session, 'busy')
            wait_for(lambda: f._dispatch_lock.issued == 2)
            f._dispatch('vla.get_modality_config', (), {}, session_id='busy')
        pending.result(timeout=2)
    assert 'busy' in f._sessions and not f.policy.resets


def test_private_session_cannot_be_overridden_by_predict_options():
    f = FixtureFacade()
    f.register_session('live')
    with pytest.raises(ValueError, match='private session'):
        f._dispatch('vla.predict', ({'label': 1}, {'session_ids': ['another']}), {}, session_id='live')
    assert not f.policy.calls
