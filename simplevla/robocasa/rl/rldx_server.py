"""RL service adapter: fair inference scheduling and independent static metadata.

RLDX prediction, reset and per-session state remain the upstream implementation.
Only RPC scheduling changes; a timed-out prediction is never retried here.
"""
from contextlib import contextmanager
import threading
import time

from robots.robocasa import vla_server as upstream
from rpent.utils.rpc.http_rpc import HttpRpcServer


class ConcurrentHttpRpcServer(HttpRpcServer):
    # The Python default backlog is five connections. A burst from 32 envs
    # otherwise produces connection resets before RPC scheduling even begins.
    request_queue_size = 128


class FifoLock:
    """Serialize policy access in arrival order, including session cleanup."""

    def __init__(self):
        self.condition = threading.Condition()
        self.issued = 0
        self.serving = 0

    @contextmanager
    def write(self):
        started = time.monotonic()
        with self.condition:
            ticket = self.issued
            self.issued += 1
            while ticket != self.serving:
                self.condition.wait()
        waited = time.monotonic() - started
        if waited > 5:
            print(f'[rldx-rpc] queue_wait_s={waited:.3f} ticket={ticket}', flush=True)
        try:
            yield
        finally:
            with self.condition:
                self.serving += 1
                self.condition.notify_all()

    read = write


class FairRoboCasaVLAFacade(upstream.RoboCasaVLAFacade):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dispatch_lock = FifoLock()

    def _bind_and_announce(self, transport, host, port, dispatch):
        if transport != 'http':
            return super()._bind_and_announce(transport, host, port, dispatch)
        server = ConcurrentHttpRpcServer((host, port), dispatch)
        bound_host, bound_port = server.server_address
        client_host = '127.0.0.1' if bound_host == '0.0.0.0' else bound_host
        print(f'RPC server listening on http://{client_host}:{bound_port}', flush=True)
        return server

    def _dispatch_session(self, method, args, kwargs, *, session_id=None):
        # _dispatch has already validated/touched the bound session. These two
        # values are fixed at model construction and never touch policy state.
        if method == 'vla.get_modality_config':
            return self.get_modality_config(*args, **kwargs, session_id=session_id)
        return super()._dispatch_session(method, args, kwargs, session_id=session_id)

    def drop_session(self, session_id):
        # Never hold the global session registry lock while waiting for GPU work.
        # The common order is policy lock -> short-lived session registry lock.
        with self._dispatch_lock.write():
            with self._session_lock:
                existed = self._sessions.pop(session_id, None) is not None
                if existed:
                    try:
                        self._on_session_drop(session_id)
                    except Exception:
                        upstream.logger.warning('session %s close: cleanup hook failed',
                                                session_id, exc_info=True)
        return {'ok': True, 'session_id': session_id}

    def _expire_session(self, session_id):
        with self._dispatch_lock.write():
            with self._session_lock:
                last = self._sessions.get(session_id)
                if last is None or time.monotonic() - last <= self._session_timeout_s:
                    return
                self._sessions.pop(session_id)
                self._on_session_drop(session_id)


def main():
    upstream.RoboCasaVLAFacade = FairRoboCasaVLAFacade
    upstream.main()


if __name__ == '__main__':
    main()
