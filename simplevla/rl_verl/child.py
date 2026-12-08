"""Owned helper processes exit when their Ray parent exits, including crash paths."""
import ctypes
import os
import signal
import sys


def bind_to_parent():
    parent=os.getppid()
    if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGTERM,0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'prctl(PR_SET_PDEATHSIG) failed')
    if parent==1 or os.getppid()!=parent:
        raise RuntimeError('Parent exited before helper initialization')


if __name__=='__main__':
    bind_to_parent()
    if len(sys.argv)<2:raise SystemExit('Missing child command')
    os.execvpe(sys.argv[1],sys.argv[1:],os.environ)
