"""Reproducible, hash-guarded FlashInfer Python 3.11 annotation compatibility."""
import hashlib
from pathlib import Path
import sysconfig

path=Path(sysconfig.get_path('purelib'))/'flashinfer/comm/fd_exchange.py'
original='6f9549238cc450efeb30aa740c0bdc2e6dfd4cfa29cee43a9ab010c90a407cee'
patched='2fbf34883146ac73a32242e634c3e8b7c806ccf1be6414dc661892018cb6834e'
data=path.read_bytes();sha=hashlib.sha256(data).hexdigest()
if sha==original:
    data=data.replace(b'tuple[tuple[int, int, array.array[int]]]',b'tuple[tuple[int, int, array.array]]')
    assert hashlib.sha256(data).hexdigest()==patched
    path.write_bytes(data)
elif sha!=patched:
    raise RuntimeError('Unexpected FlashInfer source; inspect this version before applying the annotation patch')
print('FlashInfer Python 3.11 annotation patch verified:',path)
