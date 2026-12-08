"""Lossless streaming compression for FP32 shards; never quantize optimizer/master state."""
import gzip
import io
import os
import torch


def save(value,path):
    if os.environ.get('SIMPLEVLA_CHECKPOINT_GZIP')=='1':
        with gzip.open(path,'wb',compresslevel=1) as f:torch.save(value,f)
    else:torch.save(value,path)


def load(path,**kwargs):
    with open(path,'rb') as f:compressed=f.read(2)==b'\x1f\x8b'
    if compressed:
        # torch's zip reader seeks repeatedly: decompress exactly once into host RAM.
        with gzip.open(path,'rb') as f:raw=io.BytesIO(f.read())
        return torch.load(raw,**kwargs)
    return torch.load(path,**kwargs)
