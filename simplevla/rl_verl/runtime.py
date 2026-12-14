"""Verify the installed Qwen3.5 training stack, including effective kernel dispatch."""
import hashlib
import importlib
import importlib.metadata as metadata
import inspect
import json
from pathlib import Path
import sys
from .deployment import LOCATIONS

CRITICAL = ('torch','transformers','vllm','triton','flash-attn','flash-linear-attention',
            'fla-core','causal-conv1d','flashinfer-python','ray','tensordict','torchdata','safetensors')
LOCK = Path(LOCATIONS['runtime_lock']) if LOCATIONS else Path(__file__).parent/'environment/runtime-lock.json'


def implementation(fn):
    """Transformers wraps fallback functions; __module__ alone is misleading."""
    seen=set()
    while inspect.isfunction(fn) and id(fn) not in seen:
        seen.add(id(fn))
        closure=inspect.getclosurevars(fn).nonlocals
        target=closure.get('implementation')
        if target is not None:
            fn=target
            continue
        if hasattr(fn,'__wrapped__'):
            fn=fn.__wrapped__
            continue
        break
    return {'module':fn.__module__,'name':fn.__name__,
            'source':inspect.getsourcefile(fn)}


def kernel_dispatch():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as model
    import flash_attn
    import causal_conv1d_cuda
    result={name:implementation(getattr(model,name)) for name in
            ('torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule',
             'causal_conv1d_fn','causal_conv1d_update')}
    if not result['torch_chunk_gated_delta_rule']['module'].startswith('fla.'):
        raise RuntimeError(f'Qwen3.5 GDN silently fell back to Torch: {result}')
    if not result['causal_conv1d_fn']['module'].startswith('causal_conv1d.'):
        raise RuntimeError(f'Qwen3.5 convolution silently fell back to Torch: {result}')
    result['attention']={'module':flash_attn.__name__,'version':metadata.version('flash-attn')}
    return result


def environment_manifest():
    """Hash installed critical code/binaries, not just version strings or RECORD claims."""
    packages={}
    for name in CRITICAL:
        dist=metadata.distribution(name)
        h=hashlib.sha256();count=0
        for f in sorted(dist.files or [],key=str):
            # Exclude interpreter caches and scripts with installation-specific shebangs.
            if str(f).startswith('../') or str(f).endswith('.pyc'):continue
            if f.name in ('RECORD','INSTALLER','REQUESTED','direct_url.json'):continue
            path=Path(dist.locate_file(f))
            if not path.is_file():raise RuntimeError(f'Missing installed dependency file: {path}')
            h.update(str(f).encode())
            with path.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
            count+=1
        packages[name]={'version':dist.version,'content_sha256':h.hexdigest(),'files':count}
    return {'python':sys.version.split()[0],'packages':packages,
            'installed_versions':dict(sorted((d.metadata['Name'].lower(),d.version) for d in metadata.distributions()))}


def verify_environment():
    if not LOCK.exists():raise RuntimeError('Missing frozen runtime manifest; install and validate the Qwen3.5 environment')
    actual=environment_manifest()
    if actual!=json.loads(LOCK.read_text()):raise RuntimeError('Installed Qwen3.5 runtime differs from the frozen manifest')
    return actual


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
    dispatch=kernel_dispatch()
    if a.freeze:
        LOCK.parent.mkdir(exist_ok=True)
        LOCK.write_text(json.dumps(environment_manifest(),indent=2)+'\n')
    else:verify_environment()
    print(json.dumps(dispatch,indent=2))
