"""Small forward/backward kernel checks on a shared GPU; never train a full model."""

import argparse
from datetime import datetime
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def gpu_info(index):
    output = subprocess.check_output([
        'nvidia-smi', '-i', str(index), '--query-gpu=uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    uuid, free, utilization = [x.strip() for x in output.strip().split(',')]
    return {'uuid': uuid, 'free_mib': int(free), 'utilization': int(utilization)}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def worker(args):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.manual_seed(815)
    torch.cuda.set_per_process_memory_fraction(args.allocator_mib * 2**20 /
                                               torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from simplevla.rl_verl.runtime import implementation
    dispatch = {name: implementation(getattr(hf, name)) for name in
                ('torch_chunk_gated_delta_rule', 'causal_conv1d_fn')}
    required = {'gdn': ('torch_chunk_gated_delta_rule', 'fla.'),
                'conv': ('causal_conv1d_fn', 'causal_conv1d.')}
    if args.worker in required:
        name, prefix = required[args.worker]
        if not dispatch[name]['module'].startswith(prefix):
            raise RuntimeError(f'Qwen3.5 {name} did not select {prefix}: {dispatch}')
    versions = {}
    for name in ['torch', 'transformers', 'flash-attn', 'causal-conv1d', 'fla-core']:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    result = {'case': args.worker, 'gpu': torch.cuda.get_device_name(0),
              'capability': list(torch.cuda.get_device_capability(0)),
              'dispatch': dispatch, 'correctness': [], 'timing': [],
              'input_dtype': 'bfloat16 (GDN decay float32)', 'reference_dtype': 'float32',
              'relative_l2_threshold': .025,
              'versions': versions}
    if args.worker == 'fa2':
        dispatch['hf_flash_attention_2_registration'] = implementation(
            hf.ALL_ATTENTION_FUNCTIONS['flash_attention_2'])
        dispatch['tested_entrypoint'] = 'flash_attn.flash_attn_func'
    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)

    def build(length, packed=False, vision=False):
        if args.worker == 'fa2':
            from flash_attn import flash_attn_func, flash_attn_varlen_func
            heads, kv_heads, dim = (12, 12, 64) if vision else (8, 2, 256)
            causal = not vision
            if packed:
                sizes = (length, length + 64)
                total = sum(sizes)
                inputs = [rand(total, heads, dim), rand(total, kv_heads, dim), rand(total, kv_heads, dim)]
                cu = torch.tensor([0, sizes[0], total], device='cuda', dtype=torch.int32)
                def fast(q, k, v):
                    return flash_attn_varlen_func(q, k, v, cu, cu, max(sizes), max(sizes),
                                                 causal=causal, dropout_p=0.)
                def sdpa(q, k, v):
                    outputs = []
                    offset = 0
                    for size in sizes:
                        values = [x[offset:offset+size].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
                        y = F.scaled_dot_product_attention(*values, is_causal=causal, dropout_p=0., enable_gqa=True)
                        outputs.append(y.squeeze(0).transpose(0, 1))
                        offset += size
                    return torch.cat(outputs)
                def reference(*values):
                    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                        return sdpa(*values)
                return inputs, fast, reference, {'sdpa_default': sdpa, 'sdpa_math': reference}
            inputs = [rand(1, length, heads, dim), rand(1, length, kv_heads, dim), rand(1, length, kv_heads, dim)]
            def fast(q, k, v):
                return flash_attn_func(q, k, v, causal=causal, dropout_p=0.)
            def sdpa(q, k, v):
                return F.scaled_dot_product_attention(q.transpose(1, 2),
                    k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
                    dropout_p=0., enable_gqa=True).transpose(1, 2)
            def reference(*values):
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    return sdpa(*values)
            return inputs, fast, reference, {'sdpa_default': sdpa, 'sdpa_math': reference}
        if args.worker == 'conv':
            from causal_conv1d import causal_conv1d_fn
            # Match the channel-last strided layout produced by Qwen's projection.
            x = rand(1, length, 6144).transpose(1, 2)
            inputs = [x, rand(6144, 4)]
            def fast(x, w):
                return causal_conv1d_fn(x, w, activation='silu')
            def reference(x, w):
                return F.silu(F.conv1d(x, w[:, None], padding=3, groups=6144)[..., :x.shape[-1]])
            return inputs, fast, reference, {'torch_conv1d': reference}
        if args.worker == 'gdn':
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            inputs = [rand(1, length, 16, 128) for _ in range(3)]
            inputs += [-torch.rand(1, length, 16, device='cuda'), torch.sigmoid(rand(1, length, 16))]
            def fast(q, k, v, g, b):
                return chunk_gated_delta_rule(q, k, v, g, b, use_qk_l2norm_in_kernel=True)[0]
            reference_impl = inspect.unwrap(hf.torch_chunk_gated_delta_rule)
            if reference_impl.__module__.startswith('fla.'):
                raise RuntimeError('Reference must not resolve to the accelerated kernel')
            def reference(q, k, v, g, b):
                return reference_impl(q, k, v, g, b, use_qk_l2norm_in_kernel=True)[0]
            return inputs, fast, reference, {'torch_gdn_fallback': reference}
        raise ValueError(args.worker)

    def error(actual, expected):
        actual, expected = actual.float(), expected.float()
        rel = ((actual - expected).norm() / expected.norm().clamp_min(1e-8)).item()
        return {'rel_l2': rel, 'max_abs': (actual - expected).abs().max().item(),
                'finite': bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())}

    correctness_shapes = [(65, False, False), (129, False, False)]
    if args.worker == 'fa2':
        correctness_shapes += [(65, True, False), (65, True, True)]
    for length, packed, vision in correctness_shapes:
        inputs, fast, reference, _ = build(length, packed=packed, vision=vision)
        a = [x.detach().clone().requires_grad_(True) for x in inputs]
        b = [x.detach().float().clone().requires_grad_(True) for x in inputs]
        y, ref = fast(*a), reference(*b)
        dy = torch.randn_like(ref)
        ga = torch.autograd.grad((y.float() * dy).sum(), a)
        gb = torch.autograd.grad((ref * dy).sum(), b)
        metrics = [error(y, ref)] + [error(x, z) for x, z in zip(ga, gb)]
        item = {'tokens': [length, length+64] if packed else length,
                'layout': 'varlen' if packed else 'dense',
                'vision_attention': vision,
                'output': metrics[0], 'gradients': metrics[1:],
                'passed': all(m['finite'] and m['rel_l2'] < .025 for m in metrics)}
        result['correctness'].append(item)
        print(json.dumps({'correctness': item}), flush=True)
        del inputs, a, b, y, ref, dy, ga, gb
        torch.cuda.empty_cache()
        if not item['passed']:
            result['passed'] = False
            write(args.out, result)
            raise RuntimeError('Forward/backward oracle failed')
        time.sleep(.2)

    def timed(fn, inputs):
        values = [x.detach().clone().requires_grad_(True) for x in inputs]
        def step():
            y = fn(*values)
            torch.autograd.grad(y.float().square().mean(), values)
        cold = time.perf_counter()
        step()
        torch.cuda.synchronize()
        cold = time.perf_counter() - cold
        step()
        torch.cuda.synchronize()
        times = []
        graph = None
        graph_outputs = None
        if args.graph_timing:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                step()
                step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = fn(*values)
                graph_outputs = torch.autograd.grad(y.float().square().mean(), values)
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            if graph is None:
                step()
            else:
                for _ in range(10):
                    graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / (10 if graph is not None else 1))
            time.sleep(.05)
        return {'first_call_s': cold, 'median_forward_backward_ms': statistics.median(times),
                'samples_ms': times, 'cuda_graph_replays_per_sample': 10 if graph is not None else 0}

    for length in (256, 1024):
        inputs, fast, _, baselines = build(length)
        item = {'tokens': length, 'optimized': timed(fast, inputs), 'baselines': {}}
        for name, fn in baselines.items():
            item['baselines'][name] = timed(fn, inputs)
            item['baselines'][name]['speedup'] = (
                item['baselines'][name]['median_forward_backward_ms'] /
                item['optimized']['median_forward_backward_ms'])
        result['timing'].append(item)
        print(json.dumps({'timing': item}), flush=True)
        del inputs
        torch.cuda.empty_cache()
        time.sleep(.2)
    result.update(passed=True, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  shared_gpu=True, scope='individual kernels, synthetic tensors; not full SFT throughput')
    write(args.out, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=4)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--worker', choices=['fa2', 'conv', 'gdn'])
    p.add_argument('--cases', nargs='+', choices=['fa2', 'conv', 'gdn'], default=['conv', 'fa2', 'gdn'])
    p.add_argument('--graph-timing', action='store_true')
    p.add_argument('--cache-root', type=Path, help='Reuse only this experiment\'s Triton/CUDA caches')
    p.add_argument('--allocator-mib', type=int, default=1536)
    p.add_argument('--min-free-mib', type=int, default=4096)
    p.add_argument('--reserve-mib', type=int, default=1536)
    p.add_argument('--process-limit-mib', type=int, default=2304)
    p.add_argument('--timeout', type=int, default=480)
    args = p.parse_args()
    if args.worker:
        worker(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    status = {'started_beijing': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'gpu': args.gpu, 'cases': {}, 'scope': 'kernel acceptance only',
              'limits': vars(args) | {'out': str(args.out),
                                      'cache_root': str(args.cache_root) if args.cache_root else None}}
    for name in args.cases:
        before = gpu_info(args.gpu)
        if before['free_mib'] < args.min_free_mib:
            status['blocked'] = f'Only {before["free_mib"]} MiB free before {name}'
            break
        cache_root = args.cache_root or args.out
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=before['uuid'], PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
                   TRITON_CACHE_DIR=str(cache_root / 'triton-cache'),
                   CUDA_CACHE_PATH=str(cache_root / 'cuda-cache'), HF_HUB_OFFLINE='1')
        cmd = [sys.executable, __file__, '--worker', name, '--out', str(args.out / f'{name}.json'),
               '--allocator-mib', str(args.allocator_mib)]
        if args.graph_timing:
            cmd.append('--graph-timing')
        item = {'before': before, 'peak_process_mib': 0, 'samples': []}
        started = time.monotonic()
        with (args.out / f'{name}.log').open('w') as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                while proc.poll() is None:
                    now = gpu_info(args.gpu)
                    output = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
                        '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True)
                    own = 0
                    for line in output.splitlines():
                        fields = [x.strip() for x in line.split(',')]
                        if fields[0] == str(proc.pid):
                            own = int(fields[1])
                    item['peak_process_mib'] = max(item['peak_process_mib'], own)
                    item['samples'].append({'elapsed_s': round(time.monotonic()-started, 2),
                                            'free_mib': now['free_mib'], 'own_mib': own,
                                            'utilization': now['utilization']})
                    if now['free_mib'] < args.reserve_mib or own > args.process_limit_mib:
                        item['stopped'] = 'memory headroom guard'
                        proc.terminate()
                        break
                    if time.monotonic() - started > args.timeout:
                        item['stopped'] = 'timeout'
                        proc.terminate()
                        break
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        item.update(exit_code=proc.returncode, wall_s=time.monotonic()-started)
        status['cases'][name] = item
        write(args.out / 'monitor.json', status)
        print(json.dumps({'case': name, 'exit_code': proc.returncode,
                          'peak_process_mib': item['peak_process_mib']}), flush=True)
        if proc.returncode != 0:
            break
        time.sleep(1)
    status['passed'] = len(status['cases']) == len(args.cases) and all(
        x['exit_code'] == 0 for x in status['cases'].values())
    write(args.out / 'monitor.json', status)
    if not status['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
