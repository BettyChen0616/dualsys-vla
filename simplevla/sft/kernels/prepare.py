"""Build an isolated, read-only-base overlay for small Qwen3.5 kernel checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request


def download(url, target, digest):
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        print(f"Downloading {target.name}", flush=True)
        partial = target.with_suffix(target.suffix + '.part')
        with urllib.request.urlopen(url, timeout=120) as src, partial.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"SHA256 mismatch: {target.name}")
        partial.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--base-python', required=True)
    p.add_argument('--uv', required=True)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--qwen-only-fa2', action='store_true',
                   help='Omit dropout/ALiBi/local-window/softcap/nonstandard-head variants; retain tested 0.8B paths')
    a = p.parse_args()
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    envdir = root / 'venv'
    if not (envdir / 'bin/python').exists():
        subprocess.run([a.base_python, '-m', 'venv', '--system-site-packages', str(envdir)], check=True)
    python = str(envdir / 'bin/python')
    # Torch/Transformers are inherited read-only. All new packages go into this venv.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               MAX_JOBS=str(a.jobs), NVCC_THREADS='1', OMP_NUM_THREADS='2',
               UV_CACHE_DIR=str(root / 'uv-cache'), TMPDIR=str(root / 'tmp'))
    (root / 'tmp').mkdir(exist_ok=True)
    subprocess.run([a.uv, 'pip', 'install', '--python', python, '--no-deps',
                    'flash-linear-attention==0.6.1', 'fla-core==0.6.1', 'wheel', 'setuptools'],
                   env=env, check=True)
    lock = Path(__file__).resolve().parents[2] / 'rl_verl/environment/cuda-build-lock.json'
    manifest = json.loads(lock.read_text())
    cuda = root / 'cuda-12.9'
    cuda.mkdir(exist_ok=True)
    archives = root / 'archives'
    archives.mkdir(exist_ok=True)
    for component, spec in manifest['components'].items():
        filename = archives / Path(spec['relative_path']).name
        download(manifest['base_url'] + spec['relative_path'], filename, spec['sha256'])
        dest = root / component
        if not dest.exists():
            dest.mkdir()
            with tarfile.open(filename) as archive:
                archive.extractall(dest, filter='data')
        extracted = next(dest.iterdir())
        shutil.copytree(extracted, cuda, dirs_exist_ok=True)
    env.update(CUDA_HOME=str(cuda), PATH=str(cuda / 'bin') + ':' + env['PATH'],
               TORCH_CUDA_ARCH_LIST='8.6', FLASH_ATTENTION_FORCE_BUILD='TRUE',
               CAUSAL_CONV1D_FORCE_BUILD='TRUE', FLASH_ATTN_CUDA_ARCHS='80')
    sources = root / 'sources'
    sources.mkdir(exist_ok=True)
    changes = {}
    for package, version in [('causal-conv1d', '1.7.0'), ('flash-attn', '2.8.3.post2')]:
        with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json', timeout=60) as response:
            meta = json.load(response)
        spec = next(item for item in meta['urls'] if item['packagetype'] == 'sdist')
        filename = archives / spec['filename']
        download(spec['url'], filename, spec['digests']['sha256'])
        dest = sources / package
        if not dest.exists():
            dest.mkdir()
            with tarfile.open(filename) as archive:
                archive.extractall(dest, filter='data')
        source = next(dest.iterdir())
        setup = source / 'setup.py'
        original = setup.read_text()
        if package == 'flash-attn':
            # The upstream build selects Ampere via "80"; emit native SM86 code here.
            patched = original.replace('arch=compute_80,code=sm_80', 'arch=compute_86,code=sm_86')
            if patched == original and 'arch=compute_86,code=sm_86' not in original:
                raise RuntimeError('Unexpected FlashAttention architecture selection')
            qwen_flag_marker = '"cxx": compiler_c17_flag + ['
            if a.qwen_only_fa2 and qwen_flag_marker not in patched:
                flags = ['-DFLASHATTENTION_DISABLE_' + feature for feature in
                         ['DROPOUT', 'ALIBI', 'LOCAL', 'SOFTCAP', 'UNEVEN_K']]
                if '"cxx": compiler_c17_flag,' not in patched:
                    raise RuntimeError('Unexpected FA2 C++ compiler flags')
                patched = patched.replace('"cxx": compiler_c17_flag,',
                                          '"cxx": compiler_c17_flag + ' + repr(flags) + ',')
                patched = patched.replace('append_nvcc_threads(nvcc_flags + cc_flag)',
                                          'append_nvcc_threads(nvcc_flags + cc_flag + ' + repr(flags) + ')')
            if not a.qwen_only_fa2 and qwen_flag_marker in patched:
                raise RuntimeError('Use a fresh build root for a full-feature FA2 build')
        else:
            patched = original.replace('return nvcc_extra_args + ["--threads", "4"]',
                                       'return nvcc_extra_args + ["--threads", "1"]')
            marker = '        cc_flag.append("arch=compute_75,code=sm_75")'
            if marker in patched:
                start = patched.rfind('        cc_flag.append("-gencode")', 0, patched.index(marker))
                end = patched.index('    # HACK: The compiler flag', start)
                patched = (patched[:start] +
                           '        cc_flag = ["-gencode", "arch=compute_86,code=sm_86"]\n\n' +
                           patched[end:])
            elif 'arch=compute_86,code=sm_86' not in patched:
                raise RuntimeError('Unexpected causal-conv1d architecture selection')
        if patched != original:
            setup.write_text(patched)
        changes[package] = {'version': version, 'sdist_sha256': spec['digests']['sha256'],
                            'setup_sha256': hashlib.sha256(patched.encode()).hexdigest()}
        print(f'Building {package} with {a.jobs} workers', flush=True)
        subprocess.run([a.uv, 'pip', 'install', '--python', python, '--no-deps',
                        '--no-build-isolation', str(source)], env=env, check=True)
    (root / 'build.json').write_text(json.dumps({
        'base_python_read_only': a.base_python, 'python': python, 'arch': 'SM86',
        'cuda': '12.9', 'packages': changes, 'jobs': a.jobs,
        'qwen_only_fa2': a.qwen_only_fa2,
    }, indent=2) + '\n')
    print('Kernel environment ready: ' + python, flush=True)


if __name__ == '__main__':
    main()
