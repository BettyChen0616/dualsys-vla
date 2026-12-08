#!/usr/bin/env bash
# Run inside the pinned Python/Torch environment; CUDA_HOME must be CUDA 12.9.
set -euo pipefail
: "${UV:?Set UV to the uv executable}"
: "${TRAIN_PYTHON:?Set TRAIN_PYTHON to the isolated environment interpreter}"
: "${CUDA_HOME:?Set CUDA_HOME to a CUDA 12.9 toolkit}"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12.9'
"$TRAIN_PYTHON" - <<'PY'
import torch
assert torch.__version__=='2.13.0+cu129',torch.__version__
PY
export FLASH_ATTENTION_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE
# This deployment is A800/SM80. H200 requires rebuilding with SM90 and rerunning acceptance.
export TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=16
"$UV" pip install --python "$TRAIN_PYTHON" --no-deps \
    flash-linear-attention==0.6.1 fla-core==0.6.1 ninja==1.13.0
"$UV" pip install --python "$TRAIN_PYTHON" --no-deps --no-build-isolation \
    causal-conv1d==1.7.0 flash-attn==2.8.3.post2
