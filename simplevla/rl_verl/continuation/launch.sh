#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CODE=$(dirname "$PROJECT")
WORK=$(dirname "$CODE")
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_HOME="$CODE/dualsys-storage/envs/rl-verl-qwen35/cuda-12.9"
export PYTHONPATH="$CODE/verl-simplevla:$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export SIMPLEVLA_CHECKPOINT_GZIP=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export VLN_AUTO_MERGE_HF=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
export TMPDIR="$WORK/tmp/rl-verl-continuation" RAY_TMPDIR="$WORK/tmp/q35continue"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$CODE/dualsys-storage/nvidia-egl-535.183.06${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$CODE/dualsys-storage/nvidia-egl-535.183.06/10_nvidia.json"
mkdir -p "$TMPDIR"
cd "$PROJECT"
exec "$CODE/dualsys-storage/envs/rl-verl-qwen35/bin/python" -u -m simplevla.rl_verl.continuation.entry "$@"
