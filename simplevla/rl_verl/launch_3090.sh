#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PROFILE=${SIMPLEVLA_RL_HOST_CONFIG:-"$PROJECT/simplevla/rl_verl/roilab201.json"}
RL_PY=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$PROFILE")
RL_VERL=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["verl"])' "$PROFILE")
export SIMPLEVLA_RL_HOST_CONFIG="$PROFILE"
CUDA_HOME=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_home"])' "$PROFILE")
export CUDA_HOME
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="$RL_VERL:$PROJECT:$PROJECT/rpent"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SIMPLEVLA_CHECKPOINT_GZIP=0 VLN_AUTO_MERGE_HF=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
RL_CACHE=$(python -c 'import json,sys; from pathlib import Path; c=json.load(open(sys.argv[1])); print(c.get("cache",str(Path(c["storage"])/"cache/rl-verl")))' "$PROFILE")
export TMPDIR="$RL_CACHE/tmp"
# Ray appends session/sockets names; Linux AF_UNIX paths must fit 107 bytes.
export RAY_TMPDIR="/tmp/svrld-$(id -u)-$(printf %s "$PROFILE" | sha256sum | cut -c1-8)"
mkdir -p "$RL_CACHE/ray-short"
if [[ ! -e "$RAY_TMPDIR" && ! -L "$RAY_TMPDIR" ]]; then
  ln -s "$RL_CACHE/ray-short" "$RAY_TMPDIR"
fi
if [[ ! -L "$RAY_TMPDIR" || "$(readlink "$RAY_TMPDIR")" != "$RL_CACHE/ray-short" ]]; then
  echo 'Unexpected Ray temporary path; refusing to reuse it' >&2
  exit 1
fi
export TRITON_CACHE_DIR="$RL_CACHE/triton" CUDA_CACHE_PATH="$RL_CACHE/cuda"
mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
cd "$PROJECT"
exec "$RL_PY" -m simplevla.rl_verl.host_entry --host "$PROFILE" "$@"
