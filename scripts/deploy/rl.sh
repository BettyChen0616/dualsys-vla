#!/usr/bin/env bash
set -euo pipefail
: "${DUALSYS_ROOT:?Source the generated env.sh}"
: "${DUALSYS_PROFILE:?Source the generated env.sh}"
cd "$DUALSYS_ROOT"
if [[ "$DUALSYS_PROFILE" == 3090 ]]; then
  exec bash simplevla/rl_verl/launch_3090.sh "$@"
fi
: "${SIMPLEVLA_RL_PATHS:?A800 needs the generated path-only configuration}"
unset SIMPLEVLA_RL_HOST_CONFIG
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SIMPLEVLA_CHECKPOINT_GZIP=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export VLN_AUTO_MERGE_HF=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLREDUCE_USE_FLASHINFER=0
export TMPDIR="$DUALSYS_STORE/cache/rl-a800/tmp"
export RAY_TMPDIR="/tmp/svra-$(id -u)-$(printf %s "$DUALSYS_ROOT" | sha256sum | cut -c1-8)"
mkdir -p "$TMPDIR" "$RAY_TMPDIR"
# Keep CUDA visibility, checkpoint format and Ray paths identical during acceptance.
args=()
entry=simplevla.rl_verl.main
for arg in "$@"; do
  if [[ "$arg" == --accept ]]; then
    entry=simplevla.rl_verl.acceptance.host_suite
  else
    args+=("$arg")
  fi
done
exec "$TRAIN_PY" -u -m "$entry" "${args[@]}"
