#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CODE=$(dirname "$PROJECT")
WORK=$(dirname "$CODE")
RUN_ID=${1:-qwen35-fast-probe}
[[ "$RUN_ID" != *'/'* && "$RUN_ID" != '.' && "$RUN_ID" != '..' ]]
PY="$CODE/dualsys-storage/envs/rl-verl-qwen35/bin/python"
OUT="$CODE/dualsys-storage/runs/$RUN_ID/acceptance"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_HOME="$CODE/dualsys-storage/envs/rl-verl-qwen35/cuda-12.9"
export PYTHONPATH="$CODE/verl-simplevla:$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True SIMPLEVLA_CHECKPOINT_GZIP=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ALLREDUCE_USE_FLASHINFER=0 VLN_AUTO_MERGE_HF=0
export TMPDIR="$WORK/tmp/$RUN_ID" RAY_TMPDIR="$WORK/tmp/q35ray"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost"
mkdir -p "$OUT" "$TMPDIR"
cd "$PROJECT"
"$PY" -m simplevla.rl_verl.runtime > "$OUT/runtime.log" 2>&1
"$PY" -m pytest simplevla/rl_verl/acceptance/test_contracts.py simplevla/rl_verl/acceptance/test_cancellation.py simplevla/harness_v4/tests -q --junitxml="$OUT/contracts.xml" > "$OUT/contracts.log" 2>&1
"$PY" -m simplevla.rl_verl.acceptance.transport --out "$OUT/transport.json" > "$OUT/transport.log" 2>&1
"$PY" -m simplevla.rl_verl.acceptance.kernel_oracle --out "$OUT/kernels.json" > "$OUT/kernels.log" 2>&1
"$PY" -m simplevla.rl_verl.acceptance.forward --out "$OUT/qwen35_forward.json" > "$OUT/forward.log" 2>&1
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 -m simplevla.rl_verl.acceptance.fp32_oracle --out "$OUT/fp32_oracle.json" > "$OUT/fp32-oracle.log" 2>&1
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 -m simplevla.rl_verl.acceptance.fsdp --out "$OUT/matched_fsdp" --skip-checkpoint --export-dir "$WORK/ckpt/rl-verl/$RUN_ID/inference-export/actor" > "$OUT/fsdp.log" 2>&1
for MICRO in 1 4; do
    "$PY" -m torch.distributed.run --standalone --nproc_per_node=4 -m simplevla.rl_verl.acceptance.full_gradient_oracle --micro "$MICRO" --out "$OUT/hf_oracle_micro$MICRO" > "$OUT/full-gradient-micro$MICRO.log" 2>&1
done
"$PY" -m simplevla.rl_verl.acceptance.hybrid --run-id "$RUN_ID" --model-path "$WORK/ckpt/rl-verl/$RUN_ID/inference-export/actor/huggingface" > "$OUT/hybrid.log" 2>&1
