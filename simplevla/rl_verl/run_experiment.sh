#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CODE=$(dirname "$PROJECT")
WORK=$(dirname "$CODE")
RUN_ID=${1:-qwen35-fa2-32x8-six-step-20261207}
export PYTHONPATH="$CODE/verl-simplevla:$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_HOME="$CODE/dualsys-storage/envs/rl-verl-qwen35/cuda-12.9"
export TMPDIR="$WORK/tmp/rl-verl-p13"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost"
mkdir -p "$TMPDIR"
cd "$PROJECT"
bash simplevla/rl_verl/launch.sh --run-id "$RUN_ID" --batch-size 32 --rollout-n 8 --micro-batch-size 4 --total-steps 6 simplevla.project_budget_bytes=300000000000 simplevla.comparison_reference_run=p13-h1-four-a800
export PYTHONPATH="$PROJECT/rpent:$PYTHONPATH"
exec "$CODE/dualsys-storage/envs/rpent/bin/python" -u -m simplevla.rl_verl.after_training --run-id "$RUN_ID"
