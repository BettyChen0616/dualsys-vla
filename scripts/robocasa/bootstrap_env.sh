#!/usr/bin/env bash
set -euo pipefail
ROBO_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ROBO_ENV=${1:?usage: bootstrap_env.sh ENV_DIR UV_BINARY PYTHON310}
ROBO_UV=${2:?uv binary required}
ROBO_PYTHON=${3:?Python 3.10 interpreter required}
export TMPDIR="${TMPDIR:-$ROBO_REPO/.local/install-tmp}"
mkdir -p "$TMPDIR"
if [[ ! -x "$ROBO_ENV/bin/python" ]]; then
  "$ROBO_UV" venv --python "$ROBO_PYTHON" "$ROBO_ENV"
fi
"$ROBO_UV" pip install --no-cache --python "$ROBO_ENV/bin/python" --torch-backend cu126 -c "$ROBO_REPO/configs/robocasa/environment.lock.txt" 'torch==2.7.1' 'torchvision==0.22.1' 'numpy==1.26.4' setuptools wheel pip
"$ROBO_UV" pip install --no-cache --python "$ROBO_ENV/bin/python" -c "$ROBO_REPO/configs/robocasa/environment.lock.txt" -r "$ROBO_REPO/configs/robocasa/runtime-requirements.txt" -e "$ROBO_REPO/third_party/robocasa" -e "$ROBO_REPO/third_party/robosuite"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "Set CUDA_HOME to a CUDA toolkit containing bin/nvcc (required by DeepSpeed package metadata)." >&2
  exit 1
fi
DS_BUILD_OPS=0 "$ROBO_UV" pip install --no-cache --no-build-isolation --python "$ROBO_ENV/bin/python" -e "$ROBO_REPO/third_party/rldx" -c "$ROBO_REPO/configs/robocasa/runtime-requirements.txt" -c "$ROBO_REPO/configs/robocasa/environment.lock.txt"
"$ROBO_UV" pip install --no-cache --no-deps --python "$ROBO_ENV/bin/python" -e "$ROBO_REPO/third_party/rpent_robocasa"
"$ROBO_UV" pip freeze --python "$ROBO_ENV/bin/python" > "$ROBO_ENV/installed-requirements.txt"
