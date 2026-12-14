#!/usr/bin/env bash
# Explicit stages; no services or GPU experiments are started.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${DUALSYS_STORE:?Set an absolute writable data directory}"
case "$DUALSYS_STORE" in /*) ;; *) echo 'DUALSYS_STORE must be absolute' >&2; exit 1;; esac
cd "$ROOT"
STAGE=${1:?Use tools, rpent, openpi, train, sft-a800, or kernels-a800}
mkdir -p "$DUALSYS_STORE"/{envs,models,data,ckpt,runs,cache}
export HF_HOME="$DUALSYS_STORE/cache/huggingface" OPENPI_DATA_HOME="$DUALSYS_STORE/cache/openpi"
export UV_CACHE_DIR="$DUALSYS_STORE/cache/uv"
if [[ "$STAGE" == tools ]]; then
  python3 -m venv "$DUALSYS_STORE/envs/tools"
  "$DUALSYS_STORE/envs/tools/bin/python" -m pip install uv 'huggingface_hub==1.9.0' 'httpx[socks]'
  exit
fi
UV="$DUALSYS_STORE/envs/tools/bin/uv"
case "$STAGE" in
rpent)
  "$UV" venv --python 3.11 "$DUALSYS_STORE/envs/rpent"
  mkdir -p .local
  python3 - <<'PY'
from pathlib import Path
root=Path.cwd()
s=(root/'docs/environment/rpent-overrides.txt').read_text()
repos={'rlinf':'code/RLinf','rpent-libero':'code/LIBERO','rpent-liberopro':'code/LIBERO-PRO','rpent-openpi':'code/rpent-openpi','sam3':'code/sam3'}
lines=[]
for line in s.splitlines():
    name=line.partition(' @ ')[0]
    lines.append(f'{name} @ {(root/repos[name]).as_uri()}' if name in repos else line)
(root/'.local/rpent-overrides.txt').write_text('\n'.join(lines)+'\n')
PY
  "$UV" pip install --python "$DUALSYS_STORE/envs/rpent/bin/python" \
    --overrides .local/rpent-overrides.txt -e './rpent[libero-pro]' \
    imageio-ffmpeg 'websockets==17.1' 'httpx[socks]' omegaconf pytest
  "$UV" pip check --python "$DUALSYS_STORE/envs/rpent/bin/python"
  ;;
openpi)
  cd openpi
  "$UV" venv --python 3.11 .venv
  GIT_LFS_SKIP_SMUDGE=1 "$UV" sync --frozen
  GIT_LFS_SKIP_SMUDGE=1 "$UV" pip install --python .venv/bin/python -e .
  ;;
sft-a800)
  # Do not mix the historical two-GPU SFT environment with the RL kernels.
  "$UV" venv --python 3.11 "$DUALSYS_STORE/envs/sft-a800"
  PY="$DUALSYS_STORE/envs/sft-a800/bin/python"
  "$UV" pip install --python "$PY" --default-index https://download.pytorch.org/whl/cu129 \
    'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129'
  "$UV" pip install --python "$PY" -r deployment/sft-a800.txt
  "$UV" pip check --python "$PY"
  ;;
train)
  "$UV" venv --python 3.11 "$DUALSYS_STORE/envs/train"
  PY="$DUALSYS_STORE/envs/train/bin/python"
  profile=$(cat deployment/default-profile)
  "$UV" pip install --python "$PY" --default-index https://download.pytorch.org/whl/cu129 \
    'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' 'torchaudio==2.11.0+cu129' 'torchcodec==0.16.0+cu129'
  "$UV" pip install --python "$PY" \
    'vllm @ https://github.com/vllm-project/vllm/releases/download/v0.28.0/vllm-0.28.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=8ec943b66a0c6b4351d0778e99d7bacfca5788dd8eedd49425092bacb61c4397' \
    -r deployment/train-requirements.txt -r "deployment/train-$profile.txt" -e code/verl
  "$PY" simplevla/rl_verl/environment/patch_compat.py
  "$UV" pip check --python "$PY"
  ;;
kernels-a800)
  : "${CUDA_HOME:?CUDA 12.9 toolkit is required}"
  export UV TRAIN_PYTHON="$DUALSYS_STORE/envs/train/bin/python"
  bash simplevla/rl_verl/environment/build_kernels.sh
  ;;
*) echo "Unknown stage: $STAGE" >&2; exit 1;;
esac
