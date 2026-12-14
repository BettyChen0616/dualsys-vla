# 环境配置与双服务器分工

> 本页保留历史实验与交接记录。2026-12-14 的从零安装、可迁移路径、两套分支和当前启动命令以[最新部署指南](../deployment/README.md)为准。当前 3090 代码已包含正式 RL、异步恢复与每5步评测；下文的“待实现/待适配”描述属于当时状态。

更新：2026-12-02（北京时间）。本页是新服务器安装和交接入口，仓库名为 `dualsys-vla`，Python 包名仍为 `simplevla`。

本轮 A800 **独立采集新数据并做 H1 SFT**，具体命令见 [数据/SFT 指南](../data_sft_handoff.md)。下方 v5/H3 命令用于历史基线；当前 H1 使用框架 4 和 `--behavior-profile h1`。

## 1. 分工与已有产物

| 服务器 | 硬件 | 职责 |
| --- | --- | --- |
| `roilab201` | 实测 6×RTX 3090，24 GB/卡 | 数据整理、Qwen3.5-4B 全参 SFT、逐 epoch 验证，向 GitHub/HF 发布代码和最佳权重 |
| `agentic-vla` | 用户提供 8×A800；显存容量、驱动、互联待目标机实测 | 当前接力数据合成与全参 SFT；随后搭建 RL infra、GRPO 与评测 |

- 代码：[BettyChen0616/dualsys-vla](https://github.com/BettyChen0616/dualsys-vla)。
- Planner 权重：[Janechen525/dualsys-vla](https://huggingface.co/Janechen525/dualsys-vla)，目前私有，需要该仓库读取权限。
- 起点：v5 epoch 10 / checkpoint-3090，Qwen3.5-4B 全参 SFT；LIBERO-160 为 78/160（48.75%）。
- HF revision：`3a0fad3b3449fc7de7f7e34c973c454fef4388da`。约 9.1 GB，包含模型、processor、tokenizer 和评测元数据，不包含 SFT 优化器状态或训练图像。
- GitHub 已有 harness/SFT/eval；RL adapter、在线权重同步与 GRPO 入口尚未实现，工作清单见 [RL 接力说明](../rl_handoff.md)。

## 2. 环境边界与版本依据

以下是 **roilab201 的实装记录**，不是已经在 A800 验证的整机安装锁文件。完整关键包及实际安装来源见 [roilab201_versions.json](roilab201_versions.json)。

| 环境 | Python | 核心组件 | 用途 |
| --- | --- | --- | --- |
| RPent | 3.11.16 | torch 2.7.1、torchvision 0.22.1、Transformers 4.57.6、MuJoCo 3.3.0、robosuite 1.5.2、NumPy 1.26.4 | LIBERO/PRO、SAM3、harness 调度与渲染 |
| OpenPI `.venv` | 3.11.14 | torch 2.7.1、Transformers 4.53.2、JAX 0.5.3、Flax 0.10.2 | 冻结的官方 `pi05_libero` 服务 |
| planner-vLLM | 3.11.17 | vLLM 0.28.0+cu129、torch 2.13.0+cu129、Transformers 5.19.0 | 已验证的 SFT planner 推理 |
| SFT | 3.11.17 | torch 2.13.0+cu129、Transformers 5.19.0、Accelerate 1.15.0、DeepSpeed 0.20.1 | 3090 全参训练 |
| RL | 待 A800 配置 | verl 与其匹配的 torch/vLLM/Transformers | 单独安装，不直接套用 SFT 依赖 |

注意两个来源差异：

1. `releases/v5/dependencies.json` 原来列出的官方 LIBERO checkout 是工作区参考源码。实际仿真使用 **RLinf/RPent 配套的 `rpent-libero`**，其提交见版本快照和下面的 override 文件；不要改装官方旧版 LIBERO 后直接比较 SR。
2. 本机 OpenPI 的 `b8e1dd7` 是本地初始化快照，许多运行文件未被该 Git 提交跟踪。它不是官方可 checkout 的完整版本。下面改用已核对的官方上游提交作为 A800 安装起点；新环境须重新做基线，不能宣称与旧机逐项一致。

## 3. 目录、网络与登录

先选择 A800 上可写且容量充足的位置；以下两行的 `/path/to` 必须替换。不要照搬 roilab201 的 `/mnt/disk1`、`/mnt/disk3` 绝对路径。

```bash
export DUALSYS_ROOT=/path/to/dualsys-vla
export DUALSYS_STORE=/path/to/dualsys-storage
git clone https://github.com/BettyChen0616/dualsys-vla.git "$DUALSYS_ROOT"
mkdir -p "$DUALSYS_STORE"/{envs,models,data,logs,cache}
cd "$DUALSYS_ROOT"
export HF_HOME="$DUALSYS_STORE/cache/huggingface"
export OPENPI_DATA_HOME="$DUALSYS_STORE/cache/openpi"
export NO_PROXY=localhost,127.0.0.1,::1
export no_proxy="$NO_PROXY"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="$DUALSYS_ROOT:$DUALSYS_ROOT/rpent${PYTHONPATH:+:$PYTHONPATH}"
export TZ=Asia/Shanghai

# 独立的下载/安装工具环境；系统需已有 python3、git 和 NVIDIA 驱动。
python3 -m venv "$DUALSYS_STORE/envs/tools"
"$DUALSYS_STORE/envs/tools/bin/python" -m pip install uv 'huggingface_hub==1.9.0' socksio
export PATH="$DUALSYS_STORE/envs/tools/bin:$PATH"
hf auth login
hf auth whoami
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m
```

HF token 在目标机交互输入，不进入仓库。HTTP/SOCKS 代理按目标机网络设置；`socksio` 用于解决本次出现过的 SOCKS 登录依赖报错。不要照抄旧机代理端口。`NO_PROXY` 保证本地模型 RPC 不经过外部代理；使用远端 Ray/RPC 时补入相应内网地址。以上环境变量也需要在后续终端设置。

## 4. 安装 RPent、仿真与 SAM

```bash
cd "$DUALSYS_ROOT"
git clone https://github.com/RLinf/RPent.git rpent
git -C rpent checkout 3ed1dbc17c9f09520e8ab1788823b279dbe6c539
uv venv --python 3.11 "$DUALSYS_STORE/envs/rpent"
export RPENT_PY="$DUALSYS_STORE/envs/rpent/bin/python"
uv pip install --python "$RPENT_PY" \
  --overrides docs/environment/rpent-overrides.txt \
  -e './rpent[libero-pro]' imageio-ffmpeg 'websockets==17.1' 'httpx[socks]' omegaconf
uv pip check --python "$RPENT_PY"

# 两个资产包都需要；不需要下载整套演示数据来运行 RL 环境。
"$DUALSYS_STORE/envs/rpent/bin/libero-download-assets" --skip-existing
"$DUALSYS_STORE/envs/rpent/bin/liberopro-download-assets" --skip-existing
hf download facebook/sam3 sam3.pt --local-dir "$DUALSYS_STORE/models/sam3"
export SAM_CHECKPOINT="$DUALSYS_STORE/models/sam3/sam3.pt"
```

`rpent-overrides.txt` 固定已安装的主要仿真/VCS 依赖，其他传递依赖仍由 resolver 决定，A800 首次安装后应保存自己的完整 lock/freeze。SAM 下载需要对应模型访问权限；RPent 文档也提供 ModelScope 下载路径。RPent 环境保留 MuJoCo 3.3.0，不能因另一个训练包而整体升级。这里安装的 RPent OpenPI 依赖只是 RPent 的依赖项；正式 VLA 服务使用下一节的官方独立环境。

## 4.1 当前 H1 框架新增依赖

从仓库根目录安装固定 X-Harness 源码；无需安装该项目的其他机器人环境：

```bash
mkdir -p code
git clone https://github.com/google-research/x-as-policies.git code/x-as-policies
git -C code/x-as-policies checkout 075a32b508b4c8877abf559e5288e91bf0e567c2
"$RPENT_PY" -m pip install 'pydantic>=2,<3' pytest
```

已有 checkout 时先检查工作区，再切换固定提交。当前框架通过 `code/x-as-policies/x_harness` 导入模块；上游许可见 `simplevla/harness_v4/LICENSE`；版本固定为上述提交。

## 5. 安装官方 OpenPI，下载两类权重

官方安装方法见固定版本的 [OpenPI README](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md)。此上游提交已确认可获取，但本次尚未在 A800 执行安装。

```bash
cd "$DUALSYS_ROOT"
git clone https://github.com/Physical-Intelligence/openpi.git openpi
git -C openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi submodule update --init --recursive
cd openpi
uv venv --python 3.11 .venv
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
export OPENPI_ROOT="$DUALSYS_ROOT/openpi"
export OPENPI_PY="$OPENPI_ROOT/.venv/bin/python"
export PI_CHECKPOINT="$("$OPENPI_PY" -c 'from openpi.shared import download; print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))')"

cd "$DUALSYS_ROOT"
hf download Janechen525/dualsys-vla \
  --revision 3a0fad3b3449fc7de7f7e34c973c454fef4388da \
  --local-dir "$DUALSYS_STORE/models/dualsys-vla-v5"
export PLANNER_CHECKPOINT="$DUALSYS_STORE/models/dualsys-vla-v5"
sha256sum "$PLANNER_CHECKPOINT/model.safetensors"
```

期望权重 SHA256：`cca220c965fea6c65a44fc84781ca73df5acc22e3873a89377d880bb81a1513b`。
HF 上的 Qwen 是 **planner**；官方 `pi05_libero` 是独立下载、保持冻结的 **VLA**。本项目 v5 的 VLA 不使用 `RLinf-Pi05-LIBERO-130-fullshot-SFT` 替代。下载目录需同时容纳二者、SAM、环境依赖及后续 RL checkpoint/视频。

## 6. Planner 推理环境

创建独立 Python 3.11 环境，安装与 A800 驱动兼容且支持 Qwen3.5 的 vLLM/torch 组合；先参考本机实装版本表，再按目标 CUDA wheel 构建选择。带 `+cu129` 的本机版本不应直接假设能在默认 PyPI 安装。安装完成后设置：

```bash
export VLLM_PY="$DUALSYS_STORE/envs/planner-vllm/bin/python"
"$VLLM_PY" -c 'import torch, transformers, vllm; print(torch.__version__, torch.version.cuda, transformers.__version__, vllm.__version__); assert torch.cuda.is_available()'
"$RPENT_PY" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
"$RPENT_PY" -m unittest discover -s simplevla -p 'test_*.py' -q
```

首次基线需要支持服务端的 `qwen3_coder` 工具解析器、`enable_thinking=false` 和最多 6 张图像。不要只验证纯文本生成就判定环境可用。若安装的 vLLM 参数不同，应先适配启动器并记录版本；`--flashinfer-py311-overlay` 仅用于日志出现 `array.array[int]` 导入报错时。

## 7. A800 先跑通已有评测

先用 GPU 0 做 planner、GPU 6 做 SAM、GPU 7 做 OpenPI，环境渲染放 GPU 5。此分配只是独立基线起点，不能和后续 RL worker 重叠运行。服务脚本要求 `OPENPI_ROOT/.venv/bin/python` 存在；日志目录必须是新目录。

```bash
cd "$DUALSYS_ROOT"
export RUN_TAG="$(date +%Y%m%d-%H%M%S)"
"$RPENT_PY" -m simplevla.eval.serve --strategy harness \
  --qwen-checkpoint "$PLANNER_CHECKPOINT" --model dualsys-vla-v5 \
  --vllm-python "$VLLM_PY" --qwen-gpus 0 \
  --sam-checkpoint "$SAM_CHECKPOINT" --sam-gpu 6 \
  --openpi-root "$OPENPI_ROOT" --pi-checkpoint "$PI_CHECKPOINT" --pi-gpus 7 \
  --max-num-seqs 16 --logs "$DUALSYS_STORE/logs/services-$RUN_TAG"
```

在另一个设置相同变量的终端，从 1 个环境开始，再提升到 4、8、16：

```bash
cd "$DUALSYS_ROOT"
export RUN_TAG="$(date +%Y%m%d-%H%M%S)"
"$RPENT_PY" -m simplevla.eval.evaluate --dataset libero --policy harness \
  --suite libero_spatial --tasks 0 --init-ids 0 --seed 0 \
  --model dualsys-vla-v5 --harness-version 3 --external-limits \
  --max-turns 20 --max-steps 400 --long-max-steps 600 --episode-seconds 600 \
  --parallel 1 --render-gpus 5 --record-video \
  --out "$DUALSYS_STORE/logs/smoke-$RUN_TAG"

# 正式迁移基线：使用 v5 实际验证清单，不能用旧默认清单。
"$RPENT_PY" -m simplevla.eval.evaluate --dataset libero --policy harness \
  --manifest releases/v5/libero160.tsv --model dualsys-vla-v5 \
  --harness-version 3 --external-limits --max-turns 20 \
  --max-steps 400 --long-max-steps 600 --episode-seconds 600 \
  --parallel 16 --render-gpus 5 --record-video \
  --out "$DUALSYS_STORE/logs/libero160-v5-$RUN_TAG"
```

端口默认 planner `8000`、SAM `8114`、OpenPI `8221`，服务监听本地。验收包括两路图像、SAM 坐标→move_to、VLA 执行、stop 计分和 MP4；策略失败是有效样本，RPC/渲染失败需单列。SR 的迁移差异应结合环境版本和采样并发判断，不要求单次实验恰好等于 48.75%。

LIBERO-PRO 使用 `python -m simplevla.eval.captain_pro --out <state_bank>` 下载 CaPtain 固定 800 起点，再给 `evaluate` 传入 `--dataset libero-pro --manifest <state_bank>/manifest.tsv --initial-state-bank <state_bank>`，其余预算保持一致。默认本地 PRO 770-cell 清单不是同一评测契约；详见 [eval README](../../simplevla/eval/README.md#captain-libero-pro-800-与-sft-完成后接续)。

## 8. SFT 原服务器记录与迁移

新的 H1 SFT 可在目标机运行，使用 [接力指南](../data_sft_handoff.md) 的可配置路径、框架 4 / H1 和独立 ZeRO-3 配置。以下为历史 v5 复现实验记录。

原工作区：`/mnt/disk3/cs25-chenjy/agentic-vla`；大文件目录：`/mnt/disk1/cs25-chenjy/data`。
v5 原始 checkpoint：`005_sft_v5_708/qwen35-4b-10ep/checkpoints/checkpoint-3090`（相对大文件目录）。
训练解释器：`/mnt/disk1/cs25-chenjy/.cache/simplevla-sft-qwen35/bin/python`。

继续 SFT 参考 [SFT README](../../simplevla/sft/README.md)，显式传入 `--validation releases/v5/libero160.tsv`、`--harness-version 3`、`--eval-external-limits`、`--eval-max-turns 20`、`--eval-max-steps 400`、`--eval-long-max-steps 600`。训练入口还依赖 `VLN/LLaMA-Factory/examples/deepspeed/ds_z3_config.json`，需 checkout [VLN 固定版本](../../releases/v5/dependencies.json)。A800 从 HF 权重开始新的 RL 优化器，不需要搬迁旧 SFT 的 optimizer；若要继续 SFT，则另行同步数据及图像路径。

## 9. 接力与排障

- GitHub 同步代码、配置、文档和小型结果汇总；HF 同步可独立加载的 checkpoint、tokenizer/processor、revision 和指标。
- 每次 RL 实验记录代码 SHA、HF revision、依赖快照、任务清单/状态哈希、工具预算、采样参数、GPU 分工与北京时间。视频/轨迹留目标机数据盘，不提交 Git。
- `Network is unreachable`：检查目标终端代理；`socksio` 错误：在实际运行 HF 的环境安装 `httpx[socks]` 或 `socksio`。
- `robots.libero` 导入失败：检查 `rpent/` 布局和 `PYTHONPATH`；资产不存在：检查两个下载命令及实际安装的包路径。
- EGL、CUDA 或自定义算子失败：先检查驱动、torch CUDA 构建、libEGL 可见性及最小 GPU smoke，再扩大并发。OpenPI 依赖冲突应在其独立环境解决。
- RL 下一步直接执行 [接力工作清单](../rl_handoff.md)，完成单次更新和恢复验证后再启动长期训练。
