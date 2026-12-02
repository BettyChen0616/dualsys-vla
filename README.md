# DualSys-VLA

DualSys-VLA 使用视觉语言规划器调用冻结的机器人策略，通过工具反馈和短期记忆完成任务分解、执行与恢复。
仓库名为 `dualsys-vla`，Python 包名保留 `simplevla`。

- **规划器**：Qwen3.5-4B，全参数 SFT；也支持兼容 OpenAI Chat Completions 的服务和已配置的 Codex CLI。
- **机器人策略**：官方 OpenPI `pi05_libero`，训练 planner 时保持冻结。
- **工具**：`sam`、`move_to`（支持夹爪开合）、`vla`（指令与执行时长）、`stop`。
- **环境**：LIBERO、LIBERO-PRO；支持共享模型服务、并行环境、MP4 和逐回合轨迹。
- **权重**：[Janechen525/dualsys-vla](https://huggingface.co/Janechen525/dualsys-vla)。

## 双服务器协作

| 服务器 | 配置 | 职责 |
| --- | --- | --- |
| `roilab201` | 6×RTX 3090 24 GB | 数据整理、全参 SFT、逐 epoch 验证与最佳权重发布 |
| `agentic-vla` | 8×A800（容量和驱动待目标机确认） | RL infra、在线 rollout、GRPO 训练与评测 |

**A800 接力入口：[环境配置 README](docs/environment/README.md) → [RL 实施与验收清单](docs/rl_handoff.md)。**
包括实际环境版本、RPent 仿真依赖约束、官方 π0.5 与 v5 planner 下载、基线命令、GPU 起跑分工、
多轮训练契约及奖励设计。当前 RL adapter 和训练入口待 A800 实现；不将现有评测服务视为在线 RL 系统。

v5 HF 权重目前私有，使用固定 revision `3a0fad3b3449fc7de7f7e34c973c454fef4388da` 下载。
代码经 GitHub 同步，模型经 HF 同步；原始轨迹、训练图像和视频保留在各服务器数据盘。

## 项目结构

```text
simplevla/
  harness/       工具协议、规划器、仿真运行时和单回合 rollout
  eval/          服务编排、并行评测、固定清单、指标汇总
  sft/           轨迹准备、全参 SFT、每 epoch 自动评测
releases/v5/     v5 训练元数据、验证清单、指标和外部依赖版本
```

本仓库上传源码与实验汇总；训练图像、原始轨迹、日志、模型大文件及优化器状态单独存储。

## 环境与外部组件

当前代码快照来自训练服务器，保留部分服务器路径默认值和历史采集脚本。迁移到新服务器时，
应通过 CLI 指定 Python 环境、模型、数据及输出路径；历史脚本的固定路径需要按新目录调整。

运行依赖已经安装 LIBERO/PRO、MuJoCo、robosuite 和 SAM3 的 RPent 环境。
OpenPI、vLLM、SFT 使用各自的 Python 环境，避免合并不兼容的依赖。
实际安装版本和迁移步骤以 [环境 README](docs/environment/README.md) 为准；工作区参考源码记录见
[dependencies.json](releases/v5/dependencies.json)，训练 Python 依赖见
[requirements.txt](simplevla/sft/requirements.txt)。PyTorch、torchvision 需匹配目标 GPU 和 CUDA。

仓库根目录的外部组件布局沿用训练工作区：

```text
rpent/              RPent checkout，包含 rpent/ Python 包和 robots/ 入口
VLN/                VLN checkout，包含 LLaMA-Factory/examples/deepspeed/ds_z3_config.json
code/LIBERO/        可选的 LIBERO 资产位置
LIBERO-PRO/         可选的 LIBERO-PRO 资产位置
```

这些组件及各自权重不包含在此仓库。设置好 RPent 环境后，从仓库根目录运行：

```bash
export PYTHONPATH="$PWD/rpent${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
hf download Janechen525/dualsys-vla --local-dir ./checkpoints/v5
```

## 启动服务并推理

使用 RPent 的 Python 启动共享服务，替换下面三个本机路径：

```bash
python -m simplevla.eval.serve --strategy harness \
  --qwen-checkpoint "$PWD/checkpoints/v5" --model dualsys-vla \
  --vllm-python /path/to/vllm-env/bin/python \
  --openpi-root /path/to/openpi --pi-checkpoint /path/to/pi05_libero \
  --qwen-gpus 0 --sam-gpu 4 --pi-gpus 5 --max-num-seqs 16 \
  --logs "$PWD/logs/services-v5"
```

在另一终端使用同一 RPent 环境执行单个任务：

```bash
python -m simplevla.harness.rollout \
  --planner chat --model dualsys-vla --planner-url http://127.0.0.1:8000/v1 \
  --benchmark libero --suite libero_spatial --task 0 --init-id 0 \
  --harness-version 3 --external-limits --max-turns 20 --max-steps 400 \
  --episode-seconds 600 --record-video --out "$PWD/logs/rollout-demo"
```

`sam` 返回候选位置；`move_to` 和 `vla` 执行后，规划器依据新图像与工具反馈判断进度。
环境成功标签仅用于后台评分，不提供给规划器。v3 在控制步或常规 turn 达到上限时，
最多保留一次普通只读决策机会；不会向模型注入“最后机会”提示。

## v5 发布记录

v5 在 708 条轨迹、5,546 个监督回合上训练 Qwen3.5-4B，全参更新，10 epochs，
6×RTX 3090，BF16、DeepSpeed ZeRO-3，有效 batch 18，初始学习率 `1e-5`。
训练集保留原始 teacher 决策与上下文，包括 704 条原生成功轨迹及 4 条历史 stop 修复轨迹。
最佳 checkpoint 为 **epoch 10 / global step 3090**，按每轮固定 LIBERO-160 验证选择。

| 评测 | Episodes | 严格成功率 | 最终环境成功率 |
| --- | ---: | ---: | ---: |
| LIBERO，4 套件，init 40–43 | 160 | 48.75%（78/160） | 见逐回合实验产物 |
| LIBERO-PRO Pos+Task，8-cell | 800 | 16.375%（131/800） | 19.00%（152/800） |
| LIBERO-PRO Pos+Task，6-cell，排除 LIBERO-10 | 600 | 20.833%（125/600） | 23.833%（143/600） |

严格成功要求在环境成功状态下调用 `stop()`；最终环境成功率不要求 stop。
PRO 采用 CaPtain 固定的 800 个起点，包括预设的 5 个替换状态，但使用 SimpleVLA 的工具与预算，
不能视为对 CaPtain agent 的逐项复现。v5 预算为常规 20 turn、短任务 400 / 长任务 600 控制步、600 秒。

原始汇总见 [evaluation.json](releases/v5/evaluation.json)，训练说明见
[training_metadata.json](releases/v5/training_metadata.json)。训练数据本身未随权重发布。

## 训练、评测与检查

- [SFT 说明](simplevla/sft/README.md)：全参训练和逐 epoch 自动评测。
- [评测说明](simplevla/eval/README.md)：并行服务、CaPtain PRO 800 清单和接续评测。
- [Harness 说明](simplevla/README.md)：单回合入口和策略后端。

v5 的实际验证清单是 `releases/v5/libero160.tsv`；不要将历史默认清单视为本次实验划分。
纯 CPU 回归检查：

```bash
python -m unittest discover -s simplevla -p 'test_*.py' -q
```

本仓库复用 RPent、VLN、LIBERO/PRO 与 OpenPI，外部组件遵循各自许可。
发布的 Qwen 衍生权重在 HF 仓库保留底座 Apache-2.0 许可；本代码快照未另行指定开源许可。
