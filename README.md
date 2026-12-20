# DualsysVLA

**当前分支 `robocasa-a800`：Qwen27 + H1 四工具 + Harness-VLA RLDX-1，RoboCasa365 Target50 采集。**
部署、四工具适配、外部任务提示词、500 条采集契约及续跑见 **[RoboCasa A800 手册](docs/robocasa_a800.md)**。下文保留基础 A800 的 LIBERO SFT/RL 说明；RoboCasa 使用独立环境和入口。

冻结官方 **π0.5**，通过 Qwen3.5 planner 的 SFT / GRPO 学习工具选择、VLA 指令语言与粒度、恢复和停止时机。当前正式协议为 **H1**，运行在重构后的 `simplevla/harness_v4/` 框架；`harness-version=4` 不表示使用 H4 prompt。

**当前分支：`release/a800`，默认配置：4×A800 / Qwen3.5-4B。** 更新时间：2026-12-14（北京时间）。

| 分支 / 标签 | SFT 与 RL 配置 | 交付状态 |
| --- | --- | --- |
| `release/3090` / `v2026.12.14-3090.2` | 2B；SFT ZeRO-2；RL FSDP1 DP4、vLLM TP4、32×8、micro1 | 包含 3090 原机完成 30-step 实验的代码；新安装仍须重新验收 |
| `release/a800` / `v2026.12.14-a800.2` | 4B，双卡 SFT ZeRO-3，有效 batch 6，四卡 RL FSDP1 DP4、vLLM TP4、32×8、micro4 | A800 安装流程、测试范围见[验收记录](docs/deployment/validation.md) |

两个分支共享 harness、数据及主要训练代码，区别集中在默认硬件 profile、部署说明和选择的 verl 补丁。请分别 clone，避免共用不同补丁的 `code/verl`。详细配置见 [3090](docs/deployment/3090.md) / [A800](docs/deployment/a800.md)。

**A800 同事请从[复现手册](docs/deployment/a800.md)开始。** 直接从原始 4B SFT554 权重出发可复现 RL 输入。复训 SFT 时请使用独立的 `sft-a800` 环境。

## 从零安装

```bash
git clone --branch release/a800 https://github.com/BettyChen0616/dualsys-vla.git
cd dualsys-vla
python3 scripts/deploy/bootstrap.py
export DUALSYS_STORE=/absolute/path/to/dualsys-storage
bash scripts/deploy/install_envs.sh tools
```

随后按 **[完整安装与实验指南](docs/deployment/README.md)** 配置 RPent、OpenPI、训练环境和 CUDA 算子，下载模型及资产。入口脚本不会自动启动 GPU 实验。需要复现固定代码时，checkout 对应 tag 后执行同样步骤。

依赖仓库均位于本仓库下面，Git 子模块固定上游提交；`bootstrap.py` 校验版本并恢复 verl。无需旧服务器的兄弟目录或软链接。

```text
dualsys-vla/
├── simplevla/
│   ├── harness_v4/       # H1 agent、planner、memory、runtime
│   ├── eval/             # LIBERO160、CaPtain PRO800、checkpoint 队列
│   ├── sft/              # 采集、审核、全参数 SFT、逐 epoch 评测
│   ├── rl/               # pass@4 难度筛选；历史两卡 RL
│   └── rl_verl/          # 当前四卡 GRPO、在线权重同步、恢复和验收
├── rpent/                # 仿真、SAM 及机器人适配
├── openpi/               # 官方 π0.5；独立 .venv
├── code/                 # x-as-policies、LIBERO、LIBERO-PRO、RLinf、sam3、verl
├── third_party/          # 完整 verl 基线 bundle、3090/A800 补丁及校验值
├── deployment/           # 两套 profile、固定依赖清单
└── scripts/deploy/       # 安装、路径配置、数据验收与启动入口
```

## 下载哪些权重与数据

**先确认访问权限。** 下表中 Janechen525 的三个 Hugging Face 仓库均为私有。请先取得读取权限，再执行 [固定版本下载命令](docs/deployment/README.md#2-下载模型资产与数据)。复现 A800 的 RL 可直接用 4B SFT554、SFT554 数据和 RL840，跳过教师采集、SFT 和难度过滤。

| 内容 | 来源 / 用途 |
| --- | --- |
| Qwen3.5-0.8B / 2B / 4B | `Qwen/Qwen3.5-{0.8B,2B,4B}`；选所需的 SFT base |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B`；合成教师，固定 revision 和文件哈希见 `docs/collection_pro1600/qwen38-27b.json` |
| SAM3 | `facebook/sam3` 的 `sam3.pt`；需要相应模型访问权限 |
| 官方 π0.5 LIBERO | `gs://openpi-assets/checkpoints/pi05_libero`；冻结执行器 |
| 4B H1 SFT554 checkpoint | [Janechen525/dualsys-vla-qwen35-4b-sft554](https://huggingface.co/Janechen525/dualsys-vla-qwen35-4b-sft554)；A800 RL 起点 |
| SFT554 | [554 条 / 4,989 监督 turn](https://huggingface.co/datasets/Janechen525/dualsys-vla-sft554)；含图像、校验与本机路径物化脚本 |
| RL840 | [840 cells / 35 tasks](https://huggingface.co/datasets/Janechen525/dualsys-vla-rl840)；冻结 RL 清单、状态包及评测清单 |

3090 原实验使用 **SFT756 的 2B epoch4 / checkpoint-3568**。这份 756 数据及该 2B checkpoint 尚未作为本次 GitHub 交付上传 HF；从 SFT554 训练新的 2B 可走完整流程，但不是原实验的精确复现。旧 `Janechen525/dualsys-vla` 的 v5/H3 权重也不是当前 H1 起点。

## 数据合成 → SFT → 难度筛选 → RL

1. **合成**：`simplevla.sft.collect_pro`，Qwen27 + H1，3090 用 16 个环境槽位，A800 配置为 32 个。PRO 160 task，每任务目标 10 个独立成功 seed，共 1,600 条成功候选。先验收、试采，再使用同一目录断点继续；见 [合成步骤](docs/deployment/README.md#4-数据合成)。
2. **筛选与 SFT**：严格 `success_at_stop`，保留真实工具回执/图像；`prepare_accepted` 统一去重、隔离评测状态，再逐 turn 检查模板与长度。`night_pipeline` 全参训练并逐 epoch 自动评测 LIBERO160，保存所有 epoch 推理权重和最新恢复状态。
3. **难度筛选**：`simplevla.rl.prepare` / `collect`，130 task × 50 init × 4 次，保留严格成功 1–3/4 的 mixed cells，再排除评测起点。旧采样只用于选题；RL 重新采 on-policy 轨迹。新筛选结果需要冻结新契约，不能覆盖 RL840 冒用旧验收。 PRO 四扰动、seed 11–49 的 2B RL30 pass@4 入口见 [1215 难度过滤实验](docs/pro_pass4_1215.md)。
4. **RL**：当前入口为 `simplevla.rl_verl`。每 outer step 32 cells × 8 episodes，32 环境滑动队列；FP32 主权重/梯度、BF16 计算，FA2 + FLA + causal-conv1d。只优化 planner，工具模型冻结。3090 每步异步保存恢复点，每 5 步导出权重并评测 LIBERO160。A800 每步异步保存，保留最新完整恢复点。每 5 步评测 LIBERO160，最后一步同时评测 LIBERO160 和 PRO800，保留 BF16 推理权重。

训练/采集/评测采用 20 turn、短任务 400 控制步、Long 600 步、600 秒 episode 限额。H1 的 VLA 参数是 `duration_s`。环境曾经成功不等于正确 stop；基础设施错误单列，不作为任务失败凑数据。

RL 使用 SwanLab 原账号 `janechen525` 和原项目 [simplevla-rl-verl](https://swanlab.cn/@janechen525/simplevla-rl-verl)。正式启动会核验登录。训练与完整评测指标汇入项目的实验表，登录条件与列名见[统一结果表说明](docs/deployment/README.md#swanlab-登录与统一结果表)。

A800 的可选 [2B 第二轮 30-step 配方](docs/rl2b_round2_a800_1215.md) 从第一轮 step30 的 HF 导出起步，沿用原 A800 四卡布局：GPU 0–3 训练，π0.5 在卡 0、SAM3 在卡 1，32×8、micro4，每 5 步评测 LIBERO160 + PRO800。该配方单独配置，默认 4B 配方保持原有排期。

## 结果与交接验收

A800 原实验从 SFT554 的 76/160、105/800 到 RL step 30 的 85/160、133/800，分别为 LIBERO 和 PRO 的严格 stop 成功数。见 [A800 实验记录与验收命令](docs/deployment/a800.md)。

3090 已完成的 30-step 运行：LIBERO160 从起点 **59/160（36.875%）** 到 step30 **88/160（55%）**。这些是原机实际结果，详情见 [3090 记录](docs/deployment/3090.md)，不是对新数据、新环境的效果保证。

本次发布验收范围见 [发布检查](docs/deployment/validation.md)。目标机须重新完成真实 2/4/6 图输入、算子、FSDP 梯度、TP4 概率/同步、工具环境及断点恢复验收；不得复制旧机器 `gates.json` 作为通过证明。SwanLab 项目为 `simplevla-rl-verl`，登录凭据在机器本地设置。

模型、视频、轨迹、日志、虚拟环境放 `$DUALSYS_STORE`，不入 Git；token、API key、密码不写入配置或 README。各依赖的许可证保留在对应仓库中。历史文档留作实验记录，以本 README 和 `docs/deployment/` 为当前交接入口。
