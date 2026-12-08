# agentic-vla：8×A800 RL 接力

2026-12-05 更新：当前训练按两卡配置，起点改为本机 sft_554 第 10 轮 H1 权重。
GPU 0、1 正在执行 16 并行难度采集；GPU 2、3 已通过两次真实 GRPO 更新、
ZeRO-3 恢复及新策略重载验收，指标已同步 SwanLab。两卡入口和 130-task pass@4 见
[simplevla/rl/README.md](../simplevla/rl/README.md)。下文保留早期 v5/H3、8 卡设计背景，
不再代表本次实验的资源配置或行为协议。

更新：2026-12-02（北京时间）。先按 [环境 README](environment/README.md) 建立可用的仿真和服务，再搭建下面的训练接口。本文中的 RL 模块和参数是实施建议，不是已经可启动的训练脚本；本次没有登录 A800 或启动远程训练。

当前接力任务优先进行 [H1 数据合成与 SFT](data_sft_handoff.md)。本文保留 v5/H3 的 RL 设计起点；若后续使用 H1 新模型，必须同步切换输入、工具协议与预算，不直接混用两版契约。

## 目标与起点

`roilab201` 负责 SFT，`agentic-vla` 负责 RL infra 和训练。初始策略为 HF `Janechen525/dualsys-vla` 的 v5 最佳 Qwen3.5-4B（epoch 10），固定 revision `3a0fad3b3449fc7de7f7e34c973c454fef4388da`。只训练 planner；官方 OpenPI `pi05_libero` 和 SAM3 冻结。

学习对象同时包含工具选择、VLA 指令语言、任务粒度、执行时长、恢复策略和停止时机。v3 允许一个合理操作目标包含连续动作，不应硬编码为每次只能 pick 或 place，也不奖励仅改变措辞的“伪恢复”。

## 可复用代码与缺口

| 部分 | 已有入口 | A800 需要完成 |
| --- | --- | --- |
| 工具与输入 | `simplevla/harness/protocol.py`、`rollout.py`、`runtime.py`、`feedback.py` | 接入 RL 多轮 agent loop，保留图像、memory、反馈和工具参数语义 |
| 推理 | `harness/planners.py`，`eval/serve.py` | 增加可配置随机采样、原始 token/logprob 记录及在线权重同步 |
| 调度与评测 | `eval/run_jobs.py`、`evaluate.py`、`summarize.py` | 复用独立 env、基础设施重试、结果结构与固定清单 |
| 数据与模型 | v5 HF checkpoint、`releases/v5/libero160.tsv` | 生成无验证泄漏的 RL cell 清单；实现训练/恢复/导出 |
| 算法 | 本仓库尚无 `simplevla/rl/` | 新建 adapter、reward、GRPO 配置和训练入口，并记录验收结果 |

原服务器参考源码 `code/verl` 的上游为 `https://github.com/verl-project/verl.git`，本地提交 `90b3f11fd7bf85ba4ab2ce7dbf8d7922bb145fd0`；未随本仓库上传。可克隆此版本检查 agent-loop 和 Qwen3.5 支持，参考 `recipe/retool`、`deepeyes`、`collabllm`、`infigui-g1`。各 recipe 依赖的 verl 版本不同，不能把历史脚本直接当成当前统一训练入口。

```bash
cd "$DUALSYS_ROOT"
mkdir -p code
git clone https://github.com/verl-project/verl.git code/verl
git -C code/verl checkout 90b3f11fd7bf85ba4ab2ce7dbf8d7922bb145fd0
```

当前该 checkout 的 vLLM extra 选择 torch 2.14.0、vLLM 0.34.0、Transformers 5.18.0，涉及 CUDA 13 构建；本机 SFT 是 Transformers 5.19.0/CUDA 12.9，**不能合并依赖直接安装**。A800 先核对驱动与轮子，再按该版本 `pyproject.toml`/安装说明构建独立环境；若改选其他兼容提交，记录替代 SHA。Qwen3.5 的多模态输入、混合注意力内核、logprob 和参数同步必须用真实 checkpoint 验证，不能仅凭 import 成功进入长训。

## 必须保留的 rollout 契约

1. **输入一致**：沿用 v3 system prompt、front/wrist 图像顺序、最近回合与目标状态。当前每 turn 重建请求，并非把所有回合无限拼接；新的 RL adapter 要对每个实际请求保存 prompt token、图像预处理结果、生成 token、结束标记、策略版本和 logprob。
2. **监督范围**：只优化 planner 生成的决策与工具参数。图像、用户/系统消息、环境回执和执行器生成的字段不计为模型响应。重新计算 logprob 必须使用该 turn 当时的前缀，不能把截短 memory 或后来的观测拼回旧回答。解析后的 JSON 不能替代原始采样 token。
3. **采样与分组**：现有 `ChatPlanner` 是 `temperature=0` 的评测路径，不能直接拿来产生 GRPO 候选。训练配置随机采样；同一组 n 条共享任务、init ID、环境 seed 和初始状态哈希，但独立环境、独立生成随机种子。组内奖励全相同时按所选 GRPO 实现处理，并记录比例。
4. **任务划分**：候选来自 LIBERO 130 tasks；init 40–43 以及与验证状态哈希重合的 cell 排除。最初讨论的“400 个 RL 任务”应具体化为可追踪的 task×initial-state cells，而非宣称 LIBERO 有 400 个独立任务。难度筛选清单尚需构建并冻结。
5. **预算与退出**：先沿用 20 个常规 turn、400/600 控制步、600 秒，启用 `external-limits`。上限后最多一次普通只读决策；只有 stop 被接受，其他请求不执行，也不作为已执行动作计分。RL adapter 必须显式区分有效停止、策略截断、墙钟超时和基础设施错误。
6. **证据边界**：环境成功谓词可用于 reward/离线统计，不传给 planner。SAM 不推进仿真，只有 move_to/VLA 后判读动作效果；动作回执不是物体语义完成的证明。SAM 坐标和 move_to 目标共用桌面坐标（米），保留开夹爪放置与 VLA release 两条路径。
7. **在线策略**：每批 rollout 绑定 policy version；更新后确认 vLLM 已加载新权重。静态 Chat Completions 评测服务不会自动追随训练参数。不能把旧版本 rollout 当作当前策略的 on-policy 样本。

## Reward 的第一版边界

- 先实现可解释的基线：`r_task = 1` 当且仅当有效 episode 在环境成功状态下调用 stop，否则为 0。保持与严格评测口径一致。
- 同时保存 `ever_success`、`host_final_success`、`success_at_stop`，分别分析曾成功后破坏结果、成功但未 stop、正确停止。曾经成功不等于最终成功，不直接给予完整终局奖励。
- 子任务进度模型是后续第二目标，目前未提供已训练权重。先留独立 reward 项和日志接口；通过独立标注/验证后再启用其权重，不能用末端位移、像素差或 planner 自述直接代替语义推进。
- 无效 SAM 重复、无变化 VLA 重试记录诊断指标；不要在第一版未经验证就把所有重复调用判负。同一指令持续推进可以是正确策略。
- 基础设施失败按独立状态重试或剔除并报告，不能默认为任务失败来污染策略奖励。对外报告有效分母与失败数。

## 8 卡资源的起跑方案

先查每卡显存容量、驱动、NVLink/PCIe 与 CPU 内存。以下是可调的起点，不是已测吞吐或最优配置：

| GPU | 第一版 RL 分工 |
| --- | --- |
| 0–3 | planner actor/ref 与 rollout worker；通过选定 verl 的资源池和阶段调度管理 |
| 4–5 | 官方 π0.5 两个副本；先单副本确认瓶颈，再开启第二个 |
| 6 | SAM3 |
| 7 | EGL 渲染，初始 8–16 个环境 |

训练的 rollout 模型由 verl 管理，不再同时启动静态 planner 服务。冻结工具可单独启动，例如：

```bash
# 各命令使用独立终端/进程，并沿用环境 README 的变量。
CUDA_VISIBLE_DEVICES=6 "$RPENT_PY" -m simplevla.harness.sam_server \
  --checkpoint "$SAM_CHECKPOINT" --port 8114

CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$OPENPI_PY" -m simplevla.eval.openpi_server \
  --checkpoint "$PI_CHECKPOINT" --port 8221

# 第二个副本按需启用，RL 调度器需显式分配请求端口。
CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$OPENPI_PY" -m simplevla.eval.openpi_server \
  --checkpoint "$PI_CHECKPOINT" --port 8222
```

先以 4 个不同 cell × `rollout_n=4`（16 条轨迹）打通单次更新，micro-batch 从 1 起；再测试 8×4、16×4。此处 batch 指不同初始 cell 数，环境并发和轨迹总数分开设置；具体配置还须满足 trainer 的 batch/world-size 整除规则。此前 8×A100 的 32×8 不能直接作为本机默认值。

记录每轮 rollout/训练/权重同步时间、有效 episode/min、服务队列时延、显存峰值、CPU 内存、奖励方差、组内全零/全一比例，再决定加大 n、batch 或环境并发。需要 offload 时先核对 CPU 内存和传输耗时。

## 验收顺序与交付物

1. **环境**：依赖快照、GPU 自检、CPU 回归检查；一个 LIBERO cell 具备双视图、四工具、轨迹和可播放视频。
2. **迁移基线**：固定 v5 revision 跑 LIBERO-160，保存严格 SR、最终环境 SR、ever-success、各 suite 成功数、turn 分布、工具比例、耗时与失败原因。冻结同一清单和预算用于后续对比。
3. **采样闭环**：同一 cell 的 n 条独立 rollout；检查 task/init 哈希、图像顺序、token 对齐和 loss mask，无 privileged success 信息泄漏。
4. **单次训练更新**：使用具有奖励差异的有效组，loss/梯度有限；至少一项应训练参数发生变化，冻结工具权重保持不变，下一批推理可确认新的 policy version。
5. **恢复与验证**：保存 RL checkpoint（含优化器/调度器/RNG）、恢复后继续一个 update；导出 HF 格式并使用现有 eval 入口加载。长期训练前先确认没有 silent fallback 或旧权重服务。
6. **正式训练**：冻结 RL cell 清单和 reward 版本；按固定 update 间隔 eval-160，最佳权重按同一严格 SR 选取，最终按 CaPtain 800 起点评测 PRO。

建议新增 `simplevla/rl/` 存放 adapter、reward、训练入口、配置与 README；通过 GitHub 提交同步回来。RL checkpoint 使用独立、具名的 HF repo 或 release 分支，保留 v5 基线 revision；同时交付代码 SHA、环境锁文件、训练清单哈希、曲线和评测摘要。原始 rollout/MP4 存 A800 数据盘，SFT 如需回流再同步其数据清单与图像。
