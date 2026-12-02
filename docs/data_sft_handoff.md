# 当前 H1 采集数据与 A800 独立采集说明

更新：2026-12-02（北京时间）。roilab201 继续完成本批 4000 条 H1 数据；A800 另建采集清单、独立生成数据并做 SFT。本页说明本批数据是什么、如何产生和怎样进入训练，不要求目标机接管、续跑或搬运本批实验。

## 1. 本批数据的任务与初始状态

| 套件 | 任务数 | 计划采集条数 |
| --- | ---: | ---: |
| LIBERO-Spatial | 10 | 310 |
| LIBERO-Object | 10 | 310 |
| LIBERO-Goal | 10 | 310 |
| LIBERO-10 | 10 | 310 |
| LIBERO-90 | 90 | 2760 |
| **合计** | **130** | **4000** |

- 每个任务采集 30–31 个不同初始状态；100 个任务各 31 条，30 个任务各 30 条。
- 环境随机 seed=0，实际场景初始化由每条清单的 `init_id` 与状态哈希固定；这里的 4000 条是 task × initial-state cells，不是 4000 个独立任务。
- 候选来自 init 0–39、44–49，排除评测 init 40–43 及其状态哈希；本批还排除此前 8 条稳定性测试 cell。
- 清单内 4000 个 cell 和初始状态哈希各自唯一。按任务轮转调度，避免先跑完某一套件后才覆盖其他任务。
- 4000 是**计划尝试数**，包含成功和失败，不等于 4000 条 SFT 成功样本。基础设施失败单列重试，不作为有效任务结果。

A800 可以自主选择采集规模和配比，但应另存 manifest、环境 seed、初始状态哈希及模型配置。如果后续合并两台服务器的数据，按状态哈希去重，并保留 teacher、harness、预算和来源版本。

## 2. 教师与 harness 契约

| 项目 | 当前本批设置 |
| --- | --- |
| Teacher planner | Qwen3.8-27B；temperature=0、top_p=1、thinking 关闭 |
| 框架 / 行为 / 训练协议 | framework 4 / H1 / protocol 1 |
| 冻结 VLA | 官方 OpenPI `pi05_libero`，非 RLinf 替代权重 |
| 四工具 | `sam`、`move_to`、`vla(instruction, duration_s)`、`stop` |
| 单条预算 | 20 turn；Spatial/Object/Goal 400 step；LIBERO-10/90 600 step；600 秒墙钟 |
| 截断 | 硬限额，到上限不额外追加判断机会 |
| 记忆 | 当前计划、最近 3 轮决策和精简回执、最多 3 组 front/wrist 图像 |
| 并行 | 本机 8 环境；Qwen 用 GPU 1–4，SAM/π0.5/EGL 共用 GPU 5 |

`simplevla/harness_v4/` 表示代码框架，运行时显式指定 `--harness-version 4 --behavior-profile h1`。H1 保留原英文提示和原生 function call，不要求 H4 的 progress/goal_state JSON；当前没有实施输入删节或推理改写。

VLA 接收局部操作指令与 `duration_s`（0.25–10 秒）。当前 20 Hz 下，按 5 步 chunk 向上换算请求步数，预算可截断尾段；例如 0.6 秒请求 15 步。H4 profile 才使用整数 `step`，两种协议不能混用。

SAM 返回物体候选、置信度和桌面对齐的米制坐标；move_to 可复用仍有效的坐标，经 waypoint 到达目标后再开/合夹爪。SAM 不推进仿真。动作执行回执不等于语义成功，planner 依据图像继续、恢复或停止。环境成功真值只用于后台评判，不传入 planner。

## 3. 每条轨迹保存什么

```text
rollout/
  manifest.tsv                    任务、init、seed、状态哈希
  run.json                        本批运行契约
  summary.json                    完成后汇总
  episodes.jsonl                  完成后的逐 episode 索引
  libero/<suite>/tNNN_iNNN_s0/attempt-NNNNNN/
    config.json / manifest.json   版本、预算、代码与初始状态信息
    system.txt / tools.json       实际 system 与工具定义
    trajectory.jsonl             当轮上下文、图像引用、教师决策、参数、回执
    frames/                       每轮可见 front/wrist 图像
    audit.jsonl                   私有环境成功记录
    control_states.jsonl          逐控制步状态
    episode.mp4                   双视角 H.264 视频
    result.json                   成功、终止原因、turn/step/耗时、工具统计
```

分别记录 `success_at_stop`（成功状态下正确停止）、`ever_success`（过程中曾成功）和最终环境状态。曾成功但没有正确 stop 的轨迹保留作分析，不能直接当作成功监督。视频和完整日志用于后续核验；GitHub 只发布代码与说明，不包含本批原始轨迹或采集清单。

## 4. A800 独立采集所需代码与环境

先完成 [环境 README](environment/README.md) 的 RPent、OpenPI、planner-vLLM 安装，设置目标机自己的模型、Python 与数据路径。当前框架额外依赖固定版本 X-Harness：

```bash
cd "$DUALSYS_ROOT"
git pull --ff-only origin main
mkdir -p code
git clone https://github.com/google-research/x-as-policies.git code/x-as-policies
git -C code/x-as-policies checkout 075a32b508b4c8877abf559e5288e91bf0e567c2
"$RPENT_PY" -m pip install 'pydantic>=2,<3' pytest
```

已有 checkout 时先检查未提交改动，不重复 clone。仅复用所需源码模块，无需安装 X-Harness 的全部机器人环境。教师和学生底座分别下载到目标机数据盘：

```bash
hf download Qwen/Qwen3.8-27B --local-dir "$DUALSYS_STORE/models/Qwen3.8-27B"
hf download Qwen/Qwen3.5-4B --local-dir "$DUALSYS_STORE/models/Qwen3.5-4B"
```

服务入口为 `simplevla.eval.serve`；独立采集使用 `simplevla.eval.evaluate` 和 A800 自己的 manifest。清单可通过 `simplevla.eval.prepare_eval_data` 生成，再根据目标配额选择 cell。记录自己的 GPU 分工，先验证少量任务的四工具、图像与视频，再扩大并行；本机 8 并行配置不是 A800 的吞吐结论。

本批契约对应的采集参数为：

```bash
"$RPENT_PY" -m simplevla.eval.evaluate \
  --dataset libero --manifest "$A800_MANIFEST" \
  --policy harness --harness-version 4 --behavior-profile h1 --model qwen3.8-27b \
  --parallel 8 --render-gpus "$RENDER_GPUS" \
  --max-turns 20 --max-steps 400 --long-max-steps 600 \
  --episode-seconds 600 --retry-infra 1 --record-video \
  --out "$A800_COLLECTION/rollout"
```

先设置这些变量并启动对应服务；`A800_MANIFEST` 是目标机独立清单。需要保持本批 H1 契约时，不加 `--external-limits`。如目标机改用不同策略或预算，应另记数据版本。

## 5. 成功轨迹到 SFT 数据

原始采集保留全部成败；导出阶段才选择成功轨迹。当前基础规则：

1. `valid=true` 且 `success_at_stop=true`，轨迹完整且有最终 stop；工具参数与实际调用一致，图像存在。
2. 按初始状态哈希去重，排除固定验证集 init 40–43 和对应状态哈希。
3. 现有 LIBERO-90 任务级保留集 **0–5、55–64、86–89** 不进入 SFT；它们可参与 130-task 采集，训练阶段继续排除。
4. 保留原始教师判断、工具参数、当时可见上下文和图像；不自动改写，不把 ever-success 伪装成正确 stop。
5. 工程导出后继续核验停止证据、有效恢复、SAM → move_to 传递和无进展回合，再冻结训练集。

```bash
mkdir -p "$DATASET_ROOT"
"$RPENT_PY" -m simplevla.sft.prepare_data "$A800_COLLECTION/rollout" \
  --validation releases/v5/libero160.tsv \
  --train-init-ids 0-39,44-49 --max-turns 20 \
  --out "$DATASET_ROOT/train.jsonl"
```

`DATASET_ROOT` 使用目标机新目录。可用 `--max-episodes` 限制候选规模；默认接受所有符合规则的成功轨迹。导出产生本机绝对图像路径，若以后迁移数据，应从原始轨迹重新导出，不直接复用旧机 JSONL 路径。H1 导出行的 `harness_version: 1` 是协议版本，不能改成框架版本 4。

## 6. Qwen3.5-4B 全参 SFT 与逐 epoch 验证

使用独立 SFT Python 3.11 环境，先安装目标机驱动兼容的 PyTorch/torchvision，再安装 `simplevla/sft/requirements.txt`。底座是**原始 Qwen3.5-4B**，不是 Qwen27 teacher，也不是自动续训历史 v5。

下面给出 8 卡、10 epochs、每轮 eval-160 的启动配置。路径变量须在目标机设置；先保留 `--dry-run` 检查，再去掉它启动。SFT 的 GPU 应已释放，训练与 epoch 评测交替运行。

```bash
"$RPENT_PY" -m simplevla.sft.run \
  --data "$DATASET_ROOT/train.jsonl" --out "$TRAIN_OUT" \
  --base-model "$DUALSYS_STORE/models/Qwen3.5-4B" --epochs 10 \
  --validation releases/v5/libero160.tsv \
  --train-python "$SFT_PY" --eval-python "$RPENT_PY" --vllm-python "$VLLM_PY" \
  --openpi-root "$OPENPI_ROOT" --pi-checkpoint "$PI_CHECKPOINT" \
  --sam-checkpoint "$SAM_CHECKPOINT" \
  --deepspeed-config simplevla/sft/configs/ds_z3.json \
  --train-gpus 0,1,2,3,4,5,6,7 \
  --harness-version 4 --behavior-profile h1 \
  --eval-parallel 16 --plan-gpu 0 --sam-gpu 6 --pi-gpu 7 --render-gpus 1,2,3,4,5 \
  --eval-max-turns 20 --eval-max-steps 400 --eval-long-max-steps 600 \
  --eval-episode-seconds 600 --optimizer-state-retention latest \
  --dry-run
```

语言主干、视觉塔和投影层均训练；默认 BF16、ZeRO-3、梯度检查点、学习率 `1e-5`。micro-batch=1、梯度累积=3，8 卡有效 batch=24；历史 6 卡为 18，应单独记录差异。目标机 16 个评测环境是起跑设置，需要实测后调整。SAM 路径和 ZeRO-3 配置均可显式传入，不需要复制旧机绝对路径或 VLN 仓库。

固定验证清单 `releases/v5/libero160.tsv` 为四套件各 10 tasks × init 40–43；不要使用含 init 3 的历史默认清单。每轮 160 个有效结果齐备后进入下一 epoch。评测默认端口 18000/18114/18221；FlashInfer overlay 默认开启，不需要时加 `--no-flashinfer-py311-overlay`。

`epochs.json` 记录各轮结果，`best_checkpoint.json` 指向最高严格 SR 权重。所有 epoch 模型保留，`latest` 只保留最新 optimizer；使用同一目录和配置恢复。训练集规模、成功率和最终最佳模型从 A800 自己的数据和实验统计，不沿用本机或历史 v5 数值。
