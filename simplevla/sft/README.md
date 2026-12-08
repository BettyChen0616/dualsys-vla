# SimpleVLA SFT

训练从本机原始 **Qwen3.5-4B** 初始化，更新语言主干、视觉塔和投影层。组织方式参考 [SimpleVLN SFT](../../code/SimpleVLN/sft/README.md)，使用独立的数据准备、训练和评测入口。训练复用 VLN 的 [DeepSpeed ZeRO-3 配置](../../VLN/LLaMA-Factory/examples/deepspeed/ds_z3_config.json)。本地 LLaMA-Factory 的依赖版本上限早于当前的 Qwen3.5 训练栈，因此训练入口使用支持 Qwen3.5 的 Transformers Trainer。

## 当前 H1 与跨服务器接力

当前 H1 使用框架 4、协议 1。SFT 逐 epoch 验证支持 `--harness-version 4 --behavior-profile h1`，默认 20 turn、400/600 step。新服务器使用 `--deepspeed-config simplevla/sft/configs/ds_z3.json` 可免去 VLN 目录依赖；旧实验不传该参数时仍使用原路径。

本批 4000 条数据说明、A800 独立采集及 10 epochs + eval-160 命令见 [接力指南](../../docs/data_sft_handoff.md)。本轮验证清单显式使用 `releases/v5/libero160.tsv`（init 40–43），不要沿用下文历史默认清单。A800 从自己的原始轨迹和图像导出 JSONL。H1 训练行保留 `harness_version: 1`，框架 4 是验证运行器选项。以下章节保留历史数据策略，不能混为本轮采集配置。

## 导出训练数据

11 月 28 日采集支持保留已完成轨迹后切换配置：旧调度器及其 worker 全部退出后，运行 `python -m simplevla.sft.collect_1128 --out /mnt/disk1/cs25-chenjy/data/1128_harness_v3_sft_800 --revision ordinary-external-limits --long-max-steps 600 --external-limits`。续跑清单、源码快照及运行配置保存在 `revisions/<revision>/`，轨迹仍在原 `qwen/libero/` 下；所有有效旧结果（包含任务失败）都会跳过，不重新采样。完成后仍等待用户筛选，不自动启动 SFT。

该版本使用 400／600 控制步，控制步或 turn 耗尽后最多追加一次普通决策，由外部执行器截断后续动作，见 [评测预算说明](../eval/README.md#采集预算与最终判断)。筛选时按每条轨迹的配置区分新旧采集；末尾未执行的 SAM、移动或 VLA 请求屏蔽监督。环境成功但推理明确说未完成的 stop 必须经图像核验与上下文重建后再考虑入库，不能原样作为正确停止监督。

在工作区根目录执行。评测源目录包含 `evaluation/manifest.tsv` 和逐回合产物，也可以传入 `evaluation/` 本身。

```bash
rpent_python=/mnt/disk3/cs25-chenjy/miniconda3/envs/rpent/bin/python
data_root=/mnt/disk1/cs25-chenjy/data
"$rpent_python" -m simplevla.sft.prepare_data \
  "$data_root/libero400-simplevla-qwen38-gfyh9097" \
  --max-episodes 200 --out "$data_root/simplevla-sft/train.jsonl"
```

只从已有的 `valid=true` 且 `success_at_stop=true` 回合导出，按任务交替取样。`--max-episodes` 限制入库条数，`--max-turns 15` 保留含 `stop()` 在内 15 轮以内的回合。默认接受任意 seed 和 init，可用 `--train-init-ids` 显式限定 init。导出按初始状态哈希去重，排除验证和测试拆分，保留当轮图像路径、实际调用、可见上下文和来源。训练用 Qwen3.5 官方模板重建和推理一致的前缀，遮蔽提示和图像 token，只监督当轮的决策文本、工具调用和结束符。导出的图像路径指向原评测目录。

## 全参训练与逐 epoch 评测

SFT Python 环境需预装与本机 GPU 和驱动兼容的 PyTorch、torchvision，再安装 `requirements.txt`。RPent、OpenPI 和 vLLM 沿用 [评测环境](../eval/README.md)。先用 `--dry-run` 核对训练和验证清单。要启动训练时提供 SFT 环境的 Python 路径。

```bash
"$rpent_python" -m simplevla.sft.run \
  --data "$data_root/simplevla-sft/train.jsonl" \
  --out "$data_root/simplevla-sft/qwen35-4b-v1" --epochs 3 --dry-run

"$rpent_python" -m simplevla.sft.run \
  --data "$data_root/simplevla-sft/train.jsonl" \
  --out "$data_root/simplevla-sft/qwen35-4b-v1" --epochs 3 \
  --train-python /path/to/sft-env/bin/python
```

训练默认使用 6 张 3090、BF16、ZeRO-3 和梯度检查点。每卡 micro-batch 1、梯度累积 3，全局有效 batch 为 18。学习率、预热比例与长度上限在 [配置文件](configs/qwen35_4b.json) 中。每个训练进程在完整 epoch 边界保存权重、优化器、随机数和调度器状态后退出。下一轮从前一 checkpoint 恢复，继续全程的学习率调度。恢复时沿用相同命令与运行目录。

新运行的权重及优化器状态统一保存在 `$DUALSYS_CKPT_ROOT/sft/<运行名>-<路径哈希>/`，默认根目录是 `~/ju/ckpt/`。`--out` 保存训练日志、评测轨迹和 checkpoint 指针；`sft_run.json` 中的 `checkpoint_dir` 记录实际权重目录，空间检查针对该目录所在的文件系统。现有模型路径保持不变。

每轮训练退出后才启动验证服务。默认 GPU 0 运行 4B 的 vLLM 单卡副本，GPU 4 跑 SAM3，GPU 5 跑官方 π0.5。**16 个并行环境**分布在 GPU 1–3 渲染，可用 `--eval-parallel` 调整。16 是参考本机 harness 压测选出的启动值，4B 完整回合吞吐需要在第一个 epoch 的评测中实测。确认同一组 GPU 上的其他评测结束后再启动训练。

[固定验证清单](data/libero160.tsv)包含 Spatial、Object、Goal、LIBERO-10 各 10 个任务，每任务取 init 3、40、41、42，共 **160 个 cell**。训练入口检查验证集的状态哈希，并检查训练数据中是否有重叠。验证按 `success_at_stop` 判分，160 个有效结果齐备后继续下一轮。服务器日志、逐 episode 结果和汇总保存在 `libero-epoch-NNN/` 及相邻的 `serve-*/` 目录。总览在 `epochs.json`，最高验证成功率的 checkpoint 在 `best_checkpoint.json`。

如果候选轨迹覆盖默认验证清单的初始状态，可用 `simplevla.eval.prepare_eval_data --benchmark libero --init-ids 40-43 --out /path/to/libero160.tsv` 生成另一份 160-cell 清单。导出和启动训练时都用 `--validation` 指向同一份清单。

## 1128：harness v3 候选采集与旧数据整理

在工作区根目录运行，沿用 RPent 环境；`--plan-only` 只生成固定配额和初始状态清单。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/rpent" \
  /mnt/disk3/cs25-chenjy/miniconda3/envs/rpent/bin/python \
  -m simplevla.sft.collect_1128 \
  --out /mnt/disk1/cs25-chenjy/data/1128_harness_v3_sft_800
```

流程依次执行 501 条旧数据客观反馈回填、32 条试跑、工程验收、2,000 条采集和候选清单生成。采集使用 Qwen3.8-27B、官方 π0.5、16 环境、20 turn / 400 控制步 / 600 秒上限，保存 H.264 MP4。32 条通过验收的试跑计入 2,000 条。130 个任务各至少 8 个状态，排除 init 40–43、验证状态和旧 501 个初始状态；LIBERO-90 任务级保留集参与采集，但不进入 SFT。

v3 用 `Action assessment` 判断上一轮指定 subtask，`Goal updates` 只更新最终完成条件，`Subtask` 指定下一工具目标。动作回执中的位移、夹爪和图像差异不是语义成功标签。四工具参数保持兼容；VLA 允许单动作和连续操作。在线与离线使用同一个反馈函数。`control_states.jsonl` 保存逐控制步状态，仅供离线分析。

`source_manifest.json` 和 `source_snapshot/` 固定运行代码；源码变化时拒绝续接同一采集版本。`smoke_gate.json` 检查反馈时序、图像、视频及协议错误率；通过工程验收不代表通过逐回合语义审核。

`legacy501/backfilled_turns.jsonl` 是待复核资料，**不能直接训练**。失败回合仍在后续历史中，原始动作和推理均保留。`candidate_episodes.jsonl`、`turn_review.jsonl` 和 `candidate_summary.json` 用于用户筛选。运行完成后状态为 `awaiting_user_selection`，不会自动开始改写或 SFT；后续需视觉核验、按时间重建推理/目标记录/历史，再导出冻结训练集。


## LIBERO-PRO：160 个任务的成功配额采集

**6×3090 从零采集及 Codex 交接见 [独立 README](../../docs/collection_pro1600/README.md)**。下方为原 A800 配置；原任务已取消，目标机需要先适配硬编码路径、GPU 与 step30 等待条件。

`simplevla.sft.collect_pro` 使用 Qwen3.8-27B + 官方 `pi05_libero`、H1 协议，在 GPU 0–1 上运行 32 个环境。每个任务优先 seed 11–20，每个 seed 最多 4 次进程尝试（包含基础设施失败），最多收录 1 条；不足 10 条时依次补 seed 21–49。160 个任务的目标为 1,600 条，耗尽候选后如实记录缺口，不跨越 seed 上限或用重复成功补数。

任务覆盖 `{spatial,object,goal,10} × {swap,object,lan,task} × 10`。`pro_data` 使用校验过的原始任务发布构建独立 package 和冻结初始状态，不改已安装的评测环境。`init_id = seed = 原始状态的零基索引`，1–10 留给评测；与此前 Pro 800 评测实际使用的状态也按哈希隔离。场景指令读取 BDDL 的真实 language 字段，避免使用扰动前的文件名指令。初始化沿用冻结 PRO 评测的 5 tick settling。所有 LIBERO-10 扰动均使用 600 控制步，其余 400；统一 20 turn、600 秒。

采集器先等待指定训练的 step 30 评测完整结束、训练退出且 GPU 0–1 释放，再启动 teacher。启动前要求全部 160 个任务通过 CPU 物理环境与状态维度检查；服务启动后验证六图原生工具调用。训练/评测与采集不同时占用 GPU 0–1。

```bash
PYTHONPATH="$PWD:$PWD/rpent" PYTHONDONTWRITEBYTECODE=1   /data/gaosy0/ju/code/dualsys-storage/envs/rpent/bin/python -u   -m simplevla.sft.collect_pro   --bank /data/gaosy0/ju/code/dualsys-storage/data/libero-pro-160-split-20261208   --prior-run /data/gaosy0/ju/code/dualsys-storage/runs/qwen35-fa2-32x8-step6-to30-20261207   --out /data/gaosy0/ju/code/dualsys-storage/runs/qwen38-h1-pro1600-20261208
```

原命令可断点恢复。`journal.jsonl` 记录每次启动/结果，`accepted.jsonl` 是成功候选索引，`coverage.json` 提供逐任务 seed、配额及缺口，`status.json` 提供实时进度；原始成败轨迹、图像和视频都保留。候选必须 strict success、最终 stop、决策/工具参数与图像完整、无协议错误，且初始状态不是已成功；这些工程检查不等同于语义审核，候选保留 `semantic_review=pending`。不会自动启动 SFT。可用磁盘低于缓冲阈值或接近 300 GB 工作区限额时暂停新任务，保留断点。
