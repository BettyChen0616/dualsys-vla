# roilab201：PRO1600 本机采集

2026-12-08 21:20（北京时间）：本机适配和首批 16 条验收完成，已启动后台正式采集。
验收详情在 `runs/pro1600_20261208/validation/pilot-acceptance.json`。

本次使用 6×RTX 3090 服务器中的 GPU 0–4，GPU 5 保持空闲。时间均为北京时间。
配置见 [roilab201.json](roilab201.json)。权重复用已有路径，不移动历史权重。

| GPU | 模型 | EGL 环境数 |
| --- | --- | ---: |
| 0–3 | Qwen3.8-27B，TP=4，每卡 vLLM 预留比例 0.82 | 每卡 2 |
| 4 | SAM3 + 官方 OpenPI π0.5 LIBERO | 8 |
| 5 | 无本次任务 | 0 |

共 16 个环境、vLLM `max_num_seqs=16`，8,192 token 上下文、最多六张图。
关闭 thinking，temperature=0，H1 native tool calls。20 turn；三个短套件的所有扰动
400 控制步，LIBERO-10 的所有扰动 600 控制步；单条 600 秒，进程硬超时 690 秒。

## 数据和复用组件

所有新产物位于 `/mnt/disk1/cs25-chenjy/data/runs/pro1600_20261208/`。
仓库内 `runs/pro1600_20261208` 为软链接。`bank/` 保存固定 PRO 场景和状态；
`validation/` 保存模型哈希、CPU 物理检查、相机检查和显存采样；
`collection/` 保存本次独立采集，不继承 A800 的历史采集记录。

`rpent`、`code/x-as-policies`、`openpi`、`LIBERO-PRO` 链接到本机已有安装。
RPent 和 X-Harness 的 commit 与交接版本一致。EGL 使用本机 NVIDIA 535.274.02
驱动，不复制 A800 的驱动库。采集使用冻结的本地源码和 X-Harness 快照。

## 验收与启动

在仓库根目录执行，先设置：

```bash
export PYTHONPATH="$PWD:$PWD/rpent"
export PYTHONDONTWRITEBYTECODE=1
RPENT_PY=/mnt/disk3/cs25-chenjy/miniconda3/envs/rpent/bin/python
PRO_RUN=/mnt/disk1/cs25-chenjy/data/runs/pro1600_20261208
```

源文件逐个匹配 `libero-pro-source.sha256`；模型逐个流式计算 SHA256，
匹配 `qwen38-27b.json`。已有验证报告不代表新模型文件可省略首次校验。

```bash
"$RPENT_PY" -m simplevla.sft.pro_data --bank "$PRO_RUN/bank" \
  --exclusion-manifest docs/collection_pro1600/captain-pro800-state-hashes.json
"$RPENT_PY" -m simplevla.sft.pro_physics_check --bank "$PRO_RUN/bank"
"$RPENT_PY" -m unittest simplevla.sft.test_collect_pro -v
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0,1,2,3,4 MUJOCO_EGL_DEVICE_ID=4 \
  "$RPENT_PY" -m simplevla.sft.pro_smoke --bank "$PRO_RUN/bank" \
  --out "$PRO_RUN/validation/runtime-smoke"
"$RPENT_PY" -u -m simplevla.sft.collect_pro \
  --out "$PRO_RUN/collection" --bank "$PRO_RUN/bank" \
  --host-config docs/collection_pro1600/roilab201.json --pilot-attempts 16
```

启动器先确认目标卡空闲，再启动三个模型服务，验证六图 function call，以及真实
SAM front/wrist、move_to、VLA、stop 和视频写入。16 条试采使用相同 journal。
通过容量、轨迹及视频检查后，去掉 `--pilot-attempts 16` 启动后台正式采集。
续跑读取 `plan.json` 和 `journal.jsonl`；不能清空账本或修改冻结的采集语义。

## 查看进展

- `collection/status.json`：完成/接受数、并行数、时间和运行阶段。
- `collection/coverage.json`：各任务成功数量、seed、是否候选耗尽。
- `collection/journal.jsonl`：每个真实尝试及失败记录，包含渲染 GPU。
- `collection/accepted.jsonl`：严格成功且产物合格的候选，语义审核仍为 pending。
- `collection/rollout/`：成功和失败轨迹、front/wrist 帧、MP4、结果与原始日志。

目标是 160 个任务各 10 个不同初始状态的成功样本，合计 1,600 条。
先使用 seed 11–20，再用 21–49；每 seed 最多四次，包含基础设施失败。
排除 seed 1–10 和历史 CaPtain PRO800 状态重叠；预期可采集 6,235 个状态。
硬盘预算为本次目录 300 GB，磁盘保留至少 10 GiB，另留 2 GiB 给在途写入。
候选用尽会明确报告缺口，不以重复成功填满配额。

## 本次验收实测

固定模型全部文件和 PRO 320 个源文件哈希通过，160/160 CPU 物理检查通过，
10 项回归测试通过。六图原生工具调用、SAM 双视角、move_to、π0.5 和 stop 通过。
固定源版本在本机严格解析通过，未触发额外标点修补或解析失败任务替换。

首批覆盖 16 个 suite 的 task 0 / seed 11，16/16 为有效环境尝试，但严格成功
为 0/16；出现两次 planner 工具参数错误，保留并继续按质量规则排除。
这批用于运行验收，不是全部 160 个任务的成功率估计。
平均 worker 耗时 264.6 秒，最长 356.1 秒；单次 planner 平均 14.7 秒，
P95 26.3 秒，最长 54.6 秒。没有基础设施失败、OOM 或墙钟超时。
16 个 MP4 均为 H.264/yuv420p。显存采样峰值 GPU 0–4 分别为
20,315 / 20,631 / 20,428 / 20,466 / 19,063 MiB，GPU 5 保持 5 MiB 空闲基线。

正式采集从 `collection/source_snapshot/` 启动并读取同一 journal。
启动命令和 PID 保存在 `collection-process.json`，主日志为 `collection.log`。
