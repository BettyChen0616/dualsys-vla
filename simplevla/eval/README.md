# SimpleVLA 评测

评测分为官方 **π0.5 单策略**和 **Qwen3.8-27B + SimpleVLA harness**。两种策略复用 `harness/` 的仿真初始化、相机和控制步数预算。每个 cell 用独立进程运行，可跨 LIBERO 和 LIBERO-PRO 调度。目录组织参考 [SimpleVLN eval](../../code/SimpleVLN/eval/README.md)，任务清单、独立回合、基础设施重试和汇总参考 [CaPtain 的评测契约](https://github.com/waltstephen/CaPtain-Harness/blob/main/eval/run_jobs.py)。

## 服务

以下示例从工作区根目录执行，使用已有的 RPent、OpenPI 和 vLLM 环境。

```bash
base=/mnt/disk3/cs25-chenjy
rpent_python="$base/miniconda3/envs/rpent/bin/python"
pi_checkpoint="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"

"$rpent_python" -m simplevla.eval.serve --strategy harness \
  --openpi-root "$base/openpi-main" --pi-checkpoint "$pi_checkpoint" \
  --vllm-python "$base/miniconda3/envs/qwen35-vllm/bin/python" \
  --qwen-checkpoint /mnt/disk1/cs25-chenjy/models/Qwen3.8-27B \
  --qwen-gpus 0,1,2,3 --sam-gpu 4 --pi-gpus 5 \
  --flashinfer-py311-overlay --logs simplevla/logs/eval-services/full
```

该机的 `qwen35-vllm` 为 vLLM 0.28 / CUDA 12.9。上面的兼容选项处理本机 FlashInfer 的 `array.array[int]` 导入问题，仅在日志目录生成临时覆盖。使用兼容环境时可省略。调度器可直接使用已启动的服务，默认地址为 vLLM `:8000/v1`、SAM3 `:8114`、OpenPI `:8221`。

只跑 π0.5 时可用 `--strategy pi05` 跳过 vLLM 和 SAM3。传 `--pi-gpus 0,1,2,3,4,5` 可在 `8221–8226` 启动六个独立的 π0.5 副本，评测端传 `--openpi-ports 8221,8222,8223,8224,8225,8226 --render-gpus 0,1,2,3,4,5` 按 worker 分配。六副本布局需要独立实测，尤其是每卡同时承担渲染时的显存。

## 清单和批量执行

使用统一入口，通过 `--dataset` 和 `--policy` 选择评测组合。下面四个命令在上一节的服务就绪后执行，产物写入各自目录。

```bash
for dataset in libero libero-pro; do
  "$rpent_python" -m simplevla.eval.evaluate --dataset "$dataset" --policy pi05 \
    --parallel 16 --out "simplevla/logs/eval-runs/${dataset}-pi05"

  "$rpent_python" -m simplevla.eval.evaluate --dataset "$dataset" --policy harness \
    --model qwen3.8-27b --parallel 16 \
    --out "simplevla/logs/eval-runs/${dataset}-qwen38"
done
```

`--model` 选择 vLLM 已加载的服务模型名。启动服务时可通过 `--qwen-checkpoint` 和 `--model` 配置权重和模型名，通过 `--pi-checkpoint` 配置 π0.5 权重。评测的 `--planner-url`、`--openpi-port` 和 `--sam-url` 可指定其他端点。两种策略可以使用同一份冻结的 `--manifest tasks.tsv`，或者用 `--suite`、`--tasks`、`--init-ids`、`--seed` 生成清单。新增 `--dry-run` 可在模型服务启动前显示计划任务数。默认 PRO 会报告并省略不存在的 init，可用 `--strict-inits` 要求完整匹配。

### 单独准备任务清单

```bash
"$rpent_python" -m simplevla.eval.prepare_eval_data --benchmark libero \
  --init-ids 1,2 --out simplevla/logs/eval-lists/libero.tsv
"$rpent_python" -m simplevla.eval.prepare_eval_data --benchmark libero-pro \
  --init-ids 1,2 --skip-unavailable --out simplevla/logs/eval-lists/pro.tsv

manifest=simplevla/logs/eval-lists/libero.tsv
"$rpent_python" -m simplevla.eval.run_jobs "$manifest" --strategy pi05 \
  --parallel 4 --out simplevla/logs/eval-runs/libero-pi05
"$rpent_python" -m simplevla.eval.run_jobs "$manifest" --strategy harness \
  --parallel 16 --out simplevla/logs/eval-runs/libero-qwen38
```

- TSV 列为 `benchmark`、`suite`、`task_id`、`init_id`、`seed`，可附 `init_sha256`。生成器从实装 benchmark 读取初始状态并生成哈希，单回合加载时重新校验。默认 LIBERO 为四个 10-task 套件，PRO 为对应的 task/swap 切片。可重复传 `--suite`，或用 `--tasks` 与 `--init-ids` 缩小清单。PRO 有空的 pruned-init 任务，省略这些 cell 时生成器会逐项报告。
- 每个 cell 有独立尝试目录和 stdout 日志。相同配置续跑会复用已完成的有效结果。基础设施失败保留并重试，策略失败计入有效分母。清单、预算或服务配置变化时使用新的输出目录。
- π0.5 使用完整任务指令，每次只执行 5 步后重规划，原生谓词首次成立即终止，计 `native_success`。Harness 按显式 `stop()` 时的谓词计 `success_at_stop`。汇总同时给出 `ever_success`，用于对照曾达成目标的比例。两种策略默认均为 400 步上限，harness 另有 30 轮上限。OpenPI 服务的策略采样顺序会随并发调度改变，清单的 seed 固定环境初始化。

本机按默认初始状态 0–9 生成的清单为 LIBERO 400 个 cell、LIBERO-PRO 770 个可用 cell。PRO 省略的 30 个 cell 来自 `libero_spatial_task` 的任务 3、7，以及 `libero_10_task` 的任务 2。每个运行目录保存 `manifest.tsv` 和 `run.json`。可重新汇总已有产物，命令为 `python -m simplevla.eval.summarize <manifest> <run_dir>`。

### 保存视频和数据分析产物

`--record-video` 使用 RPent 环境的 `imageio-ffmpeg` 以仿真控制频率记录每步画面。每个尝试目录包含 H.264 编码的 `episode.mp4`、`trajectory.jsonl`、回合边界图像和 `result.json`。视频从初始化后的第 0 帧开始，正面在左、腕部在右。视频时间对应仿真步数。规划器请求与工具执行的墙钟耗时记录在 JSON 中。

`result.json` 记录 episode 时长、worker 总耗时、轮数、仿真步数、工具调用次数与耗时、协议错误、完成状态和第一次成功步。`summary.json` 汇总全体及每个套件的分布，包含均值、P50、P95、最大值及工具频数。`episodes.jsonl` 按 cell 汇集结果、初始状态哈希和轨迹相对路径，便于筛选成功轨迹。与 SFT 验证或测试拆分重合的 cell 应保留在评测目录，并在后续入库时排除。

## 采集预算与最终判断

`--max-steps 400 --long-max-steps 600` 将 LIBERO Spatial、Object、Goal 的控制步上限设为 400，LIBERO-10、LIBERO-90 设为 600。省略 `--long-max-steps` 时所有 suite 沿用 `--max-steps`。这些是采集预算；对比评测应统一各方法的预算，并区分不同配置的结果。

Harness 采集使用 `--external-limits`：控制步或常规 turn 耗尽且墙钟预算尚未耗尽时，追加最多一次普通 planner 决策。输入仍是图像、memory 和工具反馈，不包含“最后一次机会”、剩余预算或特殊停止指令。执行器接受 planner 自己选择的 `stop()`，并按环境成功状态计分；其他工具请求只记录、不执行，分别按 `step_limit` 或 `turn_limit` 截断。环境成功标签和末尾判断标记不传给 planner。

`--max-turns N` 限制常规决策；末尾只读判断单独计数，因此总 `turns` 最多为 N+1。结果记录 `termination_mode=ordinary_external_limits`、`normal_turns`、`terminal_decision_turns`、`terminal_decision_trigger` 和 `max_control_steps`。末尾判断不增加仿真步，不延长 `--episode-seconds`；未执行的工具请求不计入执行次数，也不作为动作监督。SFT 入库还需确认停止推理与可见完成证据一致，不能仅凭工具名和环境成功标签筛选。

旧 `--final-step-check` 保留用于复现历史配置，只覆盖控制步上限且包含特殊终止提示；不能与 `--external-limits` 同时启用。新旧版本应分组统计。

## 并行压测

以相同清单、步数和轮数预算比较各档。短预算测吞吐，正式成功率用完整预算另跑。服务刚启动时先做一次小样本预热。

```bash
"$rpent_python" -m simplevla.eval.sweep "$manifest" --strategy harness \
  --levels 1,2,4,8,12,16 --render-gpus 4,5 --retry-infra 0 \
  --max-turns 4 --max-steps 80 --out simplevla/logs/eval-runs/concurrency
```

`sweep.json` 汇总有效完成数、基础设施失败、每分钟完成数以及各卡采样显存峰值。每档保留逐套件结果、产物和运行配置。编号为 EGL 物理设备索引。单 OpenPI 副本的请求会排队，调大环境并发也应看整批吞吐变化。

### 本机 6×3090 短回合实测

使用同一份 16-cell 清单，包含 8 个 LIBERO-Spatial 和 8 个 LIBERO-PRO Spatial-Task cell。π0.5 用 20 步，harness 用 4 轮 / 80 步。各档 16/16 个有效结果，基础设施失败为 0。数字是每分钟完成的有效 cell，适用于短预算下的吞吐比较。

| 并行环境 | 官方 π0.5，单副本 | 27B harness，TP=4 |
| ---: | ---: | ---: |
| 1 | 5.81 | — |
| 4 | 20.11 | 6.74 |
| 8 | 33.39 | 10.17 |
| 12 | — | 10.22 |
| 16 | 42.92 | 13.02 |

16 并发时，27B 每卡采样峰值为 20,257 MiB，GPU 4（SAM3 + EGL）为 10,358 MiB，GPU 5（π0.5 + EGL）为 12,802 MiB。 [π0.5 压测产物](../logs/eval-benchmark.yALn2o/pi05/sweep.json) · [27B harness 压测产物](../logs/eval-benchmark.yALn2o/harness/sweep.json)

容量探测扩为 24 个 cell，在相同步数和轮数预算下 **24/24 有效、0 基础设施失败**，吞吐为 **13.46 cell/分钟**。三组显存采样峰值分别是 27B 每卡 20,295 MiB、GPU 4 为 12,503 MiB、GPU 5 为 14,947 MiB。24 并发证明了短回合容量，吞吐来自扩充后的清单。正式评测建议以 **16 并发**起跑，使用完整预算和相同清单比较 16/24 并发的吞吐、长尾与超时，再决定是否升到 24。 [24 并发产物](../logs/eval-benchmark.yALn2o/harness-stress-p24/summary.json)

## CaPtain LIBERO-Pro 800 与 SFT 完成后接续

`captain_pro.py` 导入 CaPtain-Harness 固定版本 `de38d6d` 的
`libero_pro_postask_800.tsv`，使用 CaPtain-artifacts 版本 `1d79c2d` 的冻结 `.npy`。
这与默认从本地 `pruned_init` 生成的 770-cell 清单不同：4 套件 × Pos/Task × 10 任务 × 10 起点，共 800 条。
名义 seed 1–10 中的 5 个无效起点按照官方预设规则替换为 17–19；清单保留实际 seed，
`contract.json` 同时记录原 seed、文件哈希、数组哈希、原始索引和官方任务指令。

```bash
"$rpent_python" -m simplevla.eval.captain_pro --reference-tsv "$captain_tsv" --out "$state_bank"
"$rpent_python" -m simplevla.eval.evaluate --dataset libero-pro \
  --manifest "$state_bank/manifest.tsv" --initial-state-bank "$state_bank" \
  --policy harness --model qwen3.5-4b-sft --parallel 16 --record-video --out "$result_dir"
"$rpent_python" -m simplevla.eval.after_sft --plan "$plan_json" --check
"$rpent_python" -u -m simplevla.eval.after_sft --plan "$plan_json"
```

冻结起点模式使用官方指令和 5 步保持夹爪状态的初始化；默认 rollout 的初始化不变。
本地 RLinf PRO 有三个 BDDL 括号错误（Spatial-Task 3/7、LIBERO-10-Task 2），
原解析器遇错会回退到无关任务。冻结模式仅对已知 SHA256 的三个文件生成临时语法修复副本，
保留物体、位置和目标谓词，并强制严格解析；原始资产不改写。
`--long-max-steps` 也覆盖 PRO 的 `libero_10_task`、`libero_10_swap`。
`success_rate` 是成功调用 stop 的严格成功率；`host_final_success_rate` 是最终环境状态成功率。
`ever_success` 仅作诊断，不能作为 host 成功率。基础设施错误单独列出，全部 800 条有效才标记完成。

`after_sft.py` 等待指定训练的所有 epoch、160-cell 验证、训练 supervisor 和锁释放，
然后读取最终 `best_checkpoint.json`，顺序加载模型，每个模型内部并行评测。
所有模型共用冻结清单；`profile_mode=native` 沿用各模型原验证配置，比较完整系统；
`unified_v3` 统一 v3、20 turn、400/600 步、600 秒。前者不能解释为固定 harness 的权重消融。
两者均保留 SimpleVLA 的工具和推理配置，属于相同测试起点与计分口径的比较，并非复现 CaPtain agent。

11 月 30 日 v1/v2/v3/v5 接续计划及状态见 [评测目录](../logs/libero_pro_best_800_1130/)。
每个模型保留 MP4、图像、轨迹 JSONL、逐 episode 指标及 `summary.json`；
根目录 `comparison.json` 同时汇总 800 条（8-cell）和去掉 LIBERO-10 的 600 条（6-cell）。
