# Harness V4

入口：`python -m simplevla.harness_v4.rollout`。**2026-12-02（北京时间）起，当前框架默认运行 H1 行为**：`--behavior-profile h1`。目录名和 `--harness-version 4` 表示代码框架，不代表继续使用 H4 的 planner 协议。

框架基于 X-Harness full_online 模式重构。原 H4 行为保留为 `--behavior-profile h4`；历史 H4 评测使用独立源码快照；当前 H1 4000 条采集也使用冻结快照。

## 代码与复用

- `protocol.py`：默认复用 H1 原英文 system 和四工具 schema；原 H4 的 JSON Decision 与 system 显式保留。
- `planner.py`：继承 X-Harness `OpenAIClient`；H1 使用原生 function call、temperature=0、thinking=false、最大 768 输出 token。H4 使用 JSON Decision、最大 1024 token。
- `agent.py`：由上游 `Rescue.take_over` / `run_full_online` 派生，复用 Rescue 事件记录；不执行 watchdog、代码生成或外部接管。
- `memory.py`：H1 使用 `previous_plan`、最近 3 个不同观测的双视图和最近 3 轮决策/精简回执；不要求 progress、goal_state，不启用 SAM/拒绝移动缓存。H4 保留原目标状态和缓存。
- `runtime.py`：共用 LIBERO/PRO 初始化、SAM3 几何与官方 OpenPI 输入适配；H1 调用原生 H1 移动/VLA 控制器，H4 使用上游 `PrimitiveRun`。
- `feedback.py`：统一物理回执，不含图像差异或环境成功谓词。
- `rollout.py`：参数、manifest、轨迹、私有审计、视频和结果。

上游固定为 `075a32b508b4c8877abf559e5288e91bf0e567c2`，来自 `code/x-as-policies`，遵循该目录的 Apache-2.0 [LICENSE](../../code/x-as-policies/LICENSE)。派生 Agent 标注了来源；每条轨迹 manifest 保存本地模块和所用上游模块的哈希。

## 默认 H1 执行约定

四工具仍为 `sam`、`move_to`、`vla`、`stop`。恢复 H1 原始英文提示：维护简短计划和当前子任务，从图像核验动作，不直接把多阶段完整任务交给 VLA。

`vla(instruction, duration_s)` 恢复 H1 的秒制参数，范围 0.25–10 秒。调用次数为 `ceil(duration_s × control_hz / 5)`，每次执行 5 步；环境预算可以截断最后一组。例如 20 Hz 下，0.6 秒请求执行 15 步。统一回执同时保存请求秒数、换算步数和实际步数。H4 profile 仍使用整数 `step`，两种 schema 不混用。

SAM 和 move_to 仍共用桌面对齐的米制坐标。H1 SAM 保留 `box_xyxy`；同一有效坐标可以用于多个 waypoint。H1 move_to 使用逐轴 `clip(error / 0.05, -0.5, 0.5)`、零旋转增量，保持移动前的夹爪命令，到位后才执行最多 8 步开/合。水平上限 0.30 m、到位容差 0.012 m、移动最多 80 步；连续 20 步没有至少 1 mm 改善时停止。

H1 当前默认 **20 turn、短任务 400 step、长任务 600 step、600 秒墙钟上限**，不额外增加末尾决策。长套件为 LIBERO-10、LIBERO-90，以及 PRO 的 `libero_10_task` / `libero_10_swap`。直接 rollout 和批量评测入口的默认预算一致；历史 H1 的 30 turn / 全部 400 step 不再是当前默认值。可显式指定 `--external-limits` 或其他预算，但应作为不同实验记录。H4 profile 保留普通末尾决策。

两个 profile 都以 `success_at_stop` 为主指标，首次环境成功不自动结束。统一回执用于日志和审计，H1 下一轮上下文仅接收原 H1 的精简反馈，不增加物理回执字段或环境成功真值。

## 运行

从工作区根目录执行，服务沿用 `simplevla.eval.serve`。使用冻结的 v5 验证清单；仓库早期 `sft/data/libero160.tsv` 含 init 3，不能替代当前 40–43 的清单。

```bash
python -m simplevla.eval.evaluate \
  --dataset libero \
  --manifest releases/v5/libero160.tsv \
  --policy harness --harness-version 4 --behavior-profile h1 --model qwen3.8-27b \
  --parallel 16 --render-gpus 4,5 \
  --max-turns 20 --max-steps 400 --long-max-steps 600 --record-video \
  --out "$DUALSYS_STORE/data/h1-current-framework-eval160"
```

以上是可执行命令示例，不表示已经启动新一轮 160 评测。复现旧 H4 时显式改为 `--behavior-profile h4 --max-turns 20 --max-steps 400 --long-max-steps 600 --external-limits`，并使用新的输出目录。

每个 episode 保存 `manifest.json`、`config.json`、`system.txt`、H1 的 `tools.json`、`trajectory.jsonl`、`audit.jsonl`、`control_states.jsonl`、`frames/`、视频和结果。总目录保存 `manifest.tsv`、`run.json`、`summary.json`、`episodes.jsonl`。配置记录框架版本、行为 profile、协议版本和源码哈希，禁止不同 profile 在同一评测目录续跑。

H1 轨迹的 `decision`、`raw_arguments`、`arguments`、context 和图像字段兼容已有 `sft.prepare_data.samples()`。`protocol.training_messages()` 也保留 H1 的 assistant 文本和原生工具调用结构，使用 Qwen processor 时须传入 `tools=tool_schemas(1)`。本次没有启动 SFT 或重写旧训练数据。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  simplevla/harness_v4/tests simplevla/eval/test_contract.py \
  simplevla/eval/test_after_sft.py simplevla/sft/test_run.py
```

本次发布 50 项测试通过，覆盖 H1 新旧循环的上下文/控制动作/计分一致性、原生工具调用、限额停止、到位后夹爪、不同 profile 的续跑隔离，以及 SFT 逐 epoch 验证参数传递。真实 H1 轨迹可导出为协议 1 的训练行，并通过框架 4 / H1 的 SFT dry-run。目标服务器仍需独立验证实际环境和 GPU 配置。
