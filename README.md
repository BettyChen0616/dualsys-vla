# DualSys-VLA

DualSys-VLA 使用视觉语言规划器调用冻结的机器人策略，通过图像、工具反馈和短期记忆完成操作与恢复。仓库名为 `dualsys-vla`，Python 包名保留 `simplevla`。

**当前新服务器接力：[LIBERO-PRO 1,600 条成功轨迹 / 6×3090](docs/collection_pro1600/README.md)。** 目标机 Codex 按独立 README 完成机器适配，从零开始采集。通用依赖见 [环境 README](docs/environment/README.md)；此前 LIBERO 数据合成与 SFT 工作另见 [历史数据/SFT 指南](docs/data_sft_handoff.md)。

## 2026-12-08：6×3090 数据采集交接

**当前任务请先读 [LIBERO-PRO 1,600 条成功轨迹独立 README](docs/collection_pro1600/README.md)。** 原 A800 采集已取消；在另一台 6×3090 从零采集，使用 Qwen3.8-27B + 官方 π0.5、H1、160 个任务，每任务 10 个成功 seed。目标机 Codex 按该文档完成路径/GPU/启动条件适配和验收；当前源码保留 A800 运行方式，不能直接当成六卡入口运行。

本次也同步当前 [两卡 RL](simplevla/rl/README.md) 和 [verl/四卡 RL 与续训](simplevla/rl_verl/README.md) 源码。下文的 4000 条 LIBERO 任务及旧接力描述保留历史背景，不是当前 PRO1600 任务。

## 当前版本：H1 行为，新代码框架

- 入口：`simplevla/harness_v4/`，显式使用 `--harness-version 4 --behavior-profile h1`。**框架版本 4 不等于 H4 策略协议。**
- Teacher：Qwen3.8-27B，temperature=0、thinking 关闭；SFT 底座：**原始 Qwen3.5-4B，全参数训练**。
- 冻结 VLA：官方 OpenPI `pi05_libero`。工具仍为 `sam`、`move_to`、`vla(instruction, duration_s)`、`stop`；H1 使用秒制参数，H4 profile 才使用 `step`。
- Memory：最新计划、最近 3 轮决策/精简回执、最多 3 组 front/wrist 图像。当前发布没有实施输入删节。
- 默认预算：20 turn；Spatial/Object/Goal 400 step；LIBERO-10/90 600 step；600 秒墙钟上限。H1 到限额直接截断，不额外追加末尾决策。
- 主指标：`success_at_stop`；`ever_success` 单独记录，环境成功标签不进入 planner 输入。

代码组织：

```text
simplevla/
  harness/        H1–H3 协议和共享执行器
  harness_v4/     X-Harness full_online 框架；当前默认 H1，兼容旧 H4
  eval/           模型服务、固定清单、并行环境、视频与汇总
  sft/            轨迹导出、Qwen3.5-4B 全参训练、逐 epoch 评测
releases/
  v5/             历史 SFT 最佳模型的元数据和固定验证清单
```

## 当前 4000 条采集数据

roilab201 本批计划覆盖 LIBERO 130 个任务，每任务 30–31 个不同初始状态，共 4000 条尝试：Spatial/Object/Goal/LIBERO-10 各 310 条，LIBERO-90 为 2760 条。排除评测 init 40–43，保留全部成败结果；4000 条尝试不等于 4000 条 SFT 成功样本。

每条保存原始教师决策、当轮可见上下文/双视角图像、工具参数与回执、视频、停止结果和统计。基础导出仅接收在成功状态下正确 stop 的完整轨迹，并按状态哈希去重、排除验证和任务级测试保留集。细节见 [本批数据说明](docs/data_sft_handoff.md)。

本机已使用 8 个环境，Qwen27 放 GPU 1–4，SAM/π0.5/EGL 共用 GPU 5。A800 使用自己的采集清单、GPU 分工和输出目录；本批原始清单、状态哈希、轨迹与指标没有随本次代码更新上传 GitHub。

## 在新服务器运行

完成环境变量和模型服务配置后，将 `A800_MANIFEST` 指向目标机独立清单，`A800_COLLECTION` 指向新输出目录，从仓库根目录执行：

```bash
"$RPENT_PY" -m simplevla.eval.evaluate \
  --dataset libero --manifest "$A800_MANIFEST" \
  --policy harness --harness-version 4 --behavior-profile h1 --model qwen3.8-27b \
  --parallel 8 --render-gpus 5 \
  --max-turns 20 --max-steps 400 --long-max-steps 600 \
  --episode-seconds 600 --record-video \
  --out "$A800_COLLECTION/rollout"
```

同一输出目录下，已存在的有效结果（成功或失败）自动跳过；基础设施错误单列重试。保留 `manifest.tsv`、`run.json`、逐 episode 的轨迹/图像/视频/统计，汇总为 `summary.json` 和 `episodes.jsonl`。

SFT 从 A800 自己采集的成功轨迹导出 JSONL，生成目标机的绝对图像路径。使用 `--harness-version 4 --behavior-profile h1`，**10 epochs，每个 epoch 结束评测同一 160 个 init 40–43 cell**。完整命令、数据筛选与恢复规则见 [SFT 接力指南](docs/data_sft_handoff.md#5-成功轨迹到-sft-数据)。

## 历史 v5 模型

[Janechen525/dualsys-vla](https://huggingface.co/Janechen525/dualsys-vla) 保存 v5 最佳 Qwen3.5-4B SFT 权重，固定 revision：`3a0fad3b3449fc7de7f7e34c973c454fef4388da`。历史 v5 使用 H3 与普通末尾判断机会，复现时显式用 `--harness-version 3 --external-limits`；不能把它和本轮 H1 混用。此前已经发布的模型元数据和验证清单仍保留在 `releases/v5/`，本次没有更新 HF 权重。

## 验证与参考

```bash
PYTHONDONTWRITEBYTECODE=1 "$RPENT_PY" -m pytest -q -p no:cacheprovider \
  simplevla/harness_v4/tests simplevla/eval/test_contract.py \
  simplevla/eval/test_after_sft.py simplevla/sft/test_run.py
```

- [H1 执行与工具约定](simplevla/harness_v4/RUNNING.md)
- [并行评测与 CaPtain 契约](simplevla/eval/README.md)
- [SFT 数据与训练](simplevla/sft/README.md)

本次仅同步源码、训练所需配置和文档；模型权重、训练图像、视频和运行日志单独存储。外部组件遵循各自许可；X-Harness 派生代码标注来源并遵循上游 Apache-2.0。
