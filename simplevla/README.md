# SimpleVLA

当前 6×3090 接力任务：[LIBERO-PRO 1,600 条成功轨迹](../docs/collection_pro1600/README.md)。

- 当前 H1 使用 [`harness_v4/`](harness_v4/RUNNING.md) 框架：`--harness-version 4 --behavior-profile h1`，20 turn、短套件 400 / 长套件 600 step。
- 新服务器接力数据合成和 SFT，先读 [接力操作指南](../docs/data_sft_handoff.md) 和 [环境配置](../docs/environment/README.md)。下方单回合命令保留为旧入口参考。
- 当前 H1 两卡 RL 入口、pass@4 难度筛选及验证范围见 [两卡 GRPO](rl/README.md)。早期 8 卡设计见 [RL 接力说明](../docs/rl_handoff.md)。

- [`harness/`](harness) 包含四工具协议、规划器、仿真运行时和单回合脚本。
- [`eval/`](eval/README.md) 包含服务启动、LIBERO / LIBERO-PRO 清单、并行评测、汇总和并行度压测。
- [`sft/`](sft/README.md) 包含 Qwen3.5-4B 全参微调、轨迹导出和逐 epoch LIBERO 验证。
- `logs/` 保存 rollout、评测和服务产物。

## 单回合推理

从工作区根目录运行以下命令。使用已安装 RPent 的 Python 环境，复用其 RLinf、LIBERO、LIBERO-PRO 和 SAM3 依赖。

```bash
source /mnt/disk3/cs25-chenjy/miniconda3/etc/profile.d/conda.sh
conda activate rpent
export PYTHONPATH="$PWD/rpent${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
```

## 启动服务

在单独终端启动支持多候选的 SAM3 服务。

```bash
CUDA_VISIBLE_DEVICES=1 python -m simplevla.harness.sam_server \
  --checkpoint rpent/checkpoints/sam3/sam3.pt
```

默认 VLA 后端连接 `127.0.0.1:8221` 的 OpenPI server。以下命令在 OpenPI 源码目录执行，传入本地官方 `pi05_libero` checkpoint。

```bash
CUDA_VISIBLE_DEVICES=2 uv run scripts/serve_policy.py --port 8221 \
  policy:checkpoint --policy.config pi05_libero --policy.dir /path/to/pi05_libero
```

如需用工作区已有的 RPent 权重冒烟，在工作区根目录启动以下服务，运行 rollout 时加 `--vla-backend rpent`。结果的 `config.json` 会标明后端。

```bash
CUDA_VISIBLE_DEVICES=2 \
PI05_CHECKPOINT_PATH="$PWD/rpent/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT" \
python rpent/rpent/robots/components/pi05_vla_server.py \
  --embodiment libero --transport http --host 127.0.0.1 --port 8220
```

## 执行单回合

使用已登录的 Codex CLI，将模拟图像和短期历史发送给 GPT-6.2-Sol。

```bash
python -m simplevla.harness.rollout --planner codex --model gpt-6.2-sol \
  --benchmark libero --suite libero_spatial --task 0 --init-id 0 \
  --max-turns 6 --out /tmp/simplevla-sol-spatial-0
```

LIBERO-PRO 可用 `--benchmark libero-pro --suite libero_spatial_task`。资产优先使用已安装环境的目录，缺失时尝试工作区的 `code/LIBERO` 或 `LIBERO-PRO`。也可以通过 `--assets-dir` 指定。每个 rollout 使用自己的 LIBERO 配置，便于不同 benchmark 同时运行。

本地 vLLM 使用 `--planner chat --model qwen3.5-4b --planner-url http://127.0.0.1:8000/v1`。vLLM 服务需启用与模型匹配的工具调用解析器。

输出写入一个新目录。 `trajectory.jsonl` 记录规划器可见上下文、图像引用、动作参数和回执，`result.json` 保存私有环境判分与停止原因。有效 episode 无论成败都返回退出码 0，服务或环境故障返回 2。每个进程拥有一个仿真实例，可以共享 SAM3 和 VLA 服务。
