# SFT756 双模型实验

北京时间 2026-12-12 启动。两组均从原始 Qwen3.5 模型开始全参数训练，
使用同一份冻结数据；不继承之前 sft554 显存测试的模型权重。

## 数据

`/mnt/disk1/cs25-chenjy/data/006_sft_v6_756/`

- 756 条严格成功轨迹，7,130 个监督回合：Qwen27 741 条、GPT 15 条。
- Spatial/Object/Goal/Long 分别 301/193/210/52 条。
- 3 条重复初态保留首个入选来源；所有监督决策、上下文和工具参数保持原样。
- H1 协议，framework 4；`vla` 使用 `duration_s`。
- 10,873 张按内容去重的图像复制进数据集；源文件 SHA256、去重记录、结构审计均保留。
- 与固定 LIBERO-160、PRO seed1–10、历史 Captain PRO800 的状态哈希交集为零。
- 两个 processor 分别完成全量编码检查：最长输入 3,297 tokens、最长回答 339 tokens。
- 结构与环境成功检查不等于新增人工视觉语义审核。

## 训练与评测

实验根目录：`/mnt/disk1/cs25-chenjy/data/runs/sft756_20261212/`。

| 项目 | qwen35-2b | qwen35-08b |
| --- | --- | --- |
| GPU | 0,1,2,3 | 4 |
| Epoch | 20 | 20 |
| Microbatch / 累积 | 每卡 1 / 2 | 1 / 8 |
| 有效 batch | 8 | 8 |
| 参数与优化器 | BF16 + DeepSpeed ZeRO-2/FP32 master | FP32 参数及 AdamW，BF16 autocast |
| 评测 | 每 epoch LIBERO-160 | 本轮不自动评测 |

统一使用 AdamW、lr=1e-5、weight decay=0.01、梯度裁剪1.0、20 epoch cosine、
5% warmup、seed42、梯度检查点、FA2/FLA/causal-conv1d。每轮正常打乱数据；
前置训练预检使用最长样本，预检权重不会作为正式训练起点。

2B 评测：Qwen TP2 在 GPU0–1，16 环境在 GPU2，SAM + 官方 `pi05_libero` 在 GPU3。
H1 / 20 turn / 短任务400步、Long600步 / 600秒墙钟；使用固定160初态。
LIBERO-PRO800 延后，不加入每轮评测。GPU5不在任何本次任务的设备清单内。
初次链路预检仅16 cells、每条3turn，其结果不并入正式160评测。

## 权重、恢复与接续

所有权重实际位于 `/mnt/disk1/cs25-chenjy/ckpt/sft756_20261212/`；
`~/ju/ckpt` 是该 disk1 checkpoint 根目录的入口。
主实验保留全部20轮 Hugging Face 模型，优化器仅保留最新可恢复状态。
每组 `settings.json` 固定参数；`metrics.jsonl`、`epochs.json`、`status.json`
和 `worker-rank-*.json` 保存进度、loss、每轮结果和显存统计。
2B 的 `best_checkpoint.json` 按已完成 LIBERO-160 成功率选择权重。

两组主实验完成后自动启动独立长程 SFT：

- GPU4：从本组第20轮模型开始，再训练100epoch，lr=2e-6、seed47。
- GPU0–3：每卡从原始0.8B各自训练100epoch，lr=2e-6，seed43–46。
- 长程训练仍使用全部756条数据，目录 `qwen35-08b-long-gpuN`；各保留最近两轮模型和最新优化器。
- 主实验失败不会伪装成完成并进入接续；失败原因写入 `status.json`。

为 RL 让出资源时，可在实验根目录创建 `STOP`，停止全部本次主实验与接续任务；
也可在 `qwen35-2b/` 或 `qwen35-08b/` 下创建 `STOP`，只停止该组及其接续任务。
训练会在 optimizer step 边界保存后退出；评测会清理本次拥有的环境与工具服务。
移除相应 STOP 文件后，用原 settings 重新运行 `simplevla.sft.night_pipeline`
即可根据 epoch 标记、暂停 checkpoint 和已有评测结果续跑。

源码位于实验根目录 `source_snapshot/`，指纹见 `source_manifest.json`。
从该快照运行，避免后续工作区修改影响夜间实验。独立 Python overlay 为
`/mnt/disk1/cs25-chenjy/.cache/nightly-sft-20261212/bin/python`，只读继承已验证的
CUDA算子和已有SFT依赖，不修改采集或同学实验的环境。
