# Qwen3.5-0.8B 单卡 SFT

入口：`simplevla/sft/single_gpu.py`。使用完整模型和真实多模态监督数据，
同时记录 loss、梯度范数、更新耗时及训练显存。当前配置用于训练基础设施验收，
先重复覆盖最长输入、最长回答和最多视觉 token，再遍历固定随机顺序的数据。
这不是用于比较模型效果的正式训练顺序，也不自动启动机器人评测。

## 本机环境与数据

- Python：`/mnt/disk1/cs25-chenjy/.cache/sft-kernel-check-20261211/venv/bin/python`。
- 模型：`/mnt/disk1/cs25-chenjy/models/Qwen3.5-0.8B`。
- 数据：`/mnt/disk1/cs25-chenjy/data/dualsys-vla-sft554`。
- 数据来源：`Janechen525/dualsys-vla-sft554`，revision
  `059828da068cd7802e748ff453c02d697c25ed64`。
- 下载后运行数据包的 `materialize.py`，校验文件及图像并生成 `train.local.jsonl`。
  554 条轨迹、4,989 个监督回合、7,548 张图像。
- 直接执行入口文件；数据和 prompt 使用包内冻结源码，保留其 LIBERO-90
  旧 task holdout 例外，继续严格排除 LIBERO-160 验证初态。

当前环境中的 FA2 为 SM86/Qwen 所需功能的裁剪构建，适用范围见
[算子验收说明](../simplevla/sft/kernels/README.md)，不要直接用于其他模型。

## 配置与执行

默认 microbatch=1、累积=6、学习率 `1e-5`、AdamW weight decay=0.01、
gradient clipping=1.0，500 optimizer steps。FP32 参数、梯度及 Adam 状态，
BF16 autocast，梯度检查点，FA2/FLA/causal-conv1d；没有 CPU offload。
保留原 collator 的回答监督掩码与 `logits_to_keep` 优化，不截断答案。

```bash
cd /mnt/disk3/cs25-chenjy/agentic-vla/dualsys-vla
PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
  /mnt/disk1/cs25-chenjy/.cache/sft-kernel-check-20261211/venv/bin/python \
  simplevla/sft/single_gpu.py \
  --data-root /mnt/disk1/cs25-chenjy/data/dualsys-vla-sft554 \
  --model /mnt/disk1/cs25-chenjy/models/Qwen3.5-0.8B \
  --out /mnt/disk1/cs25-chenjy/data/runs/sft08_gpu4_20261212 \
  --gpu 4 --steps 500 --accumulation 6 \
  --checkpoint-dir ~/ju/ckpt/sft08_gpu4_20261212
```

`--index-only` 在 CPU 核验全部回合，不申请 GPU。实际编码的最长输入为
3,823 tokens、最长回答为 531 tokens；`cutoff=8192` 不代表验收了 8192-token 输入。
`--gpu` 使用物理编号，再通过 UUID 绑定。启动要求目标卡没有其他计算进程，
且空闲至少 23 GiB；脚本不会清理其他任务。

## 日志、显存与恢复

- `data_index.json`：全量真实编码长度、监督长度、输入文件哈希。
- `config.json`：参数量、算子路由、精度策略和首次真实参数更新检查。
- `steps.jsonl` / `status.json`：每次 optimizer step 的 loss、耗时及累计显存峰值。
- `nvml.jsonl`：200 ms 采样的进程显存及整卡使用量。
- `latest.pt`：每 100 步及正常停止时原子保存的模型、优化器、随机状态、数据游标。
  本机 `~/ju/ckpt` 指向 `/mnt/disk1/cs25-chenjy/ckpt`，不占 disk3。

`SIGTERM`/`SIGINT` 在当前 optimizer step 完成后保存并退出。使用相同输入和配置，
加 `--resume ~/ju/ckpt/sft08_gpu4_20261212/latest.pt` 恢复；`--steps` 是目标总步数。
这是本入口的训练恢复文件，不是可直接发布的 Hugging Face checkpoint。

默认 allocator 上限及实测目标均为 22 GiB。allocator 限额不涵盖 CUDA context
和第三方直接分配，NVML 采样也可能漏掉极短尖峰。必须同时查看 PyTorch
allocated/reserved 与 NVML 进程峰值，并在 Adam 状态已分配后重复最长样本。
结论仅适用于已测试的 batch、图像、长度和精度配置。

## 本机首次实测

北京时间 2026-12-12 00:21，GPU 4 已完成 30/500 个 optimizer steps。
压力样本至少执行两次，FP32 Adam 状态已分配，loss/梯度有限，首次参数更新检查通过。
PyTorch allocated 峰值 16.05 GiB、reserved 峰值 18.08 GiB；NVML 进程采样峰值
18.41 GiB、整卡峰值 18.72 GiB。第 4–30 步耗时中位数约 2.77 秒/step。
这是仍在运行中的初步结果，后续数值以实验目录的 `status.json` / `steps.jsonl` 为准。
