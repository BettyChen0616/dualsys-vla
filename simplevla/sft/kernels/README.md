# Qwen3.5 小显存算子验收

用于验证 FLA/Gated DeltaNet、causal-conv1d、FlashAttention-2 的前向、反向和实际路由。
不加载完整模型，不运行 SFT、机器人环境或评测服务。随机张量沿用 Qwen3.5-0.8B 的维度：

| 算子 | 维度 |
| --- | --- |
| FA2 | 8 个 query heads、2 个 KV heads、head_dim=256，causal，无 dropout |
| FA2 视觉路径 | 12 heads、head_dim=64，非 causal，变长图像 token 边界 |
| GDN | 16 heads，key/value head_dim=128，Q/K 归一化 |
| 卷积 | 6144 channels、kernel=4、SiLU，使用 Qwen 投影后的 strided 布局 |

## 环境

`prepare.py` 创建独立 venv，**只读继承**指定 Python 环境的 Torch/Transformers，新增依赖仅安装到 venv。
这是验收 overlay，不是可脱离基础环境迁移的完整训练环境。基础环境需保持版本不变。

构建使用仓库锁定并校验 SHA256 的 CUDA 12.9 组件；不修改 `/usr/local/cuda`。
FLA/fla-core=0.6.1、causal-conv1d=1.7.0、FA2=2.8.3.post2。
FA2 和 causal-conv1d 构建目标均收窄为 SM86，算子数学实现不变；构建记录保存 source/setup 哈希。
默认仅两个构建 worker，编译时 GPU 不可见。

```bash
python simplevla/sft/kernels/prepare.py \
  --root /mnt/disk1/cs25-chenjy/.cache/sft-kernel-check-20261211 \
  --base-python /mnt/disk3/cs25-chenjy/miniconda3/envs/qwen35-vllm/bin/python \
  --uv /mnt/disk3/cs25-chenjy/miniconda3/bin/uv --jobs 2 --qwen-only-fa2
```

本次 FA2 使用上游 `FLASHATTENTION_DISABLE_{DROPOUT,ALIBI,LOCAL,SOFTCAP,UNEVEN_K}` 编译开关，
减少首次构建时间。Qwen3.5-0.8B 本次所测的 causal/GQA、head_dim=256、dropout=0 路径保留。
这些开关同时传给 C++ 和 CUDA，其他功能请求由上游 API 检查拒绝；不能将此构建用于需要上述功能的模型。
要构建完整功能版本，选择新目录并省略 `--qwen-only-fa2`。

## 验收

在仓库根目录执行，`--gpu` 是 nvidia-smi 的物理卡编号，子进程按 UUID 绑定。

```bash
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  /mnt/disk1/cs25-chenjy/.cache/sft-kernel-check-20261211/venv/bin/python \
  simplevla/sft/kernels/verify.py --gpu 4 \
  --out /mnt/disk1/cs25-chenjy/data/runs/sft_kernel_check_20261211/check
```

- 每个算子独立子进程，开始前要求至少 4096MiB 空闲；完成后进程退出释放资源。
- PyTorch allocator 上限 1536MiB；监控本进程 NVML 显存，超过 2304MiB 或整卡余量低于 1536MiB 时停止本验收进程。
- allocator 限额不涵盖 CUDA context/第三方直接分配，轮询保护也不是硬件隔离；共卡测试仍可能短暂竞争算力。
- 使用相同 BF16 量化输入，对照 FP32 参考计算输出与全部输入梯度；固定阈值为相对 L2 误差 < 0.025，且全部数值有限。
- 长度 65/129 检查非整块边界；FA2 另测变长文本和视觉序列的前向、反向。
  256/1024 测前向＋反向，预热后报告 7 次 CUDA event 计时的中位数。
- FA2 同时对比默认 SDPA 和 math SDPA。不能只对比慢参考实现来声称优于默认 SDPA。
- `--graph-timing` 额外支持 CUDA Graph 回放计时，每个采样点回放 10 次以降低 Python 调度噪声。
  这是算子微基准，不代表完整训练支持 CUDA Graph，仍受共卡竞争影响。
- `monitor.json` 保存进程显存采样峰值、整卡余量和退出状态；各算子 JSON 保存误差、耗时与依赖版本。

结果仅适用于这些张量、版本和设备；共卡计时不是完整 SFT 提速结论。
正式训练之前仍需真实多模态输入、完整模型、优化器和 checkpoint 恢复验收。
