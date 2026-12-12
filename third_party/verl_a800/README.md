# A800 已运行版本的完整 verl 交接

本包补齐之前 GitHub `dualsys-vla` 交接遗漏的 sibling 仓库改动。

- 本机源目录：`/data/gaosy0/ju/code/verl-simplevla`。
- 固定基线：`60c9749c82cedacf968ba28acdef2f4ba023e5e7`。
- 该 SHA 来自本地 VLN fork，单独 checkout 此 SHA 不包含 A800 的工作区修改。
- `verl-a800.patch` 包含 12 个文件的全部工作区差异；其 SHA256 与已完成 A800 step6→30 实验记录完全一致。
- `verl-a800-source.tar.gz` 是完整源码快照，包含基线和全部工作区内容，不含 `.git`、缓存、依赖环境或权重；包括源码中的相对符号链接。
- `manifest.json` 给出逐文件 SHA256、模式、源目录、未跟踪文件清单和验收来源。
- 本机 verl 未跟踪源码为 0；没有被 ignore 遗漏的 `.py/.sh/.yaml/.toml/.json` 源码。
- `dualsys-vla` 另有 11 个未跟踪 `queued/` 文件和 1 个 evaluation 修改，本交接分支已以正常源码文件提交，名单与哈希也在 manifest 中。

## 在 3090 端接入

先 fetch 此交接分支到独立目录，保留 3090 的现有改动和 SFT 快照。以下只处理源码，不启动任何训练或队列。

已有干净的固定基线时：

```bash
HANDOFF=/path/to/dualsys-vla-handoff/third_party/verl_a800
VERL_TARGET=/path/to/clean/verl-simplevla
git -C "$VERL_TARGET" rev-parse HEAD
# 应为 60c9749c82cedacf968ba28acdef2f4ba023e5e7
git -C "$VERL_TARGET" apply --check "$HANDOFF/verl-a800.patch"
git -C "$VERL_TARGET" apply "$HANDOFF/verl-a800.patch"
python "$HANDOFF/verify.py" --root "$VERL_TARGET"
```

如果目标 checkout 已有 3090 修改（尤其是 `llm_server.py` 的取消修复），在基线的独立 worktree 应用 A800 patch，再逐文件合并到 3090 分支。不要覆盖整个现用 checkout，也不要使用 `reset --hard`。两边已有同类取消修复时，核对语义后保留一份，避免重复套补丁。

缺少基线的机器也可以解包查看完整源码：

```bash
mkdir -p /path/to/isolated-a800-source
tar -xzf "$HANDOFF/verl-a800-source.tar.gz" -C /path/to/isolated-a800-source
python "$HANDOFF/verify.py" --root /path/to/isolated-a800-source/verl-simplevla
```

快照不含 Git 历史；本机旧 preflight 仍要求基线 HEAD 和工作区 diff，因此原封不动运行旧入口时应使用基线 + patch 的方式。3090 适配后的验收应绑定自己的代码内容、GPU、模型和 micro-batch 配置，不能复制 A800 的通过标志。

`verify.py` 要求 A800 文件内容一致；合入 3090 专属修改后出现预期差异时，应记录新的源码清单并在目标机验收，而非将修改覆盖回 A800 版本。

## 缺失改动的职责

| 文件/部分 | A800 改动 |
|---|---|
| `trainer/main_ppo.py` | 可注入 trainer class |
| `trainer/ppo/ray_trainer.py` | `_merge_rollout_batch`、`_after_rollout`、`_stage_step_metrics`、logger 注入；epoch 边界 sampler 恢复；entropy 是否建图 |
| `models/transformers/qwen3_5.py` | 可微 FP32 LM head 路径 |
| `workers/engine/fsdp/transformer_impl.py` | FP32 温度缩放；仅作指标的 entropy 使用 no-grad 分块计算 |
| `workers/utils/losses.py` | entropy coefficient=0 时不连接 entropy loss 图 |
| `utils/tokenizer.py` | Qwen3.5 processor / 多模态位置构造选对模型类 |
| `utils/checkpoint/fsdp_checkpoint_manager.py` | 可恢复分片压缩读写、从 live FSDP state 导出 BF16 HF 权重 |
| `workers/rollout/llm_server.py` | 请求取消传播到 Ray actor 与 vLLM abort，并等待确认 |
| `workers/rollout/vllm_rollout/{utils,vllm_async_server}.py` | BF16 dense 路径延迟导入 FP8 API，保留 finish_reason |
| `utils/attention_utils.py`、`setup.py` | padding helper 导入兼容和 NumPy 约束 |

路径均相对 `verl/`，`setup.py` 在仓库根目录。具体实现以 patch 为准。

## 依赖与验收边界

依赖安装与唯一已记录的 site-packages 兼容补丁见主仓 `simplevla/rl_verl/environment.freeze.txt`、`environment/runtime-lock.json`、`environment/patch_compat.py`。后者处理 FlashInfer 的 Python 3.11 注解，不是 GPU 数值 kernel 修改。FA2/FLA/causal-conv1d 的二进制应按 3090/SM86 部署，A800/SM80 环境不作为可直接拷贝的二进制包。

这份 verl diff 与已完成的 30-step A800 实验一致；原数值验收绑定的 51 个 dualsys 核心文件也逐文件一致。后来的 `queued/` 和临时评测导出代码另列，100-step 排队实验已取消，不能称作已完成 100-step 验收。

3090 端已有的 2B、micro=1、GPU 排期和数值验收保留；接入本包后继续做四卡梯度、内存权重同步、在线 rollout/update 与恢复验收。

本次交接验证：干净基线应用补丁后 1,033 文件一致，源码压缩包解压后 1,033 文件一致；23 个改动 Python 文件语法检查与 27 项 CPU 回归测试通过。见 `validation.json`。本次未启动 GPU 训练。
