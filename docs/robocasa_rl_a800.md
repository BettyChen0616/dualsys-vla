# RoboCasa365 A800 GRPO

当前实验：`qwen35-4b-robocasa-rl446-30step-1225`，分支 `robocasa-a800`。

| 项目 | 配置 |
| --- | --- |
| 起点 | Qwen3.5-4B RoboCasa179 SFT epoch12，checkpoint-2268 |
| 训练任务 | epoch12 pass@4 中成功 1–3 次的 446 个 task/seed 组，39 个任务 |
| GPU | 0–3；FSDP1 DP4，vLLM TP4 |
| GRPO | 30 outer steps；batch 32 × n 8；update micro 4；32 个并行环境 |
| 优化器 | AdamW，LR 5e-7，FP32 master/gradient；BF16 forward；FA2、FLA、causal-conv1d |
| Rollout | temperature 0.6，top_p 1，top_k -1；最大 8192 tokens，回复最多 768；最多 6 张图 |
| 环境 | H1 四工具；20 turns、20000 控制步；原子 1800s、组合 3600s |
| VLA | RLDX-1-FT-RC365，完整实时任务条件，8-step chunks，独立 episode session |
| 评测 | step 10、20、30：RoboCasa-340；Atomic 180 + Composite-Seen 80 + Unseen 80 |
| 保存 | 每 step 异步原生恢复点；新点完整发布后删除上一个；评测边界另导出 BF16 |
| 跟踪 | SwanLab 原账户 `janechen525`，项目 `simplevla-rl-verl` |

训练权重只从 epoch12 模型参数初始化；RL 的 Adam、scheduler、sampler 和 step 从头开始。训练中断后恢复本次 RL 的最新完整恢复点。

## 实现边界

`simplevla/robocasa/rl/` 实现数据集、私有 stdio 环境通道、RLDX/SAM 生命周期、冻结评测及验收。沿用 `simplevla/rl_verl/` 的 token/logprob 采集、按 trajectory 的 GRPO、更新、内存权重同步、异步原生保存。没有新增工具或改写奖励。

每个 task/seed 的初态哈希必须与 pass@4 相同，且不与同任务的评测初态重合。奖励仅取有效轨迹的 `success_at_stop`；基础设施失败终止该轮，不能当作失败样本奖励 0。每步必须完整收齐 32×8 条。

训练时：RLDX 在 GPU0、SAM 在 GPU1、环境 EGL 在 GPU2/3；更新前清理全部工具/环境进程。评测时训练模型 offload，独立推理服务在 GPU0、工具在 GPU1、EGL 在 GPU2/3。评测保存并检查训练 RNG 和数据采样状态。

## 本机入口与记录

配置与冻结输入：`/data/gaosy0/ju/report/robocasa-rl30-1225/`。

```bash
cd /data/gaosy0/ju/code/robocasa-a800
source /data/gaosy0/ju/report/robocasa-rl30-1225/env.sh
# 完整启动链：当前权重和 RoboCasa 验证通过后自动开始正式训练
bash /data/gaosy0/ju/report/robocasa-rl30-1225/launch.sh
```

已有验收和本次恢复点时，直接使用以下命令续训；不要重跑一次性验收入口：

```bash
python -m simplevla.rl_verl.main   --run-id qwen35-4b-robocasa-rl446-30step-1225   --total-steps 30 --batch-size 32 --rollout-n 8 --micro-batch-size 4
```

上面的 `python` 应为 `code/dualsys-storage/envs/rl-verl-qwen35/bin/python`。

模型/优化器：`/data/gaosy0/ju/ckpt/robocasa-grpo30-1225/rl-verl/qwen35-4b-robocasa-rl446-30step-1225/`。
日志、图像和轨迹：`/data/gaosy0/ju/code/dualsys-storage/runs/qwen35-4b-robocasa-rl446-30step-1225/`。
关键进度文件：`acceptance/stage.json`、`process.json`、`rollouts/step-*/attempt-*/progress.json`、`training_status.json`、`results.csv`。

## 依赖与验收范围

`python3 scripts/deploy/bootstrap.py --profile a800 --verl-only` 恢复固定 verl 基线及补丁，包括此前 A800 实测修复的 optimizer 和模型参数 CPU offload 同步拷贝。`scripts/robocasa/restore_sources.py` 同时恢复确定性初态排序补丁；RLDX 版本遵循 RoboCasa 已有部署锁。

本次重新验证：真实 RoboCasa 2/4/6 图输入、四卡 FP32 更新、原生异步保存/精确恢复、BF16 导出、TP4/FSDP 概率对齐、更新后权重同步，以及真实 RoboCasa episode。独立算子与完整梯度 oracle 仅在实现、运行环境、四卡硬件及已有证据校验相同的情况下复用；不将复用标成重新实测。首次正式完整轮和在线断点恢复在记录中单独标为待验证。

迁移到另一台机器需要重新生成路径配置和当前硬件验收；不能照搬本机 gates.json。冻结输入文件和模型需单独交接，不纳入 Git 权重存储。

## 32 环境下的 RLDX RPC

RL 和其边界评测使用 `simplevla.robocasa.rl.rldx_server`。它复用原版
RLDX 推理、动作和 session 状态，只调整服务调度：固定的 modality 元信息不等待
推理锁；预测、reset、会话回收按 FIFO 串行处理；回收会话不持有全局 session 锁
等待 GPU；HTTP 待接入队列为 128。预测请求不做超时自动重发，以免重复改变状态。

回归测试 `simplevla/robocasa/rl/test_rldx_rpc.py` 覆盖 32 路 HTTP 会话、元信息
在推理/关闭排队时仍可响应、预测隔离、FIFO 顺序和会话过期。这些使用模拟 policy；
真实 32-env 的完整 rollout/update/save 另由正式首轮验证，不混作算子正确性验收。

## 四卡权重同步

训练与混合验收都使用 `simplevla.robocasa.rl.worker.RoboCasaWorker`。FSDP 更新
结束后，四个 rank 分别把 Adam 状态迁到 CPU，等待复制完成并清空 CUDA 缓存。
所有 rank 汇合后才允许 vLLM 同时在四张卡上唤醒权重。FP32 参数保留在 GPU
用于原生内存同步，下一次更新前由原有阶段切换恢复 Adam。日志中的
`[RoboCasa sync]` 给出清理前后的预留显存与唤醒前的空闲显存，单位为字节。

## 首步更新中断

常规续训从最新完整恢复点开始。只有尚未提交 step 1、起点权重不变且首轮采样
已经完整结束时，才支持单独复用一次 policy 0 的采样结果。默认仍在线采样。
复用需要在本次运行的验收记录中明确指定 `first_rollout_recovery`，包含同一
run 的原始 attempt、配置与模型哈希、整批数据哈希和原始更新布局哈希。
验收前应确认原始权重来源，使用相同的采样器逐项核对并保留原始文件。

运行时逐条核对 32×8 组内身份、初态、生成种子、图像哈希、严格奖励以及
token 和 logprob 的完整性，并对比每个小批次的行顺序及有效回复 token 数。
任一检查失败即终止。旧策略概率、梯度和优化器更新均重新计算。
`rollouts/step-000001/recovery.json` 记录复用来源及校验耗时，
`rollout/reused_episodes` 标明复用数量。从 step 2 开始正常在线采样。
