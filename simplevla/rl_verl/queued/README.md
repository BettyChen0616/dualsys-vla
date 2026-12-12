# Fresh SFT GRPO with an idle-GPU queue

本次实验：`qwen35-fa2-32x8-100step-gpu0123-20261210`，GPU 0–3，100 outer steps。

`config.py` 继承已验收的 SFT / 32×8 / micro-batch 4 数值配置，固定原训练清单和采样身份；`checks.py` 校验原数值实现、环境、证据及前 30 步数据顺序。新增调度不改变训练算子和损失。

`queue.py` 每 30 秒只读查询 GPU，等待当前 STS2 driver 退出以及四卡连续三次无计算进程、显存 ≤512 MiB、利用率 <10%。启动检查完成后再次检测 GPU，若被其他任务占用则返回队列。不会停止其他用户任务。

`trainer.py` 在 step 0 进行一次实时 BF16 导出及两个评测 episode 的运行验证。step 10、20、…、90 仅临时导出 BF16 供 LIBERO-160 / LIBERO-PRO-800 使用，随后清理；不写模型、优化器恢复分片。step 100 一次性保存完整训练状态和 BF16 导出，然后执行最终评测。评测期间保护 worker RNG、driver RNG 和数据采样状态。

原 65 GB 存储占位复用为 60 GiB 最终权重容量和剩余 buffer。每轮检查项目 300 GB 上限和文件系统 10 GiB 空闲底线。本轮评测关闭视频；日志、指标和轨迹仍保留。失败训练不自动从 SFT 重跑。

准备检查：

```bash
bash simplevla/rl_verl/queued/launch.sh --run-id RUN_ID --prepare
```

后台队列还需要 run 目录内的 `queue_plan.json`、已分配的 `.final_checkpoint_capacity`。本次具体计划、PID、状态和存储变更保存在对应 run 目录；GPU 运行验证完成前，CPU 测试通过不表示 GPU 验证已完成。

2026-12-11：旧队列首个 update 后因历史数值校验样本被清理而退出。重排运行标识为 `qwen35-fa2-32x8-100step-gpu0123-20261211-retry`。`probe_data.py` 在启动前对独立持久样本包检查所有哈希，并使用 verl 的 `hf_processor` 重建多模态位置和 prompt token；Driver 在初始化时绑定该样本来源。旧运行及失败证据保留。
