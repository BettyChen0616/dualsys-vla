1. 使用中文对话
2. 使用北京时间
3. 本机此后下载或训练产生的模型权重、优化器恢复状态，统一放在 `~/ju/ckpt/` 下；实验日志和轨迹保留在 runs 目录。不要移动正在使用的历史权重。
4. 当前仅保留三个 Qwen 模型版本：sft_554 的 epoch 10 最佳 checkpoint-8320、Qwen3.5-4B base、Qwen3.8-27B；路径见 `~/ju/ckpt/retained_models.json`。SAM3 和 OpenPI 属于工具模型，仍需保留。
