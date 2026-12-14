# A800 → 4×3090 RL 源码交接（2026-12-12）

之前只上传 `dualsys-vla` 主仓，遗漏了 sibling `verl-simplevla` 的 12 个本地修改。3090 端只拿固定 `60c9749c` 会缺少 trainer hook、精度处理和 checkpoint 等实际运行所需的代码。

完整交付位于 [`third_party/verl_a800/`](../third_party/verl_a800/README.md)：

- 完整 A800 verl 源码快照及其逐文件哈希。
- 可在固定基线上应用的 `verl-a800.patch`。
- 当前 dualsys 的 `queued/` 11 个新文件以及 `continuation/evaluation.py` 修改，本分支已一并提交。
- 安装、校验、与已有 3090 修改合并的说明。

本机原目录：`/data/gaosy0/ju/code/verl-simplevla` 与 `/data/gaosy0/ju/code/dualsys-vla`。
包内不含 GPU 任务状态或自动启动指令；原 100-step 排队已取消。

此前上传的 HF SFT554 权重/数据、RL840 任务包不包含这份完整训练引擎补丁；训练迁移还需本次源码交付。
