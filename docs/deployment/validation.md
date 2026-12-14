# 2026-12-14 发布检查

本次在独立发布 worktree 完成，未切换正在运行实验的 checkout，未启动模型服务、训练或 GPU 验收。以下时间与日期均为北京时间。

| 检查 | 结果 |
| --- | --- |
| 3090 profile CPU 回归 | 83 passed；1 个依赖旧 A800 历史轨迹的对照测试未运行 |
| A800 path profile + A800 verl 补丁 CPU 回归 | 80 passed；3 个 3090 专属测试跳过；同一历史对照测试未运行 |
| verl 基线 | bundle 恢复 HEAD `60c9749c82cedacf968ba28acdef2f4ba023e5e7` |
| 3090 verl | 1,033 个文件的内容/执行位与本机完整实验源码一致 |
| A800 verl | 1,033 个文件与 `56c5c24` 交接包清单一致 |
| 上游依赖 | 8 个源码仓库固定提交，实际 clone/checkout 成功，均在项目目录内 |
| SFT554 兼容加载 | 554 episodes / 4,989 rows；图像存在，评测状态隔离检查通过 |
| 本次新增回归 | 精确32×8验收命令、3090异步checkpoint验收开关、虚拟环境解释器路径、554例外不放开eval状态 |
| 源码/文档 | Python AST、shell语法、入口文档链接与Git whitespace检查通过 |
| 发布内容 | 应用源码、verl源码/归档扫描未发现匹配的实际token、私钥；无模型、视频或训练数据入Git |

完整CPU测试范围：`tests/test_release.py`、`rl_verl/test_{deployment,periodic,async_checkpoint,phase_worker}.py`、`rl_verl/acceptance/test_{contracts,cancellation}.py`、`harness_v4/tests/`、`sft/test_{night_pipeline,collect_pro}.py`。测试显式设置 `CUDA_VISIBLE_DEVICES=''`，使用原机现有依赖，只在临时目录读写测试产物。

发布整理新增的适配仅涉及依赖恢复、路径配置、安装/启动辅助、SFT554显式兼容和验收编排；已有3090训练逻辑一并完整提交。A800 path profile不启用3090 HostTrainer策略。

这些检查**不代表已在全新机器完成pip安装、GPU数值验收或完整A800训练**。目标机需要安装对应架构的算子，冻结自己的runtime lock，重新执行G1–G4及first online step/恢复。CPU配置检查使用本机可读取的模型路径，不能据此声称A800 4B显存或吞吐已测。原3090 30step结果单独记录在 [3090说明](3090.md)。
