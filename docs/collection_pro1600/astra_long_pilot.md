# H1 Astra Long 先导采集

2026-12-09，北京时间。当前授权是 **10 条 `gpt-6-astra` / `low` 轨迹，完成即停，用户查看结果后决定下一步**。此前“少于 6/10 自动切换 xhigh”的方案已撤销，不执行自动切换。

## 采集协议

- 复用当前 Qwen PRO1600 的 H1 system、四工具、memory、相机图像和 `receipt.v1`，不添加输出风格或动作粒度约束。
- VLA 仍用 `instruction` / `duration_s`，官方 π0.5，每 5 个动作重规划。
- 每条最多 20 turn、600 控制步、600 秒；没有额外终局判断轮。
- GPU5 独立 SAM / π0.5 / 2 个环境槽位；SAM 19714，π0.5 19721。GPU0–4 的 Qwen 采集不变。
- 从同一验证过的 PRO bank 选择 `libero_10_{lan,object,swap,task}`，优先覆盖不足的任务和 Qwen 尚未尝试的 seed。只用训练候选 seed 11–49，优先 30–49。
- 保留全部成功和失败轨迹、MP4、执行统计。现有严格成功索引仅供后续筛选，语义合理性由用户审阅。

## 额度与日志

Codex 0.172.0 订阅接口不提供可验证的 `max_tokens=8192` 服务端上限。用户要求直接使用现有 H1 开始后，运行记录明确区分 `requested_max_tokens=8192` 与 `effective_max_tokens=null`，不声称已限制隐藏推理长度。

保留用户授权的周额度守卫：观察基线已用 58%，授权增加最多 30 个百分点；留 2 个百分点给计量延迟和在途请求，在已用 86% 时停止新请求。统计按整个账号计量，包括其他会话。额度查询失败、账号变化或本周期重置均停止，不自动开启新周期预算。当前重置时间为 **2026-12-10 17:31:34 北京时间**。本轮最多 10 条，通常先达到此上限。

产物：`runs/pro_astra_long_20261209/`，链接到 `/mnt/disk1/cs25-chenjy/data/runs/pro_astra_long_20261209/`。

- `collector.log`：调度日志。
- `collection/status.json`：当前进度。
- `collection/journal.jsonl`：每条开始、结束和结果。
- `collection/rollout/`：完整轨迹、图像、视频、工具回执。
- `collection/first-ten.json`：10 条结果与等待用户审阅状态。
- `collection/quota-history.jsonl`：额度观测；不包含认证凭据。

## 混合 SFT 核验

启动前检查的 365 条 Qwen 入选轨迹全部通过 H1 schema、图像存在性、成功 stop、初始状态隔离与真实 Qwen3.5 处理器模板验证。Long 9 条、111 个监督回合：平均 12.33 turn；决策说明平均 45.08 个英文词；SAM / move_to / VLA / stop 为 18.02% / 39.64% / 34.23% / 8.11%。这只是小样本对照，不用来限制 Astra 的工具比例。

`simplevla.sft.audit_teacher_compat` 可比较两份 `accepted.jsonl`，并生成去除跨教师重复初始状态后的 SFT 预览。结构检查不等于视觉语义核验；Astra 的真实分布、恢复行为和指令粒度须在采集完成后查看，不预先宣称一致。训练仍监督简短可见说明与规范化工具调用，Codex 内部推理不写入训练目标。

## 第二批：xhigh 十条对照

首批 low 已于 2026-12-09 20:24 北京时间完成，成功 4/10。用户随后授权固定 `gpt-6-astra` / `xhigh` 再采集十条，完成后暂停，由用户决定后续强度。

第二批目录为 `runs/pro_astra_long_xhigh_20261209/`，实际位于 disk1 同名目录。采集命令新增 `--reasoning-effort xhigh --paired-run <首批 collection> --quota-dir <首批 collection>`：完全复用首批十个任务和 seed=30 的已校验初始状态，H1 system、工具、两并行、20 turn、600 控制步及 600 秒墙钟保持一致。两批共享原有周额度，不重新授权或重置预算。低强度结果和视频原样保留；对照重复的初始状态需在最终训练集汇总时去重。

## 第三批：持续 low，保留 10% 周额度

xhigh 十条于 2026-12-09 22:16 北京时间完成，成功 5/10。用户随后选择固定 low，并明确重新授权：当前周剩余 37%，最多使用 27 个百分点，保留 10%。

本批目录为 `runs/pro_astra_long_low_20261209/`（链接到 disk1 同名目录）。使用 `--reasoning-effort low --max-episodes 0 --weekly-baseline-used 63 --weekly-budget-points 27 --quota-reserve-points 1`。取消十条停止，不自动切换强度；H1、GPU5 两并行、20 turn、600 控制步和 600 秒不变。

新授权额度单独记录在本批 `collection/quota.json`：已用上限 90%，在已用 89% 时停止新请求并终止仍在执行的采集，为计量滞后与在途请求留一个百分点。额度按整个账号计量，其他会话也会占用；计量是百分比读数，并非逐请求精确余额。每次模型请求前及调度过程中查询，查询失败、账户变化、周额度重置均停止，不自动开启新预算。

候选选择同时参考 Qwen、low 先导和 xhigh 先导：按初始状态去重成功计数，优先覆盖不足的 Long 任务，跳过这些采集中已经尝试的 cell。旧轨迹不改写，全部新成功和失败轨迹、视频均保留。此前的 30 个百分点授权和十条停止规则不用于这一批。

## 2026-12-10 更新：持续 low，不设用户额度上限

用户明确要求“继续 GPT 采集，这次不设额度限制”。同一持续采集目录改用 `--no-weekly-budget --max-episodes 0`，取消此前保留 10%、已用 89% 停止和原周周期到期停止的规则，也不再将额度查询 RPC 作为模型请求的前置条件。平台自身的速率和订阅限制仍由 Codex 执行；该选项不切换 API 或额外付费通道。

H1、`gpt-6-astra` / `low`、GPU5 两路环境、20 turn / 600 控制步 / 600 秒及成功筛选规则不变。继续从原 journal 恢复，按不足覆盖的 Long 任务采集，达到每任务合并十个成功初始状态或可用候选耗尽时结束。原授权保存在 `quota.json.previous_budget`，切换记录保存在 `validation/unlimited-*`；新调用的 `teacher_calls` 明确记录 `budget_mode=unlimited`。
