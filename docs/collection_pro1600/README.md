# LIBERO-PRO 1,600 条成功轨迹：6×3090 Codex 接力说明

> 本页保留历史实验与交接记录。2026-12-14 的从零安装、可迁移路径、两套分支和当前启动命令以[最新部署指南](../deployment/README.md)为准。当前 3090 代码已包含正式 RL、异步恢复与每5步评测；下文的“待实现/待适配”描述属于当时状态。

**roilab201 本机配置：**用户随后指定 **16 环境**，GPU 0–3 各放 Qwen27 分片和
2 个环境，GPU 4 放 SAM + π0.5 + 8 个环境，GPU 5 空闲。
本机启动与验收见 [roilab201.md](roilab201.md)，配置见 [roilab201.json](roilab201.json)。
下文的 32 环境和 A800 路径是原始交接背景；数据和 H1 行为契约继续适用。

更新：2026-12-08，北京时间。**交接的是当前 A800 源码和任务契约；3090 适配由目标服务器上的 Codex 继续完成。此提交没有宣称采集入口已支持六卡或已通过 3090 验收。**

## 给目标机 Codex 的任务

在这台 6×RTX 3090 服务器，从零开始一轮独立的 LIBERO-PRO 成功轨迹采集。使用 **Qwen3.8-27B + 官方 OpenPI `pi05_libero` + SAM3**，保持当前 H1 的行为和数据契约。复用 `simplevla/sft/collect_pro.py` 的配额、重试、断点与质量检查；先完成机器配置适配和验证，再运行目标 **32 个环境并行、vLLM max_num_seqs=32** 的正式采集。先做小规模试跑，确认显存、服务、轨迹完整性、长尾和 600 秒超时健康。不要自动开始 SFT/RL，也不要把基础设施失败算作有效任务失败来凑成功配额。

原 A800 采集已按用户要求取消；原来的 72 条入选轨迹与日志仍留在原机。本轮**不用原 run、journal、accepted 索引、源码快照或绝对路径**，创建新目录，从 0/1600 开始。仓库里的历史 LIBERO 4000 次尝试、SFT500/554 和 step30 RL 都不是本轮目标。

## 1. 不变的数据与行为契约

| 项目 | 约定 |
| --- | --- |
| 任务 | `{spatial, object, goal, 10} × {swap, object, lan, task} × task_id 0–9`，共 16 suite / 160 task |
| 成功配额 | 每个 task 10 条不同 seed 的合格成功，目标 1,600 条；这是成功数，不是尝试数 |
| 评测保留 | seed 1–10；还要按状态哈希排除历史 CaPtain PRO800 的实际评测起点 |
| 首选采集 | seed 11–20，按升序逐个尝试 |
| 补采 | 若未满 10 条，继续 seed 21–49；不越过 49，不用重复成功补数 |
| 单 seed | 最多 4 次进程尝试，**基础设施失败与中断后的在途尝试也计数**；最多入选 1 条 |
| seed 语义 | `init_id == environment seed == 原始状态数组的零基索引`，不是随机生成第 N 个状态 |
| Teacher | `Qwen/Qwen3.8-27B`，revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`；不是 Qwen3.5 SFT/RL 权重 |
| 解码 | temperature=0、top_p=1、thinking=false |
| Harness | `--harness-version 4 --behavior-profile h1`；框架 4 不等于 H4 工具协议 |
| 工具 | `sam`、`move_to`、`vla(instruction, duration_s)`、`stop`；H1 使用秒制 |
| 单轨迹预算 | 20 turn；spatial/object/goal 的所有扰动均 400 控制步；libero_10 的所有扰动均 600 控制步；600 秒墙钟 |
| 外层超时 | worker 690 秒清理上限；与轨迹 600 秒预算分开 |
| 初始化 | 冻结 PRO 状态，5 tick settling，并保持初始夹爪开合比例 |
| 指令 | 使用所选 BDDL 的真实 language，不能从未扰动的文件名猜指令 |
| 记录 | 所有成败尝试都保留原始决策、工具参数/回执、front/wrist 图像、结果、日志和 MP4 |

四个扰动是原作者 suite 名；必须全部覆盖。历史 PRO800 只覆盖部分扰动，不能直接把它的 800-cell manifest 当作这次的 160-task 采集清单。

**入选条件**见 `quality()`：`valid=true` 且 `success_at_stop=true`、最终正确 stop、没有 protocol_errors、初始状态哈希一致、不是起始已成功、决策/工具参数和图像完整、视频存在。`ever_success` 不能替代 `success_at_stop`。入选记录仍标记 `semantic_review=pending`，不表示已经完成动作与推理合理性的人工/视觉审核。保持现有 H1 prompt，不在迁移时改写 teacher 推理或删减历史。

候选耗尽但未满配额时报告 `exhausted_with_shortfall` 和逐任务缺口；不保证每个任务必然采满。

## 2. 代码地图

| 位置 | 用途 |
| --- | --- |
| `simplevla/sft/collect_pro.py` | 全流程调度、服务、四次尝试上限、成功配额、journal 恢复、磁盘检查 |
| `simplevla/sft/pro_data.py` | 320 份原始 BDDL/init 文件校验、独立 PRO package、冻结状态、评测哈希去重 |
| `simplevla/sft/pro_physics_check.py` | CPU 验证全部 160 个环境与 seed 1–49 的状态维度；seed11 实际初始化与 settling |
| `simplevla/sft/pro_episode.py` | 注入冻结 PRO package，验证对应 BDDL 的哈希和严格解析，执行单轨迹 |
| `simplevla/sft/test_collect_pro.py` | 配额、恢复、质量门槛、长套件步数、磁盘扫描回归测试 |
| `simplevla/harness_v4/` | 当前 H1 agent、planner、memory、feedback、runtime、rollout |
| `simplevla/harness/protocol.py` | 工具参数与协议 |
| `simplevla/eval/serve.py` | vLLM、SAM3、官方 OpenPI 服务和健康检查；已支持分别指定 GPU |
| `simplevla/eval/captain_pro.py` | 冻结初始状态的哈希校验与历史 PRO800 契约 |

相关文档：[环境安装](../environment/README.md)、[H1 运行协议](../../simplevla/harness_v4/RUNNING.md)、[SFT/数据入口](../../simplevla/sft/README.md)。旧环境文档中的 v5/H3 示例是历史材料，本轮以本 README 的模型、H1、任务与 seed 为准。

## 3. 目标机需要补的机器适配

当前 `collect_pro.py` 仍是 A800 专用入口。不要直接复制原机启动命令；目标机 Codex 至少处理下面这些点：

1. **独立启动**：`--prior-run` 当前必填，`wait_for_prior()` 等原 RL step30 评测的 960 条结果与训练退出。新机应去掉该依赖或改成可选，仍检查本轮实际需要的 GPU 空闲。不能用伪造的 step30 完成文件绕过检查。
2. **GPU 分工**：建议 Qwen27 TP4 用 0–3，SAM3 用 4，π0.5 用 5，EGL 环境在 4–5 之间分摊。检查 `__init__` 的 plan、`start_services()`、`wait_for_prior()`、`prepare()` 的 CUDA 环境，以及 `collect()` 中 `i % 2` 的渲染槽位，不能只改一个命令参数。核对 CUDA/EGL 的设备编号和 `nvidia-smi topo -m`。
3. **容量与调度**：目标为 32 env / vLLM 32 sequences。Qwen 的 max_model_len 保持 8192、每请求最多 6 张图。A800 的 memory_utilization=0.65 不应直接照搬到 24 GB 的 3090；可以从 TP4、约 0.85 做容量探测。**六卡 32 env 尚未验收**，不能声称和 A800 具有相同吞吐或超时分布。
4. **所有路径**：替换 `STORE`、三个模型路径、vLLM Python、OpenPI checkout、验证报告路径。`prepare()` 的 NVIDIA EGL 535.183.06 覆盖目录是原机兼容配置，应使用目标机实际驱动，不能复制原机 driver `.so`。保留 `NO_PROXY` 的本地 RPC 配置。
5. **teacher 验证与六图冒烟**：当前要求 `STORE/logs/qwen38-27b-verification.json`；按本目录的模型 manifest 在新机生成真实校验报告。`transport_smoke()` 依赖原机 `logs/runtime-smoke/00000_{front,wrist}.jpg`，新机应自己生成/采集两视角测试图。六图工具调用通过不等于完整环境可用。
6. **磁盘与进度**：原机 project_root=`ROOT.parent.parent`、300 GB 预算、10 GiB 底线及 12 GiB 暂停启动阈值是原机约束。新机根据实际盘和用户预算配置，保留对在途尝试的空间余量；不要迁移原机 50/15 GB 占位文件。更新 plan/status 中的 GPU、并行度与路径，使记录与实际运行一致。
7. **源码冻结**：新 run 使用目标机适配后的源码生成 source_snapshot/source_manifest，冻结 X-Harness。只允许在配置与源码契约一致时恢复；不要修改已冻结的轨迹逻辑来继续同一轮。

同一物理卡可以同时渲染多个 env；32 env 不代表 32 个独立 vLLM 模型副本。新机代码通过测试后先做小规模真实采集，记录尝试到同一 journal，验证通过后继续该轮；试跑重启也不能重置已使用的 seed 尝试次数。无需让目标机承担本次历史 RL/SFT 实验。

## 4. 从零重建任务包与评测隔离

原作者任务源固定为 `zhouxueyang/LIBERO-Pro`，dataset revision **`c86fc3b8293185a6f373677018ff3e37f8391602`**。不要只用已安装 RLinf fork 的全部默认 BDDL/init：部分任务源存在差异。

交接目录包含三份小型校验资料，不包含模型或轨迹：

- [`libero-pro-source.sha256`](libero-pro-source.sha256)：本轮使用的 **320 个文件**（160 BDDL + 160 init）的相对路径与 SHA256。下载路径为 `https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/<revision>/<相对路径>`，保存到新 bank 的 `source/`，逐文件校验。将该清单复制为 bank 的 `source-checksums.sha256`，写入记录 dataset/revision/files 的 `source.json`。
- [`captain-pro800-state-hashes.json`](captain-pro800-state-hashes.json)：原机历史 PRO800 的 800 个实际初始状态哈希及来源 revision，只用于防止泄漏；它不是可运行的评测状态包，也不是完整 `contract.json`。
- [`qwen38-27b.json`](qwen38-27b.json)：固定 teacher 的 32 个文件、大小与 SHA256，包括 18 个 safetensors 分片。可用于下载后流式校验和生成当前 collector 所需的 `status=passed` 验证报告；不能仅复制文件名就标记验证通过。

`pro_data.py` 当前 `--previous-eval` 读取旧 PRO800 `contract.json` 的 `cells[*].state_sha256`。新机可以重新下载固定 PRO800 状态包，也可以让 Codex 增加读取上述哈希 manifest 的入口；**必须保留原来的 800 个哈希排除集**，不能因从头采集而跳过它。

准备好输入后，当前已有命令如下（第二行要求完整历史评测 bank；若使用哈希 manifest，需要先完成上述入口适配）：

```bash
export PYTHONPATH="$DUALSYS_ROOT:$DUALSYS_ROOT/rpent${PYTHONPATH:+:$PYTHONPATH}"
"$RPENT_PY" -m simplevla.sft.pro_data --bank "$PRO_BANK" --previous-eval "$PREVIOUS_PRO800_BANK"
"$RPENT_PY" -m simplevla.sft.pro_physics_check --bank "$PRO_BANK"
```

预期：160 个 task、1,600 个 seed1–10 评测 cell、6,235 个可采候选；6,240 个原候选中有 5 个与历史评测状态重合而排除（10_swap 的 task1/seed17、task3/seed18–19、task5/seed17；10_task 的 task5/seed17）。若出现不同数量，先检查 revision/哈希/解析结果，不要直接开采。

3 个源 BDDL 存在已知标点问题：spatial_task 的 task3、task7 多一个右括号，10_task 的 task2 缺少 And 左括号。`pro_data.py` 只做这三处严格解析后的标点修补，记录修补前后哈希。禁止触发 fork 的“解析失败替换其他任务”回退。`physics-validation.json` 必须 `passed=true, tasks=160`。

## 5. 环境与模型

按[环境 README](../environment/README.md) 分开安装 RPent/SAM、官方 OpenPI、planner-vLLM；本轮无需安装 SFT 或 RL 训练环境。外部 `rpent/`、`openpi/`、`code/x-as-policies/` 被 gitignore 排除，需要目标机按固定版本另行获取。

- RPent：`3ed1dbc17c9f09520e8ab1788823b279dbe6c539`；仿真/VCS 约束见 [`rpent-overrides.txt`](../environment/rpent-overrides.txt)，并下载 LIBERO 和 LIBERO-PRO 资产。
- X-Harness：`google-research/x-as-policies` 的 `075a32b508b4c8877abf559e5288e91bf0e567c2`，放在仓库 `code/x-as-policies/`。
- 官方 OpenPI 的安装起点、`pi05_libero` 下载见环境 README。模型来源为 `gs://openpi-assets/checkpoints/pi05_libero`；不要换成 RLinf 全任务 SFT 的 π0.5。
- Qwen：使用上述固定 revision 下载，约 55.6 GB；SAM3 使用 `facebook/sam3` 的 `sam3.pt`。模型与数据遵循各上游许可和访问权限，凭据在目标机配置，不写入仓库。

原机实际运行的 RPent 主要版本为 torch 2.7.1、Transformers 4.57.6、MuJoCo 3.3.0、robosuite 1.5.2；planner 主要版本为 torch 2.13.0+cu129、vLLM 0.28.0+cu129、Transformers 5.19.0、FlashInfer 0.6.16.post3。这是**源环境记录**，不是目标机已经成功安装的完整 lock。目标机须核对驱动/CUDA/wheel 可用性和 Qwen 模型支持，保存实际 freeze、模型哈希和启动命令。

当前 `serve.py` 的 FlashInfer Python 3.11 overlay 仅修复 `array.array[int]` 导入注解错误，不是算子数值修复。RL 的 FLA/causal-conv1d/FA2 构建与验收在 `simplevla/rl_verl/`；不要把 A800 SM80 的自编译二进制直接复制给 3090，也不需要为了数据采集安装整套 verl。

## 6. 验收、产物和续跑

本仓现有 CPU 回归命令：

```bash
cd "$DUALSYS_ROOT"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$DUALSYS_ROOT:$DUALSYS_ROOT/rpent" \
  "$RPENT_PY" -m unittest simplevla.sft.test_collect_pro -v
```

目标机完成适配后按顺序检查：

1. 固定任务源/teacher 哈希、评测隔离、160-task CPU physics 全通过。
2. 三个模型服务就绪；六图原生工具调用、双视角 EGL、SAM/move_to、π0.5、stop 与 MP4 的真实回合可用。策略未成功可以是有效尝试，RPC/渲染失败要单列。
3. 小规模采集后检查每个 seed 的尝试计数、stop 入选门槛、所有 LIBERO-10 扰动的 600 步、退出与恢复无重复入选。
4. 目标 32 env 容量与持续吞吐实测；检查 vLLM 队列、显存、planner 延迟、episode/worker 墙钟分布，不能只看 GPU utilization。若要降低并行度，记录原因和实际配置，不默默改 seed、预算或模型。
5. 正式产出 `plan.json`、`source_manifest.json`/`source_snapshot/`、`journal.jsonl`、`accepted.jsonl`、`coverage.json`、`status.json`、所有 episode 的 `result.json`、`trajectory.jsonl`、图像和 `episode.mp4`。定期报告已完成尝试/入选数/任务覆盖/缺口/失败原因/剩余空间。

当前恢复逻辑以 journal 为准：记录 start 后的尝试就计数；中断的在途尝试在恢复时归档，重新构建 accepted 索引。不要删除失败轨迹、清空 journal 或无限重试一个 seed。仅操作本轮拥有的进程，避免影响共享机器上其他任务。

存储粗估：入选成品建议留 4–5 GB；保留全部失败尝试的完整过程建议另按约 **25–30 GB** 预算，困难任务/较低成功率可能更多；模型、环境、仿真资产另算。保留低盘空间暂停新任务的保护。

## 7. 原机情况与已知问题

原 A800 运行最终保留 72 条入选候选，579 次尝试已归档；用户于 12 月 8 日 20:10 取消该任务，目标机重开一轮。旧数据没有上传到 GitHub。

12 月 8 日 19:57 的异常退出由 `du` 扫描时环境临时目录正常删除触发 `ENOENT` 导致，**不是 600 秒墙钟超时，也不是 OOM**。仓库已保留修复：仅容忍带有效根目录总数的 vanished-path 报错，其他扫描错误暂停启动新尝试并重试，不杀在途 episode；相关 3 个回归测试包含在 9 项 `test_collect_pro` 中。

退出前 547 次已完成尝试没有 600 秒超时，episode 最长约 515 秒，worker 最长约 528 秒；planner 耗时平均占 episode 约 88%。6×3090 的速度与互联不同，不能据此保证目标机不触发 600 秒。旧尝试出现过 `sam` 参数 `target/targets` 和目标数量相关协议错误；保留严格过滤，若后续改 prompt/协议应另记版本，不能悄悄更改当前契约。

本次交接只发布源码、README 和小型哈希清单；不启动原机采集，不上传模型、视频、训练/采集日志、环境目录或占位文件。
