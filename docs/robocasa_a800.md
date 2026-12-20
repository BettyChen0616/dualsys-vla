# RoboCasa365 Target50：A800 H1 采集

本分支 `robocasa-a800` 从 `release/a800` 的 `cdc3fa43e69ebf9538e7339d59403e0897c8bd2c` 建立。复用最终 H1 的 agent、原生函数调用、最近三轮记忆与 `optional_decision_v1` 筛选方式；新增 RoboCasa 适配层位于 `simplevla/robocasa/`。不修改正在运行的 LIBERO-PRO 交接代码仓。

## 采集契约

| 分组 | 任务数 | 评测 seed | 采集 seed | 成功目标 |
| --- | ---: | --- | --- | ---: |
| Atomic-Seen | 18 | 1–10 | 11–20 | 180 |
| Composite-Seen | 16 | 1–5 | 11–20 | 160 |
| Composite-Unseen | 16 | 1–5 | 11–20 | 160 |
| 合计 | 50 | 340 个评测初态 | 500 个采集初态 | 500 |

完整任务名见 [collection.json](../configs/robocasa/collection.json)，清单为 [collect500.tsv](../configs/robocasa/collect500.tsv) 和 [eval340.tsv](../configs/robocasa/eval340.tsv)。使用环境 `target` split，layout/style 配对为 `(1,1)` 至 `(10,10)`；CLI seed 直接传给环境，不设置 `RLDX_RESET_SEED`。相同任务/seed 最多尝试 **4 次**，基础设施失败也计入；每个 seed 最多入选 1 条。没有后备 seed，耗尽后报告各任务缺口，不从零重计。

GPU 6–7：Qwen27 TP2，SAM 在 GPU6，RLDX 在 GPU7；16 个环境槽位，渲染交替放在两卡。先完成真实工具验收及两条试采，再自动启动正式采集；试采使用 OpenDrawer/PrepareCoffee 的 seed11，计入同一重试账本。验收使用 seed0，不加入数据集。

试采若发生基础设施失败，可在同一 seed 的四次总上限内补跑，失败记录不删除。两种试采任务都获得实际执行过动作、无协议错误的有效结果后才进入正式采集。

RoboCasa 使用 100 turn、20,000 控制步硬上限；Atomic 墙钟 1,800 秒，Composite 3,600 秒。20,000 步是 100 turn × 最大 10 秒 × 20 Hz 的上界，并非复用 LIBERO 的 400/600 步预算。每次只能执行一个工具。仍需模型调用 stop，且 stop 时环境原生成功才算成功；环境中途成功会单列记录。

## 四工具及外部提示词

| 工具 | RoboCasa 行为 |
| --- | --- |
| sam | SAM3 在当前 front/wrist 图像分割；使用 RPent 对齐深度 world map 的可见表面中位数，返回世界坐标；不推动仿真 |
| move_to | 世界坐标的机械臂位置伺服，底盘与末端姿态保持；水平单次最多 0.30 m；搬运维持夹爪宽度，到达后才执行 open/close 的 8 步，避免到位即返回而漏释放 |
| vla | 冻结 RLDX-1-FT-RC365，全身控制（底盘、手臂、夹爪及控制模式）；保留三路逐仿真步图像历史，8 步一个 action chunk；手动动作后重新建立历史，每条 episode 独立会话 |
| stop | 结束当前 episode；使用原生成功判据评分，Planner 不读取私有成功状态或内部计数器 |

RLDX 模型与推理路径来自 **Harness-VLA 的 `reproduce/robocasa`**，不是 Lento。原版 RLDX 要求完整、原样的 live task language。因此 H1 的 `instruction` 参数记录本轮意图，实际策略始终接收完整任务，回执同时记录 `instruction`、`effective_instruction` 与 `instruction_policy`，不会把局部指令伪称为实际模型输入。`duration_s` 范围 0.25–10 秒，向上取整到 8 步 chunk；内部 chunk cap 为 40，禁用静止自动判完成（settle patience 999），保留原版动作转换与历史逻辑。

VLA 可能改变底盘/控制器朝向，因此每次 VLA 后清除旧的机械臂伺服校准；下一次 move_to 会重新校准。这不清除 VLA 自身历史，连续 VLA 仍保持时序连续。

外部提示词在 episode 启动时拼接，运行中不热更新旧轨迹：

1. [system_prompt.txt](../simplevla/robocasa/system_prompt.txt)：通用工具分工、世界坐标、移动底盘、VLA 连续执行、无进展恢复、视觉完成检查。
2. [task_guidance.json](../configs/robocasa/task_guidance.json)：50 个任务的简短策略说明，只注入当前任务。要求在可训练的可见 decision 中简洁说明与本轮动作有关的技巧，不要求展示隐藏思维过程。
3. [planner.py](../simplevla/robocasa/planner.py)：四个原生工具 schema 的行为说明；[prompts.py](../simplevla/robocasa/prompts.py) 负责组装并附加预算。

参考 [RPent-memory](https://huggingface.co/datasets/RLinf/RPent-memory/tree/reproduce/memory/robocasa) 的冻结 Harness-VLA 分支：43 个任务 seed0 记录、16 份任务 Markdown 和全局经验。另 7 个任务依据固定 RoboCasa 源码里的任务描述补齐，明确列在 [prompt_sources.json](../configs/robocasa/prompt_sources.json)。这 7 个条目是任务分解先验，没有冒称原版成功经验。所有经验都已转为四工具表达：导航/腕部旋转交给 vla，不暴露额外工具，不重放旧坐标，不注入其他任务经验或 seed 的私有状态；完整 live task 和新观测优先。

与原版 Harness-VLA 的区别：不提供 Python cell、独立导航/旋转工具或成功谓词查询。Planner 只见图像、机器人位姿和真实执行回执，保留 H1 的视觉 stop 行为。本分支不是原版 benchmark 分数的逐项复现。

## 从零部署

需要三套独立环境：已有的 Qwen vLLM、SAM/RPent，以及新增 Python **3.10** 的 RoboCasa/RLDX。Qwen/SAM 及其模型可按 [A800 部署说明](deployment/a800.md) 安装；RLDX 不能直接装进现有 Python3.11 仿真环境。

```bash
git clone --branch robocasa-a800 https://github.com/BettyChen0616/dualsys-vla.git
cd dualsys-vla
python3 scripts/robocasa/restore_sources.py
cp configs/robocasa/host.example.json configs/robocasa/host.local.json
# 编辑 host.local.json，填写本机三个解释器、权重、缓存、资产、run 和 report 的绝对路径。
export CUDA_HOME=/path/to/cuda-toolkit
bash scripts/robocasa/bootstrap_env.sh /path/to/envs/robocasa-rldx /path/to/uv /path/to/python3.10
/path/to/envs/robocasa-rldx/bin/python scripts/robocasa/download_models.py --host configs/robocasa/host.local.json
/path/to/envs/robocasa-rldx/bin/robocasa-download-assets --assets-path /path/to/data/robocasa365/assets --no-macros --skip-existing -y
```

依赖恢复在项目内部 `third_party/`，具体 Git/HF revision 见 [dependencies.lock.json](../configs/robocasa/dependencies.lock.json)。RLDX 权重约 13.84 GB；另下载 VLM 的 tokenizer/processor 支持文件约 16 MB，不重复下载 VLM 权重。RoboCasa 全量资产本机解压约 **23 GiB**，不要按下载脚本旧提示的约 10 GB 估算，解压时还需要临时空间。新 RLDX 环境约 6.7 GiB。

环境固定 Torch2.7.1/CUDA12.6、Transformers4.57.6、NumPy1.26.4、MuJoCo3.3.0；RLDX 使用上游支持的 SDPA 路径。DeepSpeed 元数据安装需要可用 `CUDA_HOME/bin/nvcc`，本任务不构建训练算子。SAM 与 Qwen 继续用各自环境，不升级当前 RL/SFT 环境。非标准 NVIDIA 驱动容器可在 host 配置中填写 `egl_vendor_file`、`egl_library_dir`。

## 启动、结果及续跑

```bash
/path/to/envs/robocasa-rldx/bin/python -m pytest -q simplevla/robocasa/test_collection.py simplevla/harness_v4/tests
tmux new-session -s robocasa-h1
/path/to/envs/robocasa-rldx/bin/python -m simplevla.robocasa.pipeline --host configs/robocasa/host.local.json
```

pipeline 等待 GPU6–7 空闲，启动自有服务，检查完整资产标记，执行 SAM/释放/RLDX 连续调用的真实工具验收及跨 GPU 的相同 seed 初态检查，渲染三类任务，然后试采两条。任何基础设施验收失败都会停止，不会自动忽略错误进入正式采集。试采的任务失败可以保留，但必须生成完整有效结果。

每个 episode 保存 `config.json`、最终 `system.txt`/`task_prompt.txt`/`tools.json`、`trajectory.jsonl`、front/wrist 图像、逐控制步状态、原生成功审计、MP4 和结果。`decision` 可以为空，工具参数、图像和终止记录必须完整；有协议错误、初态已成功或缺少最终 stop 的轨迹不入选。

`run/status.json` 汇总任务数、尝试数、入选数、活动槽位和磁盘空间；`accepted.jsonl` 是训练候选清单；`journal.jsonl` 保留所有开始/完成记录。`report/pipeline-status.json`、`services-status.json`、`gpu-validation.json` 分别记录调度、服务和验收。续跑使用同一 host/run 目录，恢复历史并保留四次上限。耗尽时 `stage=exhausted_with_shortfall`，通过每任务计数计算缺口；不能为补量擅自增加 seed 或重置账本。

创建 `run/STOP` 可停止新派发并让已启动 episode 完成；恢复前删除该标记。对 pipeline 发送 SIGTERM 同样会先等待采集结束，再关闭本任务的服务进程组。不会停止其他 GPU 上的实验。

本机设置可用磁盘低于 77 GiB 时暂停新派发，为当前约 61.6 GiB 的 RL 恢复点及其至少 10 GiB 余量保留空间。该值在 `collection.json` 中可按同机 RL 实际恢复点大小调整。只保留最新 RL checkpoint 的删除行为由原 RL 实验管理，本采集器不删除任何模型。
