# H1 两卡 GRPO 与难度过滤

> 本页保留历史实验与交接记录。2026-12-14 的从零安装、可迁移路径、两套分支和当前启动命令以[最新部署指南](../../docs/deployment/README.md)为准。当前 3090 代码已包含正式 RL、异步恢复与每5步评测；下文的“待实现/待适配”描述属于当时状态。

2026-12-05，北京时间。参考本机 `SimpleVLN/RL/recipe/vln_simplevln`，提交
`0216a1aa2d78e5f093595265d28bd90b29e0c87e`。复用其整条轨迹奖励、组内优势、
全同奖励组过滤及按决策展开的训练方式。本轮按用户要求关闭动态补采，固定每批采样总量。
执行器使用本仓库当前 H1；训练后端使用现有
Transformers / DeepSpeed 环境，以避免改变已验证的 vLLM/CUDA 依赖。

## 两张 A800 的配置

| 阶段 | GPU 0 | GPU 1 |
| --- | --- | --- |
| 采样 | Qwen3.5-4B，TP=1，vLLM 显存比例 0.80 | 冻结的 SAM3、官方 OpenPI π0.5 |
| 环境 | 最多 16 个 EGL 环境槽位 | 最多 16 个 EGL 环境槽位 |
| 参数更新 | planner BF16、ZeRO-3，DP rank 0 | planner BF16、ZeRO-3，DP rank 1 |

采样服务全部退出后才启动训练；更新并保存后，下一批重新启动 vLLM 加载新权重。
无训练/采样并行共驻，也无单独 reference 模型。只训练 planner，工具模型冻结。
训练 rollout 的 batch size 为 32 个不同任务起点，rollout n=8，每批固定采集 256 条完整轨迹。
`training.rollout_groups_per_batch=32`，`samples_per_group=8`，`parallel=32`，
`training.dynamic_sampling=false`。只保留成功数 1–7/8 的混合组，剔除 0/8、8/8，
不补采；实际更新可能少于 32 组。全部被过滤时保存统计并停止，不执行空梯度更新。
每卡 micro-batch 由 `training.micro_batch_per_gpu` 控制，单位是完整决策（turn），
梯度检查点开启。保留轨迹的所有决策累积成一次 optimizer update；若每卡 micro-batch 为 M，
累积次数为 `ceil(决策数 / (2*M))`。序列左侧 padding、响应目标右对齐，原始图像和
生成 token 保持顺序；补齐行与 padding token 权重为零，按全局有效响应 token 数归一化。
扩大 micro-batch 不改变每次更新的轨迹集合、奖励或学习率。

256 条 episode 进入连续队列，最多 32 条同时运行：一条结束后，相应 worker 立即取下一条，
不等待同一波或同一组的其他 episode，也不受主线程统计写入阻塞。RL 采样没有套件切换屏障；
难度筛选仍保留四套件完成后再开始 LIBERO-90 的顺序。每条 episode 新建独立仿真进程，
因此仍存在初始化开销和最后一批的长尾等待；这是并发槽位复用，不是持久仿真实例复用。

默认 AdamW LR=1e-6，weight decay=0.01，梯度裁剪 1.0，GRPO clip=[0.8, 1.3]，
KL=0。生成 temperature=1、top_p=1、top_k=-1；不启用改变分布的 repetition penalty。
上下文最长 8192，单次生成最多 768 token。参数见 `configs/two_a800.json`。

物理 GPU 编号可配置，例如验证使用 `train_gpus=2,3`，对应 planner=2、SAM/OpenPI=3、
render_gpus=2,3，并为验证设置独立的 19000/19114/19221 端口；默认训练仍使用 0、1。

## SwanLab 指标

训练环境已安装 `swanlab==0.10.6` 和 `tzdata==2026.6`。只由 rank 0 记录指标，默认项目 `simplevla-rl`，
正式多步实验使用同一个 run，以 RL optimizer step 为横轴，每次完整更新只记录一个点。
`reward/mean` 是整批 rollout 的平均奖励，`reward/filtered_mean` 是保留混合组的平均奖励；
loss 使用更新结束时按响应 token 加权的最终值，同时记录梯度范数、clip fraction、
混合组比例、耗时和显存峰值。micro-step 明细保留在 checkpoint 的 `metrics.jsonl`。

训练目录产生 `config.json` 后，用训练环境启动持续汇总器（可接入正在运行的实验）：

```bash
"$DUALSYS_STORE/envs/sft/bin/python" -m simplevla.rl.curve \
  --run-dir "$DUALSYS_STORE/runs/grpo-h1-NEW"
```

汇总器只上传 `state.json` 已提交的更新，自动补传已完成的 step，直到计划更新全部完成。
重启使用同一 run ID；`swanlab_curve/swanlab_run.json` 保存链接，`status.json` 保存进度，
`step-NNNNNN.json` 保存每个点。只补传历史数据可加 `--once`。
汇总器注册后，新启动的 update worker 不再创建独立云端 run；已经启动的 worker
可正常完成，其本地记录随后也会进入总曲线。未启动汇总器的单次验收实验仍使用独立 run。
不自动上传模型权重、轨迹、图像或源码。

```bash
"$DUALSYS_STORE/envs/sft/bin/swanlab" login
```

API key 仅在终端输入，凭据由 SwanLab 保存，配置与日志不包含 key。
`swanlab.mode=auto` 在发现凭据时在线记录，否则明确使用 offline；对应模式和目录见
checkpoint 的 `swanlab_run.json`。无论模式如何，`metrics.jsonl` 总是保留本地指标。
登录后可用 `"$DUALSYS_STORE/envs/sft/bin/swanlab" sync /absolute/path/to/swanlog/run-*`
补传指定运行。可在配置中设置 `swanlab.workspace` 和 `swanlab.project`。
历史 JSONL 指标可用 `python -m simplevla.rl.replay_metrics` 导入。

2026-12-05 14:00（北京时间）完成用户指定的空间清理：GRPO 验证 checkpoint-1/2、
checkpoint-1 的 `/dev/shm` 恢复状态、SFT epoch-10 优化器状态和旧 HF SFT 权重已删除。
现有 Qwen 模型仅保留 epoch-10 最佳 checkpoint-8320（8.47 GiB）、Qwen3.5-4B base
（8.70 GiB）及 Qwen3.8-27B（51.77 GiB）；SAM3/OpenPI 工具模型保留。磁盘可用约 157.5 GiB。
最佳 SFT 模型仍可用于推理和初始化新的 RL 优化器；原 SFT 优化器状态已不再可恢复。

后续权重统一写入 `~/ju/ckpt/`，由 `DUALSYS_CKPT_ROOT` 指定；本机 `env.sh` 已设置。
RL 路径为 `$DUALSYS_CKPT_ROOT/rl/<运行名>-<路径哈希>/checkpoint-NNNNNN/`；
SFT 路径为 `$DUALSYS_CKPT_ROOT/sft/<运行名>-<路径哈希>/checkpoint-<step>/`。
`--out` 继续存放轨迹、训练日志和状态指针；实际 `checkpoint_dir` 固化到运行配置。
同名但不同日志路径的运行使用不同权重目录。现有三份模型保持原路径，索引见
`~/ju/ckpt/retained_models.json`。独立调用 `simplevla.rl.update` 时也需将 `--out`
放在此权重根目录下；后续下载模型使用 `~/ju/ckpt/models/`。

30 次 RL 更新按 32×8 共采集 7,680 条 episode；当前仍是只保留最新模型和优化器。
实测一份完整 Qwen4B ZeRO-3 检查点为 59.21 GiB（独立权重约 8.46 GiB、恢复状态约 50.73 GiB）。

| 存储项目 | 30 update 预算（GiB） |
| --- | ---: |
| 轨迹、展开 batch、日志及保留的配置文件 | 5–10 |
| 运行结束时增量占用：最新完整检查点加数据 | 64–69 |
| 保存交接峰值：同时保留新旧完整检查点加数据 | 123–128 |
| 满足每轮 85 GiB 空闲检查所需的初始可用空间 | 149–154 |
| 建议初始可用空间，含持续难度筛选增长 | 170 |

保存成功且运行状态指向新检查点后，才清理本次 RL 的上一份模型与优化器。
空间检查改为检查权重所在文件系统。当前约 157.5 GiB 可用空间能够覆盖单独的 30-step
预算；难度筛选剩余轨迹按现有样本外推还需约 6.6 GiB，LIBERO-90 长轨迹及共享磁盘其他
写入会影响余量，建议另腾出约 13 GiB。把目录移至 `~/ju/ckpt/` 本身不会增加磁盘容量。
若保留 30 份完整检查点，单权重就需约 1.73 TiB；本轮不采用此策略。
估算依据：2,439 条筛选轨迹平均 9.66 turn，采集目录约 0.68 GiB；两批真实训练数据
228 turn、6.25 MB。完整测量和假设见 `/data/gaosy0/ju/report/rl30-storage-budget-20261205-140050/budget.json`。
本次仅做存储评估，未启动 30-step 训练，默认训练 profile 的更新数仍为 100。
37 项 CPU 测试通过，包括新路径两次更新、保存失败保留旧检查点和跨实验清理保护。

## 本次 pass@4

难度筛选独立于训练 rollout：现有冻结实验继续 n=4、16 并行，总计 26,000 条。
`prepare` 同样保留筛选的 n=4、16 并行默认值；训练时显式叠加下方配置。

权重为本地 `sft_554-10ep-20261203-151032/checkpoints/checkpoint-8320`，不是历史 v5。
130 个任务每个有 50 个初始状态：init 0–49，环境 seed 固定 0，每组四个独立生成 seed。
“全 seed”在本次实验具体指全部发布的初始状态；并非枚举无限多个仿真 RNG seed。

先执行 Spatial、Object、Goal、LIBERO-10 共 40 个任务的 8,000 条轨迹；
四套件全部完成后才执行 LIBERO-90 的 18,000 条。阶段内先遍历所有任务的 init 0，
再遍历 init 1，依此类推。保留每组 1–3/4 成功，剔除 0/4 和 4/4；pass@4 指
完整组中至少成功一次的比例，另外报告单轨迹成功率与筛选留存数量。

奖励为 `valid && success_at_stop`；曾经成功、最终环境成功但未 stop 均不奖励。
预算与此前 SFT 评测一致：20 turn，普通套件 400 步，LIBERO-10/90 为 600 步，
600 秒，H1 硬预算，不额外添加 terminal turn。基础设施失败同 seed 重试，最多 3 次；
重试耗尽会中断并保留现场，不将其计为失败轨迹。

所有初始状态均采集并统计。`selected_mixed.tsv` 包含全部混合组；
`rl_train.tsv` 再排除 init 40–43 以及固定 eval-160 的状态哈希。原始轨迹不删除。
当前 130-task 请求覆盖此前 LIBERO-90 的任务保留段；这些任务可进入 RL，但验证起点仍排除。

每条保存压缩轨迹、私有环境审计、图像、原始生成 token/logprob、生成 seed、策略版本；
不保存视频和逐步控制状态，以控制 26,000 条轨迹的磁盘量。格式不正确的工具调用
仍保留其原始采样 token，接受轨迹级奖励。训练不使用解析后重建的 JSON 作为采样响应。

## 入口与恢复

先 source 本机 `$DUALSYS_STORE/env.sh`。准备命令会冻结源代码及 manifest：

```bash
"$RPENT_PY" -m simplevla.rl.prepare \
  --checkpoint "$DUALSYS_STORE/runs/sft_554-10ep-20261203-151032/checkpoints/checkpoint-8320" \
  --validation "$DUALSYS_STORE/data/sft_554/libero160.tsv" \
  --out "$DUALSYS_STORE/runs/rl-pass4-NEW"

cd "$DUALSYS_STORE/runs/rl-pass4-NEW/source_snapshot"
"$RPENT_PY" -m simplevla.rl.collect \
  --config ../settings.json --manifest ../manifest.tsv --out ../collection
```

采集重启使用完全相同命令和冻结源码。有效结果按任务、init 哈希、环境 seed、生成 seed、
sample index 与策略版本检查后跳过；中断的尝试保留并创建新 attempt。
统计入口是 `collection/status.json`，详细分组见 `groups.jsonl`。

训练入口单独显式启动，筛选程序不会自动开始参数更新：

```bash
cd "$DUALSYS_ROOT"
export CUDA_HOME=/usr/local/cuda-12.2
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$DUALSYS_STORE/cache/torch_extensions"
"$RPENT_PY" -m simplevla.rl.train \
  --config /absolute/path/to/screen/settings.json \
  --rollout-config "$DUALSYS_ROOT/simplevla/rl/configs/two_a800.json" \
  --manifest /absolute/path/to/screen/collection/rl_train.tsv \
  --out "$DUALSYS_STORE/runs/grpo-h1-NEW"
```

入口支持 `--zero-stage 2` 或 `--zero-stage 3`，覆盖 `training.zero_stage`；默认仍为 ZeRO-3。
两种配置均不启用 CPU/NVMe offload。切换阶段需使用新的训练目录；现有 ZeRO-3 优化器
checkpoint 不直接作为 ZeRO-2 恢复点，可从同一导出权重初始化新优化器进行对比。

入口支持 `--micro-batch-per-gpu 2` 或 `--micro-batch-per-gpu 4`，覆盖配置文件的
`training.micro_batch_per_gpu`；未传时沿用配置，默认仍为 1。该参数改变每卡每次前向的
决策数，梯度累积按总决策数自动调整。最终参数写入运行配置，已有训练恢复时不允许静默变更。
本机入口是 Transformers/DeepSpeed；SimpleVLN 的 VERL 入口对应变量为
`PPO_MICRO_BATCH_SIZE`，对应键为 `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`。

每次更新从筛选后的 cell 清单重新生成 on-policy 轨迹；筛选期旧轨迹只用于筛选。
每批随机选取 32 个不同 cell，各采 8 次；若清单不足 32 个 cell 则在采样前报错。
本批完成后筛选混合组，不做动态补采。`rollout_summary.json` 记录采集总量、成功数、
各类组数量及实际保留组数；SwanLab 同时记录筛选前成功率与更新使用的轨迹统计。
`--rollout-config` 仅影响新训练配置，不会修改筛选实验。保存 optimizer、模型、RNG 与 update index；
使用恒定学习率，无额外 scheduler 状态。重复训练命令从已提交的 update 边界恢复。
一个 update 内崩溃会从上一策略边界重新执行，完整且同版本的 rollout 可复用。

## 验证范围

CPU 契约覆盖组内 seed、四套件优先、基础设施失败排除、验证起点排除、stale policy、
response-only loss mask、裁剪梯度、全局 token 缩放与 Adam 恢复一致性。
已启动真实两卡采样，真实混合组的全部 34 条决策通过 HF/vLLM prompt token 逐项一致检查，
包含 2–6 张图像。采集当时的冻结源码位于实验目录，后续训练模块在仓库继续完善。

2026-12-05 12:22（北京时间），在物理 GPU 2、3 完成真实 Qwen 两卡验收，
实验目录为 `$DUALSYS_STORE/runs/grpo-verify-gpu23-20261205-120418`。

| 验收项 | 第一次更新 | 恢复后的第二次更新 |
| --- | ---: | ---: |
| 混合组 / 完整轨迹 | 4 / 16 | 1 / 4 |
| 决策 / 响应 token | 170 / 20,935 | 58 / 6,737 |
| 梯度累积次数 | 85 | 29 |
| loss | 0.302698 | 0.286585 |
| gradient norm | 0.441175 | 0.949570 |
| 参数探针最大变化 | 9.54e-7 | 1.91e-6 |
| 两卡最大 allocated / reserved 显存（GiB） | 39.57 / 43.15 | 41.51 / 51.46 |

两次均恰好完成一次 optimizer step，没有跳过更新。恢复时逐项比较两张卡全部
Adam 状态、FP32 主权重及 Python/NumPy/torch CPU/CUDA RNG，均完全一致。
第一次更新导出的权重经 vLLM 重新加载，生成 16 条新策略轨迹（16 条有效、10 条成功），
其中一个混合组用于第二次更新；这只是采样与训练链路验收，不能据此判断策略提升。

验收时完整检查点为实验目录下的 `checkpoint-2`，当时已读取确认两卡 Adam/global step
均为 2、下一次 update 为 3；checkpoint-1 的 `resume` 当时指向 `/dev/shm` 临时目录。
2026-12-05 13:48 按用户要求删除这两个检查点及共享内存恢复状态。
`acceptance_report.json`、`verification_status.json`、训练日志和 `validated_source/`
继续保留；检查点内的逐 rank 恢复验证文件随权重删除，汇总验收结果仍在上述报告中。

SwanLab 已登录并核对云端指标：[第一次更新](https://swanlab.cn/@janechen525/simplevla-rl/runs/wjtrkvrc)
由本地指标补传，[第二次更新](https://swanlab.cn/@janechen525/simplevla-rl/runs/895a1a882f7d54f7dd5e)
直接在线记录。GPU 2、3 已释放，GPU 0、1 的 16 并行难度采集继续运行。

本轮不自动进入 100 次更新的正式训练。当前入口不自动评估/选最佳模型，
后续正式训练应接固定 eval-160，并先满足检查点保存所需的磁盘余量。
当前 Qwen 混合注意力使用正确但较慢的 PyTorch 回退实现；性能优化尚未纳入本次验收。

2026-12-05 后续配置改为固定 32×8、32 并行，动态补采关闭。15 项 CPU 契约测试通过，
包括 32 槽位连续调度、慢轨迹/慢统计不阻塞补位、n=4/n=8 身份校验、256 条固定总量及
全同奖励组不补采。上表 GPU 验收使用的是原先 n=4、小批次配置；新的 32 并行配置尚未实机压测。


## Micro-batch 入口与实测

当前默认仍为每卡 1 个 turn；在上述训练命令追加 `--micro-batch-per-gpu 4` 即可覆盖。
2026-12-05 13:02（北京时间），GPU 2、3 使用同一批 58 个真实决策、6,737 个响应 token，
从同一个 ZeRO-3 optimizer 检查点分别恢复，测得以下完整前向/反向/optimizer 更新耗时：

| 每卡 micro-batch | 累积次数 | 更新计算秒数 | 相对吞吐 | allocated / reserved 峰值（GiB） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 29 | 102.75 | 1.00× | 41.51 / 51.46 |
| 2 | 15 | 74.40 | 1.38× | 41.62 / 52.89 |
| 4 | 8 | 68.59 | 1.50× | 45.44 / 57.30 |

计时包含预处理和补齐行计算，不含 rollout、模型加载、检查点保存；样本总长度为
1,395–2,955 token，更长上下文的峰值显存需单独验证。三组均完成一次非跳过更新，
全局响应 token 数一致。相对 micro-batch=1，loss 差异小于 0.024%，梯度范数差异小于
0.58%；BF16 批量矩阵计算有数值差异，不保证逐 bit 一致。19 项 CPU 契约测试通过。

报告和测量脚本保存在 `$DUALSYS_STORE/runs/grpo-microbatch-benchmark-20261205-125628/`，
生产入口只保留 micro-batch 参数和必要的批处理支持。SwanLab
[每卡 4 条决策](https://swanlab.cn/@janechen525/simplevla-rl/runs/bd46dd1bf4fe70ac7cb1)
的指标已核对云端。


## ZeRO-2 / ZeRO-3 无 offload 对比

2026-12-05 13:33（北京时间），在 GPU 2、3 使用同一份 Qwen 导出权重、58 个真实 turn、
6,737 个响应 token，每卡 micro-batch=4、GAS=8，完成以下对比。两者均为 BF16、
梯度检查点开启、overlap_comm=false、无 CPU/NVMe offload。从全新 Adam 状态开始，
不跨阶段加载原 ZeRO-3 优化器；首轮各重复两次，另各运行一次预热后第二次更新。

| 指标 | ZeRO-3 | ZeRO-2 |
| --- | ---: | ---: |
| 首次更新平均时间（两次，秒） | 68.30 | 63.08 |
| 预热后第二次更新时间（秒） | 65.38 | 62.37 |
| 含预热两次更新的每卡最大 allocated（GiB） | 45.44 | 52.07 |
| 含预热两次更新的每卡最大 reserved（GiB） | 52.66 | 72.57 |

ZeRO-2 首次更新耗时减少 7.63%，预热后减少 4.60%。计时包含数据预处理与 optimizer，
不含模型加载、rollout、保存；最大样本长度仅 2,955 token。预热测试重复使用固定数据，
只用于性能测量，不属于正式 on-policy 训练或成功率评测。首次更新 loss 相对差 0.066%，
梯度范数相对差 3.54%；同一阶段两次重跑的 response logprob 完全一致，跨阶段不逐位等价。

22 项 CPU 测试通过。另在双 GPU 小型 BF16 网络上验证 ZeRO-2 checkpoint、独立模型导出、
新进程恢复全部 Adam / FP32 主权重 / RNG，以及恢复后的第二次更新与连续更新完全一致。
本次未验证完整 Qwen ZeRO-2 optimizer checkpoint 的保存恢复和新策略 rollout，也未覆盖
完整 32×8 轨迹批次或 8,192-token 压力测试。默认仍为 ZeRO-3、micro-batch=1；
可在新运行命令追加 `--zero-stage 2 --micro-batch-per-gpu 4`。

报告、源码快照、测量脚本位于
`$DUALSYS_STORE/runs/grpo-zero2-compare-20261205-131958/`，汇总为 `comparison.json`。
SwanLab [ZeRO-2 预热测试](https://swanlab.cn/@janechen525/simplevla-rl/runs/94da679798db117fcc7b)
及其余五个测量 run 的云端耗时均已读回核验。
