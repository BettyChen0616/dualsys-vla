# SimpleVLA / pinned P13 verl

> 本页保留历史实验与交接记录。2026-12-14 的从零安装、可迁移路径、两套分支和当前启动命令以[最新部署指南](../../docs/deployment/README.md)为准。当前 3090 代码已包含正式 RL、异步恢复与每5步评测；下文的“待实现/待适配”描述属于当时状态。

四卡正确性优先实现：FSDP1 DP4 + vLLM TP4 单 replica，GPU0–3。H1 agent/runtime 沿用原实现，native vLLM 只替换 token 运输。

```bash
cd /data/gaosy0/ju/code/dualsys-vla
bash simplevla/rl_verl/launch.sh --run-id qwen35-fa2-four-a800 --micro-batch-size 4 --total-steps 30
```

入口在验收证据、源代码指纹、数值配置和磁盘检查通过后运行。`--resolve-only` 只写配置；`--cpu-offload` 是原生阶段卸载，修改 micro/offload 需重新验收。此处不启用 FSDP CPUOffload 的逐 micro 梯度卸载。

- batch32 × rollout8，每轮完整256 episodes，32个环境滑动排队。数据固定840个 task-init，seed42、每epoch洗牌、drop_last，无动态补采。
- turn 展开；全局 mini256、每卡 micro4、FP32 master/梯度累计/通信，BF16前向；固定虚拟DP8/P13 mini划分。全对/全错组保留、advantage为0。
- LR5e-7，AdamW weight_decay0.01，clip1；PPOclip0.2/0.2、dualclip3，KL关闭；entropy仅作指标，系数0。
- rollout温度0.6、top_p1、top_k−1，8192上下文（prompt7424+response768）、最多6图、vLLM max_num_seqs32，32环境的模型请求进入单TP4队列。
- PI GPU0，SAM GPU1，EGL GPU2/3。每轮采样结束关闭工具/环境后才update；actor在rollout阶段卸载到CPU。
- 每个outer step保存可恢复FP32 checkpoint到 `~/ju/ckpt/rl-verl/<run-id>/`；新一代原子提交后删除上一代。日志、轨迹和SwanLab身份在 `dualsys-storage/runs/<run-id>/`。
- 同一SwanLab run按outer step记录 reward/entropy。第1、3及最后一步附加更新后TP4/FSDP概率检查。错误会停止，不以错误episode替代reward0。

环境是独立的 `dualsys-storage/envs/rl-verl-qwen35`（Python3.11.18），不再通过 `.pth` 引用 SFT 环境。Torch2.13.0+cu129、Transformers5.19.0、vLLM0.28.0+cu129 保持原版本。新增 FLA0.6.1 / fla-core0.6.1、causal-conv1d1.7.0、FlashAttention2.8.3.post2，使用 CUDA12.9 编译组件对齐当前 Torch ABI。部署版本见 `environment.freeze.txt`，关键依赖的实际文件哈希见 `environment/runtime-lock.json`；验收同时绑定 GPU 架构和驱动，入口检查真实 GDN/卷积路由，缺包或静默 fallback 会停止。FlashInfer 的 Python3.11 注解兼容补丁直接保存在独立环境中并纳入哈希。

全注意力使用 FA2，GDN 使用带反向的 FLA，卷积使用 causal-conv1d。FP32 master/梯度累计/通信和 BF16 模型计算保持不变；训练与 vLLM 的输出头都输出 FP32 logits，旧策略概率与 update 都在 FP32 中做温度缩放、log-softmax。旧概率与更新采用相同 DP/micro 分组和 padding 形状。未启用 remove-padding、模型 fused loss 或训练端 torch.compile。vLLM 使用已有配置开启 CUDA Graph、prefix cache、chunked prefill；每次权重更新后由 verl 原生逻辑清空缓存。

最后一个 outer step 在保存恢复分片时，直接从在训 FSDP 模型聚合并生成 BF16 safetensors，位于 `global_step_<N>/actor/huggingface/`。`inference_model.json` 指向该目录。保存过程仍需 CPU 接收和序列化权重，但不需要事后读盘合并 FSDP 分片。中途 checkpoint 仍保留 FP32 模型和优化器状态。

快速探测使用 batch8 × rollout4、micro4、max_num_seqs32：

```bash
bash simplevla/rl_verl/launch.sh --run-id qwen35-fast-probe --batch-size 8 --rollout-n 4 --micro-batch-size 4 --total-steps 1 --resolve-only
bash simplevla/rl_verl/acceptance/run_fast.sh qwen35-fast-probe
```

`run_fast.sh` 验证真实多模态冻结观测上的 kernel 前反向、HF/verl、micro1/4 各自对应的独立 HF 梯度、四卡更新、训推概率、权重同步和推理权重逐张量一致性；跨 micro 的 BF16 差异另作诊断，不能把不同 padding 形状视为完全相同的浮点策略。测试中的更新使用受控 advantage，不代表新的真实环境奖励评测。在线训练仍要求单独的 G1–G4 证据封存，快速探测不会绕过验收入口。结果以对应运行目录 `acceptance/` 的 JSON 为准。

参考仓 `../VLN` 和 `../SimpleVLN` 保持不变；改动位于本入口和 `../verl-simplevla`。已提交的旧 run 有配置与源码指纹保护，不能用新 kernel 配置覆盖续训。另一台 H200 的补丁未直接访问；此处的 FA2 二进制编译目标是 A800/SM80，H200 部署需重新编译并跑同样的数值验收。

正式6 step实验使用batch32 × rollout8、micro4，每轮256条轨迹；batch8 × rollout4仅用于快速探测。正式实验对齐已评测的 `p13-h1-four-a800` 前6步数据顺序、初始状态、生成种子和指标口径，并在最终 checkpoint 提交、HF 权重生成后串行评测 LIBERO-160 和冻结 CaPtain Pro-800：

```bash
bash simplevla/rl_verl/run_experiment.sh qwen35-fa2-32x8-six-step-20261207
```

本次实验经授权临时使用300 GB项目上限，默认入口仍为270 GB；两者均保留20 GiB余量检查。评测计划、状态和汇总写入该 run 的 `evaluation/`；沿用 H1 v4、20 turn、普通400/长任务600控制步、600秒预算，严格成功率按终止时成功统计。评测使用 GPU0–3；完整960条有效结果才标记完成。

正式实验入口在启动前核验全部192组/1536条任务初始状态和基准记录中的生成种子，并在每轮rollout前再次检查32组顺序。`baseline_alignment.json`记录逐轮对齐证据；独立SwanLab run按相同outer step记录曲线。改变算子和micro后，轨迹与优化步数可随策略输出变化，不要求数值曲线相同。


## 从已提交的 step 6 续训到 step 30（2026-12-07）

本次使用专用入口 `continuation/launch.sh`，保持 batch32 × rollout8、micro4、GPU0–3 和原数值内核。GPU4–5 上正在进行的 step6 评测独立运行。

```bash
bash simplevla/rl_verl/continuation/launch.sh --accept
bash simplevla/rl_verl/continuation/launch.sh
```

普通 step 只调用原生 verl 的内存权重同步，不落盘保存模型或优化器。第10、20、30步先完整保存 FP32 模型、Adam、scheduler、各 rank 与 driver 的 RNG、StatefulDataLoader、outer step 和 optimizer step，并从在训模型导出 BF16 HF 权重；逐文件校验和 fsync 后原子发布恢复点。新恢复点提交成功且旧评测已结束，才删除上一份恢复点：6→10→20→30。旧训练日志、轨迹和评测报告均保留。

每次恢复点提交后暂停训练，在 GPU0–3 串行评测冻结 LIBERO160 和 CaPtain LIBERO-Pro800。评测进程使用19500/19514/19521端口，训练 actor 暂存 CPU、原生 rollout 引擎休眠。960条全部有效并退出评测服务后恢复训练；评测失败则保留可恢复断点并停止，不跳过评测。评测前后核验 RNG 和 sampler 未被改变。

磁盘按300GB项目配额、10GiB文件系统余量约束；物理预分配60GiB给下一份完整恢复点，保存时按已实际写出的块释放预留文件，避免训练期间被其他文件抢占。新恢复点替换旧恢复点后为下一次保存重新预留，step30完成后释放剩余预留。

续训从 native FP32/Adam 分片加载，不能使用 BF16 HF 权重替代恢复。验收验证 parent 的原 G1–G4 数值实现和依赖完全未变，再单独验证新恢复/存储/评测编排、完整恢复、内存同步和驻留训练进程下的两条环境轨迹。采样器在step7–30与连续训练对齐（每epoch26步）。SwanLab沿用原run，曲线从step7续接；`completed_step`与`recoverable_step`分开记录。

运行目录：`dualsys-storage/runs/qwen35-fa2-32x8-step6-to30-20261207/`。评测分别位于 `evaluations/step-000010`、`step-000020`、`step-000030`；恢复点位于 `~/ju/ckpt/rl-verl/qwen35-fa2-32x8-step6-to30-20261207/`。失败后不要覆盖已完成但尚未落盘的step指标，应先保留失败attempt再从最近完整恢复点重试。
