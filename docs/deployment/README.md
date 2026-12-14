# 从零配置与完整实验流程

2026-12-14，北京时间。下列命令从仓库根目录执行。先阅读 [3090](3090.md) / [A800](a800.md) 分工；采集、SFT、RL 分阶段使用 GPU，不要同时启动重叠的实验。

## 1. 源码与环境

系统需要 Linux x86_64、Git/Git LFS、Python3、C/C++ 编译工具、支持 CUDA 12.9 的 NVIDIA 驱动，以及可用的 NVIDIA EGL。先记录 `nvidia-smi`、`nvidia-smi topo -m`、`free -h`、`df -h`；驱动或 EGL 有问题先修复。大文件盘建议至少预留 300 GiB，再按采集视频和保留 checkpoint 数量增加。

```bash
git clone --branch release/3090 https://github.com/BettyChen0616/dualsys-vla.git
# A800 改为 --branch release/a800；不要在正在运行的 checkout 上切换分支。
cd dualsys-vla
export DUALSYS_ROOT="$PWD"
export DUALSYS_STORE=/absolute/path/to/dualsys-storage
export TZ=Asia/Shanghai
export NO_PROXY=localhost,127.0.0.1,::1
export no_proxy="$NO_PROXY"
python3 scripts/deploy/bootstrap.py
bash scripts/deploy/install_envs.sh tools
export PATH="$DUALSYS_STORE/envs/tools/bin:$PATH"
export HF_HOME="$DUALSYS_STORE/cache/huggingface"
export OPENPI_DATA_HOME="$DUALSYS_STORE/cache/openpi"
hf auth login
bash scripts/deploy/install_envs.sh rpent
bash scripts/deploy/install_envs.sh openpi
bash scripts/deploy/install_envs.sh train
# 仅 A800 复训 SFT554 时需要独立 SFT 环境
if [[ "$(cat deployment/default-profile)" == a800 ]]; then bash scripts/deploy/install_envs.sh sft-a800; fi
```

`bootstrap.py` 按固定提交浅拉取全部子模块，并从仓库内 bundle 恢复 `code/verl`、应用本硬件补丁；已有目录版本不一致时停止，不覆盖本地修改。下载中断后可重复运行。用 `git submodule status` 检查 8 个仓库，行首为空格表示与提交一致。它不加载 CUDA。也可先 `git submodule update --init --recursive`，但仍需 bootstrap 恢复 verl。安装 RPent 时生成本地 file URL override，RLinf/LIBERO/SAM 等依赖均取自本仓库下面，不克隆到旧机兄弟目录。

不同任务使用独立环境。`$DUALSYS_STORE/envs/rpent` 用于仿真/SAM；`openpi/.venv` 用于官方 π0.5；`$DUALSYS_STORE/envs/train` 用于 Qwen 推理与训练。RPent 的 torch 2.7.1 / NumPy1 与训练的 torch2.13 / NumPy2 不混装。两个 profile 的训练依赖由 `deployment/train-requirements.txt` 和对应的 `deployment/train-{3090,a800}.txt` 共同确定。版本依据见 [3090 实装记录](../../deployment/3090-runtime-versions.json) 和 A800 `simplevla/rl_verl/environment.freeze.txt`。后者是历史快照，不应直接向 RPent 环境安装。

新机器安装命令尚未替代实机验收。如果固定 wheel 不可访问，使用相同版本、相同校验值的镜像/缓存；不要静默升级 Torch、vLLM 或 Transformers。Git/HF/编译下载需要可用网络；代理按目标机设置，token 只在交互终端输入。

### 编译 Qwen3.5 算子

3090 使用已有的 SM86 构建工具，它下载带 SHA256 的 CUDA12.9 编译组件，在独立 overlay 中编译，训练基础环境只读：

```bash
python3 -m simplevla.sft.kernels.prepare \
  --root "$DUALSYS_STORE/envs/train-kernels" \
  --base-python "$DUALSYS_STORE/envs/train/bin/python" \
  --uv "$DUALSYS_STORE/envs/tools/bin/uv" --jobs 4
export TRAIN_PY="$DUALSYS_STORE/envs/train-kernels/venv/bin/python"
export CUDA_HOME="$DUALSYS_STORE/envs/train-kernels/cuda-12.9"
```

不要在发布安装时加 `--qwen-only-fa2`，使用完整 FA2 构建。A800 使用目标机 CUDA12.9 toolkit 和 SM80：

```bash
export CUDA_HOME=/absolute/path/to/cuda-12.9
bash scripts/deploy/install_envs.sh kernels-a800
export TRAIN_PY="$DUALSYS_STORE/envs/train/bin/python"
```

两者均启用 FA2 2.8.3.post2、FLA/fla-core 0.6.1、causal-conv1d 1.7.0。构建成功还需前向、反向和真实路由验收；不要复制另一架构的 `.so`。新机器单独生成 runtime lock，不沿用仓库中的旧机器哈希。

## 2. 下载模型、资产与数据

先确认账号可读取三个私有仓库。SFT554 数据和 RL840 用于两种硬件，4B checkpoint 只用于复现 A800 的 RL 起点。请让仓库所有者向同事授予读取权限，每人用自己的账号登录。SAM3 另需在模型页申请访问。下载命令锁定了本次验证的版本。

```bash
"$DUALSYS_STORE/envs/rpent/bin/libero-download-assets" --skip-existing
"$DUALSYS_STORE/envs/rpent/bin/liberopro-download-assets" --skip-existing
hf download facebook/sam3 sam3.pt --local-dir "$DUALSYS_STORE/models/sam3"
export PI_CHECKPOINT="$(openpi/.venv/bin/python -c 'from openpi.shared import download; print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))')"

# 3090 选 2B；A800 选 4B；单卡小模型实验可选 0.8B。
case "$(cat deployment/default-profile)" in
  3090) BASE=Qwen3.5-2B ;;
  a800) BASE=Qwen3.5-4B ;;
esac
hf download "Qwen/$BASE" --local-dir "$DUALSYS_STORE/models/$BASE"

hf download Janechen525/dualsys-vla-sft554 --repo-type dataset \
  --revision 059828da068cd7802e748ff453c02d697c25ed64 \
  --local-dir "$DUALSYS_STORE/data/sft554"
"$DUALSYS_STORE/envs/train/bin/python" "$DUALSYS_STORE/data/sft554/materialize.py"
hf download Janechen525/dualsys-vla-rl840 --repo-type dataset \
  --revision 740a98ede5ae937eff55fb895618560b9feab570 \
  --local-dir "$DUALSYS_STORE/data/rl840"
CUDA_VISIBLE_DEVICES='' "$DUALSYS_STORE/envs/rpent/bin/python" \
  "$DUALSYS_STORE/data/rl840/verify_tasks.py"
```

下载后保留 HF snapshot/revision、SHA256SUMS 和模型哈希。SFT554 的物化脚本验证压缩包、所有图像，生成 `train.local.jsonl`，不要直接训练含相对图像路径的 portable `train.jsonl`。

A800 可直接下载已训练的 H1 4B 起点；3090 使用自己训练的 2B checkpoint，或单独复制已有 SFT756 epoch4 权重：

```bash
# 仅在使用该 4B 起点时下载。
hf download Janechen525/dualsys-vla-qwen35-4b-sft554 \
  --revision caa6410a2b3281b8d2938da9c4712a281f47ccfa \
  --local-dir "$DUALSYS_STORE/models/qwen35-4b-sft554"
```

## 3. 生成本机配置

以下 3090 示例先把 `--rl-model` 指向将要使用的 SFT checkpoint。生成配置不会训练或加载模型；正式验收前该路径必须包含完整模型和 processor。

```bash
python3 scripts/deploy/configure.py --profile 3090 \
  --store "$DUALSYS_STORE" --cuda-home "$CUDA_HOME" --train-python "$TRAIN_PY" \
  --pi-checkpoint "$PI_CHECKPOINT" \
  --rl-model "$DUALSYS_STORE/ckpt/sft-3090/checkpoint-REPLACE" \
  --sft-data "$DUALSYS_STORE/data/sft554/train.local.jsonl" \
  --allow-legacy-task-holdout
source .local/deployment/env.sh
```

A800 改成 `--profile a800`，`--rl-model "$DUALSYS_STORE/models/qwen35-4b-sft554"`；base 默认自动选 4B。使用自己的新数据时传真实 `--sft-data` 并去掉 `--allow-legacy-task-holdout`。该开关只复现 SFT554 已公布的 LIBERO90 任务级保留集例外；**绝不允许 LIBERO160 的初态 key/hash 泄漏**，默认关闭。数据集变化或 checkpoint 选好后，以新 `--out .local/<name>` 生成新的冻结配置，避免覆盖已运行实验。

生成的 `env.sh`、`sft.json`、`rl.json`、`collection.json`、`screening.json` 在 `.local/`，不提交 Git。路径集中可审阅；`configure.py` 不修改模型或下载资产。

## 4. 数据合成

当前主入口采集 LIBERO-PRO 的 16 suite / 160 task，目标 1,600 条独立成功，不是 1,600 次尝试。H1、20 turn、短400/长600步、600秒；Qwen27 temperature0、thinking=false。LIBERO 原始130任务采集入口仍在 `simplevla/sft/collect.py`，历史详细协议见 [数据交接](../data_sft_handoff.md)；不要把两类数据的 seed/任务清单混用。

```bash
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --local-dir "$DUALSYS_STORE/models/Qwen3.8-27B"
python3 scripts/deploy/assets.py verify-teacher --host-config "$DUALSYS_DEPLOYMENT/collection.json"
export PRO_BANK="$DUALSYS_STORE/data/pro1600-bank"
python3 scripts/deploy/assets.py pro-sources --bank "$PRO_BANK"
"$RPENT_PY" -m simplevla.sft.pro_data --bank "$PRO_BANK" \
  --exclusion-manifest docs/collection_pro1600/captain-pro800-state-hashes.json
"$RPENT_PY" -m simplevla.sft.pro_physics_check --bank "$PRO_BANK"
# 真环境 smoke 生成本机 front/wrist 帧；在指定空闲渲染卡执行。
case "$DUALSYS_PROFILE" in
  3090) RENDER_GPU=4 ;;
  a800) RENDER_GPU=2 ;;
esac
CUDA_VISIBLE_DEVICES="$RENDER_GPU" MUJOCO_EGL_DEVICE_ID="$RENDER_GPU" "$RPENT_PY" -m simplevla.sft.pro_smoke \
  --bank "$PRO_BANK" --out "$DUALSYS_DEPLOYMENT/runtime-smoke"
"$RPENT_PY" -m simplevla.sft.collect_pro --bank "$PRO_BANK" \
  --out "$DUALSYS_STORE/runs/pro1600" --host-config "$DUALSYS_DEPLOYMENT/collection.json" \
  --pilot-attempts 16
# 检查试采后，原命令去掉 --pilot-attempts 16，从同一个 journal 接着采。
```

试采前可用同一条 collect_pro 命令将 `--pilot-attempts 16` 替换为 `--prepare-only`，先验证冻结的教师、状态和源码，不启动服务。渲染示例适用于 EGL 设备编号与物理卡一致的主机，容器内有重映射时请按实际 EGL 编号设置。A800 smoke 使用空闲 GPU2，collection 默认 planner0、工具1、环境2/3，共32槽位，须目标机压测。3090 使用 GPU0–4 共16槽位，不使用 GPU5。slot 是滑动队列，一条结束即补位。

保留 seed1–10 和 CaPtain800 的实际状态哈希；先11–20，再21–49补采。`accepted.jsonl` 只收 strict success + 最终stop + 完整图像/参数/视频 + 无协议错误的候选；曾达到成功但最终没有正确stop不入选。`status.json`、`coverage.json`、`journal.jsonl`、原始 MP4 和轨迹用于分析，基础设施故障单列。候选仍需要检查可见证据和推理合理性。详见 [数据契约](../collection_pro1600/README.md)。

## 5. 整理数据与全参 SFT

新采数据使用统一导出；多个 teacher 的 accepted 索引可同时传入：

```bash
"$RPENT_PY" -m simplevla.sft.prepare_accepted \
  --indices "$DUALSYS_STORE/runs/pro1600/accepted.jsonl" \
  --bank "$PRO_BANK" --validation "$DUALSYS_STORE/data/rl840/evaluation/libero160.tsv" \
  --out "$DUALSYS_STORE/data/sft-new"
```

输出 JSONL、去重图像、源轨迹索引、评测清单和审计报告。审核重点：有效的子任务推进/恢复、正确stop、SAM→move_to坐标、重复无进展片段；不要根据未来图像修改过去决策。已有 SFT554 可跳过新采/导出。

生成对应 `sft.json` 后，先在 CPU 审核所有样本的图像、模板、长度和监督 mask，再启动训练：

```bash
CUDA_VISIBLE_DEVICES='' "$SFT_PY" scripts/deploy/audit_sft.py --settings "$DUALSYS_DEPLOYMENT/sft.json"
"$RPENT_PY" -m simplevla.sft.night_pipeline --settings "$DUALSYS_DEPLOYMENT/sft.json"
```

A800 使用两卡 ZeRO-3、每卡 micro=1、累积 3、AdamW Torch 和独立 SFT 环境。3090 使用 2B 四卡 ZeRO-2。两种配置均逐轮评测 LIBERO160。以配置中的 `epochs` 调整，启动后不要改变冻结配置。每轮保存推理权重，只保留最新optimizer用于恢复；没有自动续接其他实验。暂停用配置 `stop_files` 中的 STOP 文件，确认状态为 paused 后移除该文件，用同一命令续跑。训练权重在 `$DUALSYS_STORE/ckpt/sft-<profile>/`；日志、`metrics.jsonl`、`epoch-*.json`、`eval-epoch-*` 见配置 `out`。

SFT554→2B/4B 的模板、tokenizer必须分别审核，不能沿用另一尺寸 token audit。当前 loader 默认拒绝 LIBERO90 保留任务；SFT554的显式例外只影响任务级规则，状态级评测隔离保持不变。

## 6. 难度过滤

使用选定 SFT 权重冻结 pass@4：130task × 50初态 × 4生成，共26,000次尝试；四个主suite完成后再采LIBERO90。0/4和4/4不入mixed集合；保留1–3/4，再从RL清单排除init40–43和评测hash。

```bash
"$RPENT_PY" -m simplevla.rl.prepare \
  --checkpoint /absolute/path/to/chosen-sft-checkpoint \
  --policy-version my-sft-checkpoint-ID \
  --validation "$DUALSYS_STORE/data/rl840/evaluation/libero160.tsv" \
  --rollout-config "$DUALSYS_DEPLOYMENT/screening.json" \
  --out "$DUALSYS_STORE/runs/pass4-new"
cd "$DUALSYS_STORE/runs/pass4-new/source_snapshot"
"$RPENT_PY" -m simplevla.rl.collect --config ../settings.json \
  --manifest ../manifest.tsv --out ../collection
cd "$DUALSYS_ROOT"
```

产物为 `selected_mixed.tsv`、`rl_train.tsv` 和逐组统计；用同一冻结源码/命令恢复。筛选的旧轨迹不能作为新策略的on-policy rollout。**当前 verl 复现配置固定 RL840 的 SHA256 和840行**：可直接使用固定版本的 RL840；新筛出的不同规模/内容需在新实验中更新 dataset/contracts 的冻结检查与采样器验收，不得只重命名新文件替换旧manifest。`simplevla/rl/` 的历史两卡训练数值契约不同，不是当前四卡GRPO的推荐入口。

## SwanLab 登录与统一结果表

A800 和 3090 的正式 RL 实验都使用原账号 `janechen525`，workspace 为 `janechen525`，项目为 `simplevla-rl-verl`。[打开统一实验表](https://swanlab.cn/@janechen525/simplevla-rl-verl)。每个新 run ID 对应独立的一行，同一次实验断点续训沿用本地 `swanlab_identity.json` 中的实验 ID。

安装训练环境并加载本机 `env.sh` 后执行以下命令。使用原账号的 API key，在交互提示中输入。凭据由账号持有人另行配置，不进入 GitHub 交接包。已有正确登录时直接运行检查即可。

```bash
"$TRAIN_PY" -m swanlab login --relogin --host https://api.swanlab.cn
"$TRAIN_PY" -m simplevla.rl_verl.swanlab_tracking
```

检查会认证当前用户名并读取既有项目，不创建测试实验。输出应包含 `account=janechen525`、`project=simplevla-rl-verl` 和 `passed=true`。正式启动也会执行同一检查。未登录、登录了其他账号、项目不可访问或项目名被修改时，启动会报错并给出登录命令。先排除终端中旧的 `SWANLAB_API_KEY`，它可能覆盖本地登录凭据。CLI 登录与凭据优先级参见 [SwanLab 登录说明](https://docs.swanlab.cn/en/api/cli-swanlab-login.html) 和 [OpenAPI 说明](https://docs.swanlab.cn/en/guide_cloud/experiment_track/use-openapi.html)。

在项目的实验表中选择这些指标的最后值，就能并排查看两种机器的实验结果。成功率采用 0–1 数值，每项同时记录分母与成功条数。

| 表格列 | 含义 |
| --- | --- |
| 实验名称 | 命令中的 run ID，建议包含硬件及日期 |
| `training/global_step` | 已完成的外层训练 step |
| `rollout/reward_mean` | 训练 rollout 的平均 reward |
| `actor/entropy` | 训练 entropy |
| `eval/step` | 最近一次完整评测的 step |
| `eval/libero160/successes` | LIBERO160 严格 stop 成功数 |
| `eval/libero160/success_rate` | LIBERO160 成功率 |
| `eval/libero160/valid` | LIBERO 有效评测条数，应为 160 |
| `eval/pro800/successes` | PRO800 严格 stop 成功数 |
| `eval/pro800/success_rate` | PRO800 成功率 |
| `eval/pro800/valid` | PRO 有效评测条数，应为 800 |

评测未完成时不上传该轮成功率，尚未做 PRO 的实验对应列留空。旧实验里没有上传的评测列也会留空，可以从历史报告查到原始值。新日志代码会在每个运行目录生成 `results.csv`，逐 step 合并 reward、entropy 和已完成评测结果，便于下载和复核。同一轮评测补跑成功后可补传结果，已经登记上传的结果不会再次发送。SwanLab 项目表用于跨机器、跨实验比较，本地 CSV 用于逐 step 查看单次实验。

## 7. GRPO 验收、训练与恢复

本节代码块仅供 3090。**A800 请跳到 [四卡验收与启动](a800.md#验证并启动-grpo)**。先为实际选择的 SFT checkpoint 生成新配置并 source。四卡必须空闲；登录只保存本地凭据：

```bash
"$TRAIN_PY" -m swanlab login --relogin --host https://api.swanlab.cn
"$TRAIN_PY" -m simplevla.rl_verl.swanlab_tracking
# 冻结本机依赖与真实算子路由，不复制仓库中的旧 runtime-lock。
"$TRAIN_PY" -m simplevla.rl_verl.runtime --freeze
# 3090：先解析，再以完全相同的32×8/micro1/30step配置验收。
bash scripts/deploy/rl.sh --run-id grpo30-new --batch-size 32 --rollout-n 8 --total-steps 30
bash scripts/deploy/rl.sh --run-id grpo30-new --batch-size 32 --rollout-n 8 --total-steps 30 --accept
bash scripts/deploy/rl.sh --run-id grpo30-new --batch-size 32 --rollout-n 8 --total-steps 30 --launch
```

验收包含2/4/6图运输、FP32参考、FSDP梯度、TP4概率与更新、权重同步、工具环境、保存/恢复。32×8必须用32×8证据，不能拿8×4替代。每个stage日志在 `runs/<run-id>/acceptance/`；失败先检查对应log，使用新run目录重验，不伪造gates。

RL指标记录到 SwanLab `simplevla-rl-verl`，横轴outer step。30step实验的输入、源码、环境、硬件、采样器均冻结；新机器/新checkpoint/新micro需要新验收。断点恢复使用同一配置、run-id和最新已原子提交的恢复点；重复训练命令自动恢复，HF推理目录不含完整optimizer/RNG。不要删除正在写盘的临时恢复目录。

3090每5步自动评测LIBERO160，评测结束继续训练；PRO800单独做，保持原CaPtain800起点。A800 每步异步写恢复点，只保留最新一份。每 5 步评 LIBERO160，最终步再评 PRO800，详见 [A800 手册](a800.md)。

## 8. 独立评测与交接产物

服务入口 `simplevla.eval.serve`；评测入口 `simplevla.eval.evaluate`。先冻结PRO800的原始状态，不能拿PRO1600的eval清单替代：

```bash
"$RPENT_PY" -m simplevla.eval.captain_pro \
  --reference-tsv "$DUALSYS_STORE/data/rl840/evaluation/libero_pro800.tsv" \
  --out "$DUALSYS_STORE/data/captain-pro800"
```

支持 RL840 包的六列清单，也兼容 CaPtain 的原始 TSV。脚本按官方固定版本恢复文件路径、指令和 SHA256，逐条核验数组。800 条中包含官方用 17–19 替换的 5 个起点。保留 `manifest.tsv` 与 `contract.json`，两个文件应属于同一份状态库。

示例使用独立的两个终端。两边都先在仓库根目录加载同一份 `env.sh`。为每个模型指定新的日志和评测目录。第一个终端启动本机服务，`PLANNER` 指向 SFT checkpoint 或导出的 HF 目录，其中含模型、分词器和 processor。

```bash
PLANNER=/absolute/path/to/checkpoint-or-huggingface-directory
"$RPENT_PY" -m simplevla.eval.serve --strategy harness --model planner-h1 \
  --qwen-checkpoint "$PLANNER" --vllm-python "$VLLM_PY" --qwen-gpus 0,1 \
  --openpi-root "$OPENPI_ROOT" --pi-checkpoint "$PI_CHECKPOINT" --pi-gpus 3 \
  --sam-checkpoint "$SAM_CHECKPOINT" --sam-gpu 3 --gpu-memory-utilization 0.75 \
  --max-num-seqs 16 --max-model-len 8192 --flashinfer-py311-overlay \
  --logs "$DUALSYS_STORE/runs/eval-final/services"
```

看到 `Services ready.` 后，在第二个终端依次运行两个评测。只检查计划时，可以给两条 `evaluate` 命令分别加 `--dry-run`，此时无需启动服务。

```bash
EVAL_DIR="$DUALSYS_STORE/runs/eval-final"
BANK="$DUALSYS_STORE/data/captain-pro800"
eval_args=(--policy harness --model planner-h1 --harness-version 4 --behavior-profile h1
  --parallel 16 --render-gpus 2 --max-turns 20 --max-steps 400 --long-max-steps 600 --episode-seconds 600)
"$RPENT_PY" -m simplevla.eval.evaluate --dataset libero "${eval_args[@]}" \
  --manifest "$DUALSYS_STORE/data/rl840/evaluation/libero160.tsv" --out "$EVAL_DIR/libero160"
"$RPENT_PY" -m simplevla.eval.evaluate --dataset libero-pro "${eval_args[@]}" \
  --manifest "$BANK/manifest.tsv" --initial-state-bank "$BANK" --out "$EVAL_DIR/pro800"
```

分别检查两个目录的 `summary.json`。有效回合应为 160 和 800，成功采用 `success_at_stop`。结束后在第一个终端用 Ctrl+C 关闭服务。更多选项见 [eval README](../../simplevla/eval/README.md)。如需批量评测多个 checkpoint，可用 `simplevla.eval.checkpoint_queue`。

交接保留：代码tag、硬件profile、本机配置、真实runtime lock、模型revision/hash、数据与评测manifest/hash、验收记录、SwanLab run链接、最新原生恢复点及HF导出。历史文档中的绝对路径仅用于查证原实验，不作为新机默认路径。
