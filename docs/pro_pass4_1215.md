# 2026-12-15：Qwen3.5-2B 第一轮 RL30 的 PRO 难度过滤

起点为 `Janechen525/dualsys-vla-qwen35-2b-grpo` revision
`138ed91ddbf1499361417bc2c4f00d089e10b216` 的 `step-000030`；不使用第二轮运行中权重。
`model.safetensors` SHA256 为 `42f45864d4f50371d0c8c798785f0f0136cb61c661f539484fc60a20497365fb`。
只做推理和任务筛选，不更新参数。

## 范围与成功口径

- `{spatial,object,goal,10}` × `{swap,object,lan,task}` × 10 task × seed 11–49。
- 160 个任务设置、6,240 个 task×seed 组、24,960 次有效尝试。
- 每组固定原始初态和环境 seed，4 次尝试使用不同的策略采样 seed。
- 温度 0.6、top_p=1、top_k=-1、关闭 thinking；H1 / framework v4 / protocol v1。
- 每条最多 20 turn；短任务 400 控制步，所有 `libero_10_*` 为 600 步；墙钟 600 秒。
- `valid=true && success_at_stop=true` 计为成功。必须收齐 4 次有效尝试；保留成功 1–3 次的组，排除 0/4 和 4/4。
- 基础设施失败最多尝试 3 次，同一个 sample 重试保持策略随机种子；失败不计作有效策略尝试。
- 完整遍历 seed 11–49，成功后也不提前跳过该组剩余 sample；这不是成功配额式 SFT 采集。

## GPU 与进程

物理 GPU 4 为 Qwen vLLM TP1，GPU 5 为 SAM3 + π0.5，环境在 4/5 各 16 槽，共 32 并行。
vLLM 同时序列上限 32，显存比例 0.60，FA2、FP32 head。
端口为 vLLM 19700 / SAM 19714 / π0.5 19721。
仅使用 4/5，不触及 GPU 0–3 的在线 RL 和评测。

本机独立代码目录 `/data/gaosy0/ju/code/pro-pass4-1215`；运行目录：
`/data/gaosy0/ju/code/release-1214/store/runs/qwen35-2b-rl30-pro-pass4-gpu45-20261215`。

## 冻结初态与评测隔离

复用已经完成 160-task 严格 BDDL/物理验证的 `pro1600-bank`。
`prepare_pro` 从冻结 contract 还原完整 6,240 组，而不是直接使用去重后的 6,235 行采集表。
候选中 5 个初态与既有评测集的状态哈希重叠：仍参加难度测量，但不进入 `rl_train.tsv`。
排除采用状态哈希；普通 LIBERO 的 init40–43 规则不适用于 PRO seed40–43。
每条 worker 重新核对冻结状态哈希、任务顺序、BDDL 哈希，使用已验证的场景 guard。

## 启动与恢复

先配置 A800 环境、初态库、Qwen / SAM / π0.5 资产，参考 [部署文档](deployment/README.md)。
提供硬件 JSON，字段沿用 `simplevla/rl/configs/two_a800.json`，显式设置
`samples_per_group=4`、`parallel=32`、`temperature=0.6`、`plan_gpu="4"`、
`sam_gpu="5"`、`pi_gpu="5"`、`render_gpus="4,5"` 及对应绝对路径和独立端口。

```bash
"$RPENT_PY" -m simplevla.rl.prepare_pro \
  --bank /absolute/path/pro1600-bank \
  --checkpoint /absolute/path/step-000030 \
  --config /absolute/path/hardware.json \
  --validation /absolute/path/rl840/evaluation/libero_pro800.tsv \
  --policy-version qwen35-2b-first-rl30-138ed91 \
  --out /absolute/path/new-run
cd /absolute/path/new-run/source_snapshot
"$RPENT_PY" -u -m simplevla.rl.collect \
  --config ../settings.json --manifest ../manifest.tsv --out ../collection
```

环境变量需要配置 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、本机 EGL vendor 库、
`CUDA_VISIBLE_DEVICES=4,5`，并将冻结源码和 RPent 加入 `PYTHONPATH`。
同一冻结源码、配置、manifest 和命令可恢复；按 group/sample/seed/policy/初态哈希校验，
跳过已有有效 sample。并发启动由 collector 文件锁拒绝。不要更改运行中的源码和配置。

## 产物和存储

- `collection/status.json`：已完成尝试、成功数、mixed / all_success / all_failure / incomplete。
- `collection/groups.jsonl`：每组的四次结果、随机种子、轨迹路径、RL eligibility。
- `collection/selected_mixed.tsv`：难度满足 1–3/4 的所有组。
- `collection/rl_train.tsv`：再排除评测状态哈希的训练候选。
- `source_manifest.json`、`preflight.json`：冻结源码、权重和初态校验。
- 保留压缩轨迹、生成记录、观察图像；不录制视频。按本机 RL 样本估算约 6–10 GiB，
  保留 10 GiB 物理空闲下限；实际取决于轨迹长度。

筛选仅产生新的训练候选清单，不覆盖 RL840。旧轨迹不作为后续 GRPO 的 on-policy rollout。
