# 006 · Lento × π0.5 开发计划

2026-12-15 · 待审阅 · 首版范围为 LIBERO / LIBERO-PRO

**建议保留 Lento 的五个原语，只增加 `robo.vla`。** 高层模型继续写 Python cell。几何控制和 π0.5 共用一个环境、一份步数预算和同一套观测、地图、历史与终止逻辑。每个 cell 结束后由主模型看新画面，决定继续、纠偏或结束。首版关闭异步 Observer，省去单独的 `assess` 调用。

## 接口变化

| H1 | 新接口 | 使用约定 |
|---|---|---|
| `sam` | `ground` | 查询目标表面点。首选 Molmo，地图分割独立保留。 |
| `move_to` | `move_pose`、`move_delta`、`set_gripper` | 绝对定位、相对纠偏、开合夹爪分开。Molmo 版 `move_pose(target=…)` 内部定位，无需先调 `ground`。偏移用世界坐标系、米。 |
| `vla(instruction, duration_s)` | `robo.vla(instruction, max_steps=40, explanation=None)` | 40 是单次调用的建议默认上限，单位为物理控制步。策略只接收语言、双路 RGB 和本体状态。 |
| `stop` | `finish` | 沿用原生判定。环境成功可自动结束，提前声明成功返回 `task_not_complete` 并继续。 |

## RPent 已有的 VLA 能复用到哪一步

- [LIBERO 工具][tools]已有抓取 `pi0_pick` 和接触操作 `pi0_doubled`。前者带抓取判断，后者的语言指令循环可以借用。两者的 `_vlm_chunk` 整段下发动作，调用方无法在段内逐步控制。
- [RoboLab 的 `pi05_act`][act] 最适合做执行模板，默认取前 5 步并逐步检查取消和终止。保留循环，用 LIBERO 的 7 维动作替换 DROID 的 8 维动作，去掉 DROID 的夹爪二值化。
- [RPent 的 π0.5 客户端][rpc]支持 LIBERO，走 RPC。首版沿用 [DualSys 的官方 OpenPI WebSocket 客户端][ws]和冻结的 `pi05_libero` 权重，便于单独评估接口变化。两套服务协议不同。

## 开发与验收顺序

1. **跑通原版 Lento。** 从 `release/a800@cdc3fa43` 开分支，独立固定 [RPent Lento][base] 到 `code/rpent-lento`。保留 H1 的 `rpent/`。用独立 Python 环境验证 Molmo、地图服务及固定初态，先录一条五原语基线。
2. **接入第六个原语。** 在 [robot_spec.py][spec] 接通模型生命周期，在 [surface.py][surface] 注册工具并更新 `prompts.py`，解除默认禁用 VLA 的限制。新增 `lento/vla.py`，每次读取最新原始观测，最多执行 5 步再预测。复用 `_step_env`、逐步回调和动作收尾。回执只报步数、调用次数和退出原因，`completed` 仅表示调用正常返回。
3. **通过边界测试。** 同一帧对拍双路图像、8 维状态与固定动作输出。预算 23 步应执行 `5+5+5+5+3`，第 17 步终止就停在 17，截断不计成功。超时或取消后断开旧连接，丢弃迟到响应。验证空抓后能看见新图，执行 `vla → 几何纠偏 → vla` 时夹爪状态连续、旧动作不续播。
4. **配对验证后再采集。** 建议先用同一 Qwen 27B、同一初态和相同预算，对比原版五原语与加入 VLA 后的六原语。四个 suite 各选 2 个任务，seed 11、12，共 16 对。记录原生成功、实际步数、模型调用数与耗时，复盘恢复轨迹。小样本只验收闭环。上游 Lento 禁用 `--explore`，通过后从评测循环导出模型实际看见的上下文、图像、cell 和回执做 SFT，再接难度过滤与 GRPO。

**审阅重点**　建议先固定现用 OpenPI 后端、每次默认 40 步、沿用 Lento 自动终止。自动终止会改变 H1 必须显式 `stop` 的计分条件，单列环境曾成功与显式结束，避免把判分差异当作能力提升。

依据为本地 `lento_pi05_harness_design_v1.html` 与 [Lento 1.0 论文](https://arxiv.org/abs/2612.18627)。当前仅建立分支、固定依赖和提交方案，以上验收尚未执行。

[base]: https://github.com/RLinf/RPent/tree/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f
[tools]: https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/robots/libero/tools.py#L128-L332
[act]: https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/robots/robolab/toolkit.py#L139-L166
[rpc]: https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/components/models/openpi/client.py#L218-L266
[ws]: https://github.com/BettyChen0616/dualsys-vla/blob/cdc3fa43e69ebf9538e7339d59403e0897c8bd2c/simplevla/harness/runtime.py#L79-L130
[spec]: https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/robots/libero/robot_spec.py#L484-L528
[surface]: https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/robots/libero/lento/surface.py#L208-L298
