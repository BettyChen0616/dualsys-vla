# Lento 与 π0.5 联调

`simplevla/lento` 使用单独的 RPent Lento 子模块。H1 和原有训练入口保持不变。
`LentoVlaToolkit` 继承原生 LIBERO Toolkit。第六个工具为
`robo.vla(instruction="pick up the bowl", max_steps=40)`。每次预测读取最新双路原始图像和 8 维本体状态，
最多使用 5 条 7 维控制指令。实际执行后逐步更新观测和计数。终止、截断和取消会停止剩余动作，
下一次调用重新预测。工具返回 `completed` 只表示执行正常，环境判定成功才计分。

## 环境和测试

使用 A800 版 README 的 RPent 仿真环境和官方 OpenPI 环境，先准备 LIBERO 资产和冻结的
`pi05_libero` 权重。下文的命令在项目根目录执行。每个进程都需要继承相同的 GPU 和路径配置。
`RPENT_PY` 指向仿真环境的 Python，`OPENPI_PY` 指向官方 OpenPI 环境的 Python，
`PI_CHECKPOINT` 指向含 `params` 和 `assets` 的 checkpoint，`RUN` 选用新的日志目录。
此处 GPU 6 的 EGL 编号也是 6，换机器时先用 `rpent.utils.egl.cuda_to_egl_map()` 核对。

```bash
git submodule update --init code/rpent-lento
export PYTHONPATH="$PWD/code/rpent-lento:$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=6
export XLA_PYTHON_CLIENT_PREALLOCATE=false
"$RPENT_PY" -m pytest -q simplevla/lento/test_vla.py \
  code/rpent-lento/tests/unit_tests/robots/libero/test_lento_{surface,wiring,step_horizon}.py
```

在两个终端分别启动策略和仿真器。一个仿真器同一时间只接一个测试客户端，连接测试会重置场景。

```bash
"$OPENPI_PY" -m simplevla.eval.openpi_server --port 18661 --checkpoint "$PI_CHECKPOINT"
```

```bash
"$RPENT_PY" -m components.sim.libero.env_server --port 18662 \
  --suite libero_spatial --task 0 --seed 11 --reset-protocol xr3 --max-episode-steps 400
```

先运行固定场景测试，覆盖提前结束、像素定位、23 步 VLA、几何纠偏和重新预测 7 步。
`trace.json` 中的步数不含重置时的稳定动作。另存的 `state/episode.mp4` 可用于复盘。

```bash
"$RPENT_PY" -m simplevla.lento.smoke --env-url http://127.0.0.1:18662 \
  --pi-port 18661 --output "$RUN/smoke"
```

## 两种高层入口

**原生 Lento** 通过 `python -m simplevla.lento` 在当前进程注册 `--robot libero_vla`，
沿用上游 stateless 规划器、Python cell、上下文与收尾机制。额外参数为
`--pi-host`、`--pi-port` 和 `--pi-timeout-s`。默认指向本机，端口必填。
启用 Molmo 与语义地图时还需提供上游的定位与分割端点。
Python cell 依赖 [RPent 的 nono 沙箱](https://github.com/RLinf/RPent/blob/2ffeb847beb4f9f55ace11f27e6005efa4e33c8f/docs/source-zh/rst_source/guides/pyrua.rst)
和支持 Landlock 的 Linux 内核。本次测试主机的内核为 5.4，原生 cell 尚未验收。

**JSON 诊断** 使用 `simplevla.lento.json_probe`。它只向本地 vLLM 传递最新两张图、机器人状态和最近六次回执。
每轮只接受一次白名单工具调用，禁止执行模型生成的代码。定位使用像素模式，关闭语义地图。
该入口不具备 Python 变量、多语句 cell 或 Lento 的完整历史布局，结果单独统计。

本次本地 Qwen3.8-27B 服务使用 BF16、TP1、关闭 thinking，模型别名 `qwen3.8-27b`，端口 18663。
vLLM 参数包括 `--enable-auto-tool-choice --tool-call-parser qwen3_coder --max-num-seqs 1
--max-model-len 16384 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.78 --enforce-eager`。
在旧版 FlashInfer 环境中沿用 `simplevla.eval.serve.flashinfer_overlay`。

```bash
"$RPENT_PY" -m simplevla.lento.json_probe --env-port 18662 --pi-port 18661 \
  --qwen-port 18663 --output "$RUN/six"
"$RPENT_PY" -m simplevla.lento.json_probe --env-port 18662 --geometry-only \
  --qwen-port 18663 --output "$RUN/five"
```

切换 PRO 时另起仿真器，设置 `LIBERO_TYPE=pro` 和独立的 `LIBERO_CONFIG_PATH`，
将仿真器与 JSON 入口的 suite 同时改为 `libero_object_swap`，并同步端口、任务、种子与步数上限。
输出的 `calls.jsonl` 记录每轮选择和环境回执，`summary.json` 记录原生成功与退出原因。
这些样例使用上游 XR3 reset，不纳入使用冻结初态库的正式评测。
