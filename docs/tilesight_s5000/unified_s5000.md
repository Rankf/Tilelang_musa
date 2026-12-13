# S5000 通用 TileLang CPU 分析

通用入口从 TileLang-MUSA 的 `PrimFunc` 降级得到编译计划，并通过外部 TileSight 的 S5000 模型估算时延与瓶颈。只要前端支持相应的 TIR 和 shape，即可分析任意 kernel。默认使用离线 MCC 获取寄存器、共享内存等编译信息，`--no-mcc` 只使用 TIR 和 launch 信息。CPU 分析无需启动 GPU kernel。

[采样入口](musa_sampling.md)覆盖默认 TopK、TopP 和 TopKTopP 路径，从 shape、dtype 和已知阈值推导 dispatch，无需 TIR 降级。两个入口推荐使用同一外部提交。采样入口继续使用原有 DeepStack S5000 架构注入。

通用入口固定到 9.3 版。异步流水线保留 L2 服务下限，仅对调度串行段和计算重叠后仍暴露的访存时间计入额外张量延迟。活跃配置采用卡 6 实测 FP64 吞吐 **12.306 TFLOP/s**（四次启动的中位时间为 654.399991 µs）。标称配置不提供 FP64 吞吐。215.04 TFLOP/s 是历史 FP16 模型服务值。

归档回放中，固定集可比 **189/205**，新 shape 可比 **132/171**。新增的两条固定用例和三条 shape 均通过启动几何核对。严格留族验证中，固定集有 132/189 的绝对百分比误差低于 20%，几何平均误差为 9.60%。新 shape 分别为 92/132 和 11.99%。

默认预测沿用 187 条固定用例拟合的七个参数，固定集命中 136/189，几何平均误差为 8.38%。新 shape 命中 94/132，几何平均误差为 11.60%。新 shape 实测时间未参与拟合。详见 [TileSight 的测量和校准说明](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/docs/s5000_unified_frontend.md)。

## 准备 checkout

从 Tilelang_musa 仓库根目录运行以下命令。需要 Git、NumPy（`numpy`）、SciPy（`scipy`）及带 MUSA SDK 的 TileLang-MUSA Python 环境。独立检出 [Rankf/TileSight 的固定提交](https://github.com/Rankf/TileSight/tree/9739de616aef2b4a9f93851195ae6b128492bf07)，并保留 Git 元数据。

```bash
git clone https://github.com/Rankf/TileSight.git ../TileSight
git -C ../TileSight checkout --detach 9739de616aef2b4a9f93851195ae6b128492bf07
export MUSA_TILESIGHT_ROOT="$(realpath ../TileSight)"
```

入口核对提交和源码目录。若当前 Python 进程已加载仓库内置的旧 TileSight，请在新进程运行。内置 DeepStack 入口继续独立使用。

## CLI 和 Python

将下面的示例保存到当前仓库外的可写路径 `/tmp/s5000-kernel.py`。

```python
from tilelang import language as T

@T.prim_func
def add_one(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
    with T.Kernel(32, threads=128) as bx:
        for i in T.Parallel(128):
            B[bx * 128 + i] = A[bx * 128 + i] + 1
```

```bash
python -m scripts.analyze_s5000_unified /tmp/s5000-kernel.py:add_one \
  --tilesight-root "$MUSA_TILESIGHT_ROOT" --output /tmp/s5000-report.json
python -m scripts.analyze_s5000_unified /tmp/s5000-kernel.py:add_one \
  --no-mcc --output /tmp/s5000-tir.json
```

`--target`、`--arch` 和 `--arch-profile` 默认分别为 `mp_31`、`S5000`、`set_to_microbench`。工厂参数、特化参数、pass 配置和符号绑定分别使用 `--factory-args`、`--specialization`、`--pass-configs` 和 `--bindings`，接受 JSON 对象或 `@文件`。可用 `--prim-func` 选择模块中的函数，或用 `--report-dir` 输出 HTML、CSV 和 trace。

报告中的 `estimate.predicted_s` 包含芯片模型，`estimate.kernel_body_s` 是模型计算的执行体时延。报告还包含驻留 CTA、MP31 硬件限制、瓶颈诊断和 `tilesight_commit`。MCC 成功时包含 `compiler_facts`。若 MCC 失败但 TIR 分析可完成，报告包含 `compiler_refusal`。退出码 0 表示完成，3 表示模型拒绝并给出 `refusal.code`，2 表示参数、环境或程序错误。

```python
from scripts.analyze_s5000_unified import analyze_s5000_unified

report = analyze_s5000_unified("/tmp/s5000-kernel.py:add_one", use_mcc=False)
# 也可将已构造的 PrimFunc 直接作为第一个参数。
```

## CPU-only Docker 验证

使用已安装 Git、TileLang-MUSA、MCC、NumPy 和 SciPy 的 CPU 工具链镜像。以下命令在仓库根目录运行。若使用下列验证镜像的原始版本，可在同为 Ubuntu 22.04 的主机上只读挂载 Git 可执行文件。

```bash
docker run --rm --network none --runtime runc --user "$(id -u):$(id -g)" \
  -e USER=tilesight -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e MUSA_TILESIGHT_ROOT=/tilesight \
  -e MUSA_SAMPLING_TILESIGHT_ROOT=/tilesight \
  -v /usr/bin/git:/usr/bin/git:ro -v "$PWD:/repo:ro" \
  -v "$MUSA_TILESIGHT_ROOT:/tilesight:ro" -w /repo --entrypoint bash \
  tilelang-debugger:s5000-0.1.12-musa.5-tileops-e7eba93 \
  -c '/opt/tileops-ci-v012/bin/python3 -m unittest discover -s tests -p "test_*s5000_unified.py" -v &&
      /opt/tileops-ci-v012/bin/python3 -m unittest discover -s tests -p test_musa_sampling.py -v'
```

若要在容器内运行上述 CLI，将 kernel 文件只读挂载到容器路径，并将输出写入 `/tmp` 或单独挂载的可写目录。
