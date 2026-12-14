# S5000 通用 TileLang CPU 分析

通用入口根据 TileLang-MUSA 的 `PrimFunc` 和编译信息生成 `tilesight.Program`，并通过外部 TileSight 的 S5000 模型估算时延与瓶颈。算子使用的 TIR 操作和输入形状需要在前端支持范围内。默认使用离线 MCC 获取寄存器、共享内存等编译信息，`--no-mcc` 只使用 TIR 和 launch 信息。CPU 分析无需启动 GPU kernel。

[采样入口](musa_sampling.md)覆盖默认 TopK、TopP 和 TopKTopP 路径，从 shape、dtype 和已知阈值推导 dispatch，无需 TIR 降级。两个入口推荐使用同一外部提交。采样入口继续使用原有 DeepStack S5000 架构注入。

## 耗时预测公式

通用入口固定使用 [TileSight `9739de6`](https://github.com/Rankf/TileSight/tree/9739de616aef2b4a9f93851195ae6b128492bf07)。默认的 9.3 版先模拟线程块调度，再按资源利用率修正执行时间。**本次调整的是 L2 时间下限和低占用率下额外计入的延迟。七个参数仍由所有算子共享。**

### 从调度结果计算耗时

下式对应 [`S5000ChipCalibration.predict_us`](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L55-L66)。除派发参数 `j` 使用纳秒外，时间均使用微秒。

```text
C = max(CUDA, Tensor, SFU)
R = max(D, L, C)
v = min(1, B / R)                         当 R = 0 时，v = 1
X = B + v × (max(D / d, L + q × Q, C / c) − R)
T = a + X × (1 + u × U) + h × H + j × N / 1000
```

- `B` 是调度得到的执行时间，已按可用的编译信息修正局部访存和异步 L2 下限。`D`、`L` 分别是 DDR 和 L2 的服务时间，按流量除以有效带宽计算。`C` 取三个计算引擎中最长的服务时间。
- `R` 取三种资源时间的最大值，避免把可以重叠的时间直接相加。`v` 限制修正量，`X` 只在调度结果上补入模型校准前后的时间差。
- `Q` 是循环内重复访问私有内存对应的 L2 时间。MCC 提供足够信息时，模型把一次性和循环内的基础流量计入 `L`，只对循环项追加 `q × Q`。
- `U` 表示低占用率导致的延迟有多大比例需要额外计入。`H` 是按驻留波次累计的阻塞同步点数，`N` 是每个活跃 MP 平均派发的线程块数。

| 共享参数 | 含义 | 默认值（约） |
| --- | --- | ---: |
| `a` | 固定启动开销 | 8.790 µs |
| `d` | DDR 读写效率系数 | 0.8831 |
| `c` | 计算效率系数 | 0.6834 |
| `h` | 每波每个阻塞同步点的开销 | 0.150 µs |
| `q` | 循环内私有访存的额外 L2 开销系数 | 2.0936 |
| `u` | 低占用率下的延迟系数 | 3.000 |
| `j` | 每个线程块的派发开销 | 28.381 ns |

精确值见 [`DEFAULT_CALIBRATION`](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L229-L237)。报告中的 `estimate.predicted_s` 等于 `T × 10⁻⁶`。`estimate.kernel_body_s` 是校准前的调度结果，尚未加入从 MIR 推断的额外局部访存开销。

### 9.3 版如何计算异步流水线的等待时间

以包含 Tensor 指令的内核为例。初始延迟比例取决于每个活跃 MP 的驻留 warp 数。满足条件的多级异步流水线会按深度缩小该比例，剔除异步管理指令对应的额外同步开销。将此时的比例记为 `U0`。

当 MCC 确认存在 Tensor 指令，并且标量引擎时间没有超过 Tensor 和 SFU 时间的最大值时，[模型](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L172-L225)按以下步骤修正 `U`。

```text
B = max(B, L)                  仅异步拷贝时应用
M = max(D, L)                  访存时间
S = max(0, B − max(M, C))      已在调度中计入的串行时间
O = C                          有异步拷贝时取 C，否则取 0
E = max(0, M − S − O)          尚未被隐藏的访存时间
U = U0 × min(1, E / B)         B > 0 时应用
```

**示例（假设值）**　异步拷贝时，若 `B = 11 µs`、`M = 10 µs`、`C = 6 µs`，调度已计入 `1 µs` 串行时间，计算可覆盖 `6 µs`，剩余 `3 µs`。因此 `U = U0 × 3/11`。这 3 µs 用于确定额外延迟的比例，不再单独加到总耗时中。

标量引擎占主导或 `B ≤ 0` 时保留 `U0`。缺少 Tensor 指令证据时跳过这一步。使用 `--no-mcc` 时没有 MCC 提供的指令、寄存器和私有访存信息，结果可能与默认路径不同。

## 验证结果

活跃配置采用卡 6 实测 FP64 吞吐 **12.306 TFLOP/s**（四次启动的中位时间为 654.399991 µs）。标称配置不提供 FP64 吞吐。215.04 TFLOP/s 是历史 FP16 模型服务值。

归档回放中，固定集可比 **189/205**，新 shape 可比 **132/171**。新增的两条固定用例和三条 shape 均通过启动几何核对。严格留族验证中，固定集有 132/189 的绝对百分比误差低于 20%，几何平均误差为 9.60%。新 shape 分别为 92/132 和 11.99%。

默认预测沿用 187 条固定用例拟合的七个参数，固定集命中 136/189，几何平均误差为 8.38%。新 shape 命中 94/132，几何平均误差为 11.60%。新 shape 实测时间未参与拟合。详见 [TileSight 的测量和校准说明](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/docs/s5000_unified_frontend.md)。

合并两组时每例等权，按样本数对两组几何平均值做加权几何平均。默认模型在 321 例上的几何平均误差约为 **9.58%**，误差低于 20% 的有 **230/321**。16 折留一算子族验证时，每折只用其余族的固定用例拟合，整体几何平均误差约为 **10.52%**，误差低于 20% 的有 **224/321**。合并结果按报告中保留六位小数的分组数据计算。

例如，默认模型在固定用例上的几何平均误差为 8.376593%，在新形状上为 11.596040%。下式以百分数的数值计算。

```text
GM = 8.376593^(189/321) × 11.596040^(132/321) ≈ 9.5752
```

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
