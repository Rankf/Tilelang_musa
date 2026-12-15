# S5000 静态分析

按[快速开始](../../README.md)准备环境。统一入口把 TileLang-MUSA 的 PrimFunc 转换为调度模型，默认用离线 MCC 读取寄存器和共享内存等编译信息。静态分析无需启动 GPU。对未绑定的符号、无法支持的算子或输入形状，先检查报告中的拒绝原因。

## 耗时预测公式

### 从调度结果计算耗时

下式对应 [`S5000ChipCalibration.predict_us`](../../TileSight/tilesight/tilelang/s5000_chip.py#L55-L66)。除派发参数 `j` 使用纳秒外，时间均使用微秒。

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

| 符号 | 含义 | 参数值 |
| --- | --- | ---: |
| `a` | 固定启动开销（µs） | 8.7898 |
| `d` | DDR 读写效率系数 | 0.8831 |
| `c` | 计算效率系数 | 0.6834 |
| `h` | 每波每个同步点的开销（µs） | 0.1500 |
| `q` | 循环内私有访存的额外 L2 开销系数 | 2.0936 |
| `u` | 低占用率下的延迟系数 | 3.0000 |
| `j` | 每个线程块的派发开销（ns） | 28.3809 |

表中数值保留四位小数。精确值见 [`DEFAULT_CALIBRATION`](../../TileSight/tilesight/tilelang/s5000_chip.py#L229-L237)。报告中的 `estimate.predicted_s` 等于 `T × 10⁻⁶`。`estimate.kernel_body_s` 是校准前的调度结果，尚未加入从 MIR 推断的额外局部访存开销。

### 如何计算异步流水线的等待时间

以包含 Tensor 指令的内核为例。初始延迟比例取决于每个活跃 MP 的驻留 warp 数。满足条件的多级异步流水线会按深度缩小该比例，剔除异步管理指令对应的额外同步开销。将此时的比例记为 `U0`。

当 MCC 确认存在 Tensor 指令，并且标量引擎时间没有超过 Tensor 和 SFU 时间的最大值时，[模型](../../TileSight/tilesight/tilelang/s5000_chip.py#L172-L225)按以下步骤修正 `U`。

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

## 验证范围

| 回放集合 | 可比较 / 总数 | 绝对百分比误差几何平均 | 算术平均 | 误差低于 20% |
| --- | ---: | ---: | ---: | ---: |
| 固定用例 | 189 / 205 | 8.38% | 18.74% | 136 / 189 |
| 新输入形状 | 132 / 171 | 11.61% | 20.35% | 94 / 132 |
| 总计 | 321 / 376 | 9.58% | 19.40% | 230 / 321 |

固定集和新形状集沿用既有实测对照范围。42 例被拒绝，另有 13 例虽有预测但不在可比集合中。多阶段算子累加各阶段的最终预测。每例误差按预测值和实测值之差的绝对值除以实测值计算。该表只统计静态预测。

## 联合分析的验证范围

从固定集抽取的 43 条 MCU 记录中，42 条通过校验。RoPE 的一条记录报告 0 次全局原子访问，但静态分析发现此类操作，缺少独立核验，工具拒绝给出联合估计。42 条中 40 条采用常规估计，1 条保留原子访问保护，1 条采用 Tensor 持续吞吐估计。联合预测的平均绝对百分比误差为 30.86%，20 条低于 20%。该集合包含特意选取的高误差样本，与 321 例静态统计的分母不同。

以 `gemm-ws-f16-8192` 为例，独立 MUPTI 计时为 2913.41 µs。静态估计为 7904.58 µs，加入已校验的计数器后自动采用持续吞吐估计，结果为 2836.20 µs，误差 2.65%。重放时需恢复工厂参数及原始编译选项（`--pass-configs @params.json`），否则内核标识可能不一致。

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
python scripts/analyze.py /tmp/s5000-kernel.py:add_one \
  --output /tmp/s5000-report.json
python scripts/analyze.py /tmp/s5000-kernel.py:add_one \
  --no-mcc --output /tmp/s5000-tir.json
```

`--target`、`--arch` 和 `--arch-profile` 默认分别为 `mp_31`、`S5000`、`set_to_microbench`。工厂参数、特化参数、pass 配置和符号绑定分别使用 `--factory-args`、`--specialization`、`--pass-configs` 和 `--bindings`，接受 JSON 对象或 `@文件`。可用 `--prim-func` 选择模块中的函数，或在 `--output` 之外用 `--report-dir` 输出 HTML、CSV 和 trace。

报告中的 `estimate.predicted_s` 包含芯片模型，`estimate.kernel_body_s` 是模型计算的执行体时延。报告还包含驻留 CTA、MP31 硬件限制、瓶颈诊断和 `tilesight_commit`。MCC 成功时包含 `compiler_facts`。若 MCC 失败但 TIR 分析可完成，报告包含 `compiler_refusal`。退出码 0 表示完成，3 表示模型拒绝并给出 `refusal.code`，2 表示参数、环境或程序错误。

```python
from scripts.analyze import analyze_s5000_unified

report = analyze_s5000_unified("/tmp/s5000-kernel.py:add_one", use_mcc=False)
# 也可将已构造的 PrimFunc 直接作为第一个参数。
```
