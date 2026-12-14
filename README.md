# S5000 算子性能分析框架

**输入 TileLang-MUSA 算子源码或 `PrimFunc`，TileSight 就能在 CPU 上预测算子在 MTT S5000（MP31）上的耗时，并分析计算和访存瓶颈。**

对前端支持的算子和输入形状，只需调用一次统一分析入口。无需为每个算子单独运行 GPU Profiler、采集硬件计数器或重新拟合参数。

[测试结果](#测试用例覆盖与预测效果) · [参数对比](#七个校准参数的新旧版本对比) · [运行示例](docs/tilesight_s5000/unified_s5000.md#cli-和-python) · [预测公式与示例](docs/tilesight_s5000/unified_s5000.md#耗时预测公式) · [采样算子入口](docs/tilesight_s5000/musa_sampling.md) · [文档目录](docs/tilesight_s5000/README.md)

## 统一分析流程

```mermaid
flowchart TD
    A["TileLang-MUSA 源码或 PrimFunc"] --> B["提取 TIR 和线程块配置"]
    B --> C["转换为 tilesight.Program"]
    B -.-> D["离线 MCC 编译（可选）"]
    C --> E["模拟计算、访存和同步的执行顺序"]
    D -->|"寄存器、共享内存和指令信息"| E
    F["S5000 硬件参数"] --> E
    E --> G["用同一组 7 个参数估算耗时"]
    G --> H["输出耗时预测和瓶颈分析"]
```

[通用入口](scripts/analyze_s5000_unified.py)按输入类型调用 `profile_source_file` 或 `profile_primfunc`，两者都做离线分析。模型根据代码中的操作和资源需求估算耗时，不读取算子名、算子族标签或该用例的实测耗时。GPU 实测用于事先标定硬件参数和独立验证预测结果。

## 模型如何处理计算和访存重叠

以异步拷贝与矩阵乘法为例，计算当前数据块时可以预取下一块。9.3 版为包含 Tensor 指令的异步拷贝保留 L2 传输的时间下限。当标量计算不占主导时，**只有未被流水线隐藏的访存等待才会带来额外的低占用率开销**。

| 模型考虑的因素 | 如何影响预测 |
| --- | --- |
| 并行度 | 用寄存器和共享内存用量估算每个 MP 能同时驻留多少个线程块，再计算执行波次。 |
| 缓存与局部访存 | 按 L2 容量模拟跨波次复用和驱逐。区分一次性溢出与循环内反复访问，避免把同一笔流量算两次。 |
| 同步与派发 | 区分异步流水线管理指令和阻塞同步，按波次估算同步开销，按线程块数估算派发开销。 |

最终耗时由调度得到的执行时间、资源利用率和额外开销共同决定。下式中各项时间均用微秒表示。

```text
预测耗时 = 启动开销 + 校准后的执行时间 × (1 + 低占用率系数 × 未隐藏比例)
         + 阻塞同步开销 + 线程块派发开销
```

[完整公式、七个参数和计算示例](docs/tilesight_s5000/unified_s5000.md#耗时预测公式)与 [内置 TileSight 的实现](https://github.com/Rankf/Tilelang_musa/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L55-L66)对应。

### 如何用报告优化算子

比较同一算子的不同实现时，固定输入形状和数据类型，每次只改一个参数。例如，增加流水线级数可能隐藏更多访存等待，也可能占用更多共享内存，减少能同时驻留的线程块。对比两次报告中的驻留线程块数、瓶颈和最终预测耗时，再选择值得上卡实测的实现。

## 测试用例覆盖与预测效果

本次回放了 **376 个用例**，其中 **321 个**可以用实测耗时验证预测结果。默认模型在这 321 个用例上的几何平均误差为 **9.58%**，**230 个（71.65%）** 的误差低于 20%。

| 用例 | 旧版可评估 | 当前可评估 / 总数 | 默认模型几何平均误差 | 误差低于 20% |
| --- | ---: | ---: | ---: | ---: |
| 固定用例 | 187 | 189 / 205 | 8.38% | 136 / 189 |
| 新输入形状 | 129 | 132 / 171 | 11.60% | 94 / 132 |
| **合计** | **316** | **321 / 376** | **9.58%** | **230 / 321** |

**新增适配**　补入 S5000 实测的 FP64 吞吐后，概率采样和链式推测采样有 5 个用例首次可以评估。链式推测采样的 2 例误差均低于 10%，概率采样的 3 例仍低估约 42% 至 43%。在全部 376 个用例中，另有 55 个用例因启动配置、构建或前端支持等限制未计入误差统计。

**相同用例上的变化**　在新旧版本都能评估的 316 个用例上，误差低于 20% 的用例从 220 个增至 228 个。再计入新增的 5 个用例，达标数为 230 个。新输入形状的实测时间未参与参数拟合。

[查看新旧版本对比、留一算子族验证和新增用例明细](docs/tilesight_s5000/unified_s5000.md#验证结果)

## 运行一次预测

[TileSight](TileSight/) 随本仓库发布，统一分析和 TopK、TopP 采样默认加载该目录。请保留本仓库的 Git 元数据。旧版 DeepStack 的使用方式不变。

```bash
git clone https://github.com/Rankf/Tilelang_musa.git
cd Tilelang_musa
python -m pip install -e ./TileSight
```

[采集与对照分析](TileSight/tilesight/tilelang/s5000_evidence.md)支持 MCU 联合预测和可选的 `--step J-D-sustained`。该选项用于对照实验，默认静态参数保持不变。


先按[环境准备说明](docs/tilesight_s5000/unified_s5000.md#准备-checkout)准备仓库内置的 TileSight 环境，再保存[示例算子](docs/tilesight_s5000/unified_s5000.md#cli-和-python)。从本仓库根目录运行以下命令。

```bash
python -m scripts.analyze_s5000_unified /tmp/s5000-kernel.py:add_one \
  --output /tmp/s5000-report.json
```

结果中的 `estimate.predicted_s` 是最终预测耗时，单位为秒。加上 `--no-mcc` 可跳过离线编译，仅使用 TIR 和启动信息。遇到不支持的代码或未绑定的形状参数，先查看 `refusal` 中的原因。

---

## S5000 硬件参数与模型校准

默认入口使用 [`S5000.set_to_microbench()`](https://github.com/Rankf/Tilelang_musa/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/arch/s5000.py)。下表对比同一版本的标称配置和默认配置。硬件配置决定带宽、吞吐和驻留上限。模型随后用七个共享参数校准调度结果。上一版统一入口已经使用 1.75 GHz 核心频率和相同的带宽利用率，这次在默认硬件配置中补充了 FP64 吞吐。

| 参数 | 标称配置 `set_to_spec` | 默认配置 `set_to_microbench` |
| --- | ---: | ---: |
| 核心频率 | 1.50 GHz | 1.75 GHz |
| FP32 向量吞吐 | 23.04 TFLOP/s | 26.88 TFLOP/s |
| FP64 向量吞吐 | 未提供 | 12.306 TFLOP/s（实测） |
| FP16 Tensor 模型速率 | 184.32 TFLOP/s | 215.04 TFLOP/s |
| 计算利用率 `compute_max_util` | 1.000 | 153.4 / 215.04 ≈ 0.7134 |
| DDR 利用率 `ddr_max_util` | 1.000 | 0.876 |
| L2 利用率 `l2_max_util` | 1.000 | 0.342 |
| L1 / 共享内存利用率 `l1_max_util` | 1.000 | 0.950 |

默认配置按 1,600 GB/s × 0.876 计算 DDR 带宽，得到 1,401.6 GB/s。L2 带宽按 7,168 GB/s × 0.342 计算，得到 2,451.456 GB/s。215.04 TFLOP/s 是 FP16 模型沿用的速率，乘以计算利用率后为 153.4 TFLOP/s。

两种配置均使用 60 个 MP、60 MiB L2，每个 MP 最多使用 192 KiB 共享内存。每个 MP 有 131,072 个 32 位物理寄存器，计算驻留时使用的有效 Temp 寄存器预算为 122,880 个。[硬件参数来源与驻留校验](https://github.com/Rankf/Tilelang_musa/blob/9739de616aef2b4a9f93851195ae6b128492bf07/docs/s5000_unified_frontend.md#hardware-and-compiler-provenance)

### 七个校准参数的新旧版本对比

[旧版 `37a57b4`](https://github.com/Rankf/Tilelang_musa/blob/37a57b4315ae56169097459589340bd9a6b8652d/tilesight/tilelang/s5000_chip.py#L193-L201) 和[当前版 `9739de6`](https://github.com/Rankf/Tilelang_musa/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L229-L237) 都使用 187 个固定用例拟合。9.3 版调整了异步流水线的延迟计算，并重新拟合参数。随后增加 FP64 支持时沿用这组参数。

| 符号 | 含义 | 旧版 8.4 | 当前 9.3 |
| --- | --- | ---: | ---: |
| `a` | 固定启动开销（µs） | 9.2008 | 8.7898 |
| `d` | DDR 读写效率系数 | 0.8975 | 0.8831 |
| `c` | 计算效率系数 | 0.6838 | 0.6834 |
| `h` | 每波每个同步点的开销（µs） | 0.1500 | 0.1500 |
| `q` | 循环内私有访存的额外 L2 开销系数 | 2.0917 | 2.0936 |
| `u` | 低占用率下的延迟系数 | 2.3322 | 3.0000 |
| `j` | 每个线程块的派发开销（ns） | 30.6618 | 28.3809 |

表中系数保留四位小数。硬件利用率和校准系数作用于不同步骤。例如，模型先用 DDR 有效带宽计算访存时间 `D`，再用 `D / d` 校准。复现结果时应使用对应版本的完整配置和[耗时公式](docs/tilesight_s5000/unified_s5000.md#耗时预测公式)。

---

## 原有工具与校准记录

以下保留内置 DeepStack、`analyze_op.py`、硬件测量和 S4000 适配资料。通用 S5000 入口使用[仓库内置的 TileSight](scripts/tilesight_checkout.py)。原有目录与交接说明见 [2026 年 9 月项目结构](docs/tilesight_s5000/current/00_project_map_20260928.md)。

## 一、项目结构

```
Tilelang_musa/
├── calibration_docs/          # 校准文档（P0~P7 共 30 篇）
├── scripts/                   # 统一分析入口、校准与验证脚本
│   ├── analyze_s5000_unified.py # 通用 S5000 分析入口
│   ├── tilesight_checkout.py  # 校验内置 TileSight 源码
│   ├── p0_*.sh                # 环境审计
│   ├── p1_*.sh                # 测量基础设施
│   ├── p2_*.sh/.py            # 计算性能测试
│   ├── p3_*.sh/.py            # 内存性能测试
│   ├── p4_*.sh/.py            # Occupancy/Wave 测试
│   ├── p5_*.py                # 参数模型构建
│   ├── p6_*.py                # Hold-out 验证
│   └── p7_*.sh/.py            # 运行时诊断
├── benchmarks/                # 基准测试代码（24 个）
│   ├── p1_tilelang_*.py       # TileLang 测试
│   ├── p2_tilelang_*.py       # 计算测试
│   ├── p3_musa_*.mu           # 原生 MUSA 探针
│   ├── p3_tilelang_*.py       # 全局内存测试
│   └── p4_musa_*.mu/.cpp      # Occupancy 探针
├── configs/                   # 校准配置
│   └── runtime/               # Event/MCU/MSYS runtime-only 采集配置
├── docs/tilesight_s5000/      # 当前统一说明与 2026-09-16 交接文档
├── evidence/legacy/           # 已版本化的历史 profiler 原始证据
├── musa_operator_fixes/       # MUSA 算子适配（自定义）
│   ├── gemm/dense/            # GEMM 适配
│   │   └── mp31_fp16_nn.py    # MusaMP31DenseGemmKernel
│   └── elementwise_sfu/       # Elementwise 适配
│       └── mp31_elementwise.py # 28 个 kernel 类补丁
├── analyze_op.py              # 命令行性能分析工具
├── DeepStack-ae/              # 第三方：DeepStack（含 s5000.py 架构注入）
├── DeepStack-ae-source/       # 第三方：DeepStack 源码（含 tilesight）
├── TileOPs/                   # 第三方：TileOPs 算子库
├── tilelang-musa/             # 第三方：TileLang-MUSA 编译器
├── results/                   # [不上传] 测试结果数据
├── logs/                      # [不上传] 日志
└── .venv-tilelang-musa/       # [不上传] Python 虚拟环境

musa-perf-collector/           # 独立项目：Tile 级运行时 trace 采集
├── src/musa_perf_collector/   # 源码（61 个 py）
├── configs/                   # 配置（19 个）
├── docs/                      # 设计文档（6 篇）
├── tests/                     # 测试（23 个）
├── results/                   # [不上传] 运行结果
└── build/                     # [不上传] 构建产物
```

---

## 二、核心目标

**性能分析工具输出**：
- 算子延迟预测（µs）
- 有效算力（TFLOP/s）、有效带宽（GB/s）
- 瓶颈分析（计算/访存/Occupancy/Tail 效应）
- 优化建议（tile 大小、pipeline stage、warp 数）

**两个使用场景**：
- **场景 A**：帮助手工算子优化
- **场景 B**：帮助 Agent 生成的算子评估

---

## 三、早期 DeepStack 硬件参数（历史记录）

<details>
<summary>展开早期参数与微基准记录。复现当前预测请使用上方的 S5000 硬件参数与模型校准表。</summary>


### 3.1 早期设备查询与估算

| 参数 | 值 | 获取方式 | 置信度 |
|:-----|:---|:---------|:------:|
| **sm_count** | 60 | musaGetDeviceProperties | ⭐⭐⭐⭐⭐ |
| **core_frequency_hz** | 1.5 GHz | musaGetDeviceProperties clockRate | ⭐⭐⭐⭐⭐ |
| **memory_frequency_hz** | 20 GHz（有效） | musaGetDeviceProperties memoryClockRate | ⭐⭐⭐⭐⭐ |
| **tensor_cores_per_sm** | 1 | FP16 GEMM 实测反推（83.3% 效率） | ⭐⭐⭐⭐ |
| **tensor_core_shape** | (16, 8, 8) | TileLang-MUSA mma.h 源码确认 | ⭐⭐⭐⭐⭐ |
| **fp32_cores_per_sm** | 128 | FP32 实测反推（98.5% 效率） | ⭐⭐⭐⭐⭐ |
| **l2_capacity_bytes** | 60 MiB | musaGetDeviceProperties | ⭐⭐⭐⭐⭐ |
| **shared_memory_capacity_bytes** | 192 KiB | musaGetDeviceProperties | ⭐⭐⭐⭐⭐ |
| **每 MP 物理寄存器数** | 131,072 个 32 位寄存器 | musaGetDeviceProperties | ⭐⭐⭐⭐⭐ |

### 3.2 早期利用率估算和默认值

| 参数 | 历史值 | 当时状态 |
|:-----|:------|:----:|
| **ddr_max_utilization** | 0.876（实测反推） | ✅ 已更新 |
| **compute_max_utilization** | 0.832（实测反推） | ✅ 已更新 |
| l2_max_utilization | 0.9（默认） | ❌ 默认 |
| l1_max_utilization | 0.9（默认） | ❌ 默认 |
| sm_sub_partitions | 4（默认） | ❌ 默认 |
| warp_schedulers_per_sm | 4（默认） | ❌ 默认 |
| shared_memory_throughput_bytes_per_cycle | 128（默认） | ❌ 默认 |
| sfu_cores_per_sm | 16（默认） | ❌ 默认 |
| int32_cores_per_sm | 64（默认） | ❌ 默认 |

---

## 四、早期硬件参数交叉验证

| 验证链 | 理论值 | 实测值 | 效率 | 判定 |
|:-------|:------:|:------:|:----:|:----:|
| 显存带宽 | 640bit×20GHz÷8 = 1,600 GB/s | fill 1,401 GB/s | 87.6% | ✅ 正常 |
| FP32 算力 | 60×128×1.5G×2 = 23.0 TFLOP/s | 22.7 TFLOP/s | 98.5% | ✅ 正常 |
| Tensor Core 算力 | 60×1×(16×8×8×2)×1.5G = 184 TFLOP/s | 153.4 TFLOP/s | 83.3% | ✅ 正常 |

---

</details>

## 五、DeepStack 预测验证（历史记录）

| Case | S5000 实测 | DeepStack 预测 | 误差 |
|:-----|:---------:|:------------:|:----:|
| FP16 GEMM 4096³ (tile128 stage2) | 993.5 µs | 1,003.8 µs | **1.0%** |
| BF16 GEMM 128×7168×2048 | 59.7 µs | 55.3 µs | **7.3%** |
| FP16 GEMM 1024³ | 28.1 µs | 35.1 µs | 22.6% |

---

## 六、早期 TileOPs 算子适配

| 算子簇 | 状态 | 适配方式 |
|:-------|:----:|:---------|
| **GEMM dense** | ✅ | MusaMP31DenseGemmKernel（独立实现） |
| **Elementwise unary**（Relu/Exp/Sigmoid 等 28 个） | ✅ | supported_archs + validation 补丁 |

---

## 七、原有 analyze_op.py 使用方式

### 7.1 命令行性能分析

```bash
cd /root/s5000-calibration
# GEMM：模型输入由5.1编译期metadata自动推导
python3 analyze_op.py \
  --tile-metadata docs/tilesight_5_1_gemm_4096_output.json \
  -o report.json
# Relu
PYTHONPATH=... python3 analyze_op.py relu --N 16777216 -o report.json
# Add
PYTHONPATH=... python3 analyze_op.py add --N 16777216 -o report.json
```

### 7.2 环境

- 连接：SSH 到 S5000（Docker 容器，GPU 透传）
- MUSA SDK：4.3.5
- Python：3.10（.venv-tilelang-musa）
- TileLang-MUSA：commit 4d666968

---

## 八、早期测试环境限制

- **Docker 容器**：不是物理机，无法升级 GPU 驱动
- **Moore Perf Tools 未安装**：需 MUSA SDK 5.1.0+，当前 4.3.5 不支持
- **MCU 硬件计数**：暂无替代方案，用 MUSA Event + DeepStack 分析

---

## 九、Git 管理说明

**应提交**：scripts/, benchmarks/, configs/, calibration_docs/, musa_operator_fixes/, analyze_op.py, s5000.py，以及 TileLang-MUSA、DeepStack/TileSight 和 musa-perf-collector 的项目源码快照与本机自定义修改。

**默认忽略**：results/, logs/, .venv-tilelang-musa/, __pycache__/, build/, core_*.mudmp。在更换或重置 S5000 服务器前，已审核且无法从源码重建的校准证据可作为快照显式提交。

**上游源码快照**：DeepStack-ae/、DeepStack-ae-source/、TileOPs/ 和 tilelang-musa/ 由顶层仓库跟踪，以确保租赁服务器重置后可完整恢复。子目录中的 `.git` 元数据和本地镜像 DeepStack-git/ 不提交。

### S4000 的 TileLang-MUSA SDK 兼容补丁

[0.1.12+musa.5 的修改说明、应用步骤和真机验证](patches/tilelang-musa/0.1.12-musa.5/README.md)

### S4000 的 TileOPs 算子分析

TileSight 的初步分析适配覆盖 TileOPs `2aa61fb` 的 17 个算子族、212 个已实现算子和 2,407 个 workload × dtype 组合。结果是未校准的 S4000 模型估算。实现和逐用例数据维护在 [Rankf/tilesight-s5000](https://github.com/Rankf/tilesight-s5000/tree/eadd52bd27de5b378c7f86fddcc94a0b286c6b77/tileops_program)，可查看[逐算子清单](https://github.com/Rankf/tilesight-s5000/blob/eadd52bd27de5b378c7f86fddcc94a0b286c6b77/tileops_program/results/s4000/inventory.md)和[全量验证报告](https://github.com/Rankf/tilesight-s5000/blob/eadd52bd27de5b378c7f86fddcc94a0b286c6b77/tileops_program/results/s4000/matrix-summary.md)。
