# S5000 算子性能分析框架

**输入 TileLang-MUSA 算子源码或 `PrimFunc`，TileSight 就能在 CPU 上预测算子在 MTT S5000（MP31）上的耗时，并分析计算和访存瓶颈。**

对前端支持的算子和输入形状，只需调用一次统一分析入口。无需为每个算子单独运行 GPU Profiler、采集硬件计数器或重新拟合参数。

[运行示例](docs/tilesight_s5000/unified_s5000.md#cli-和-python) · [预测公式与示例](docs/tilesight_s5000/unified_s5000.md#耗时预测公式) · [采样算子入口](docs/tilesight_s5000/musa_sampling.md) · [文档目录](docs/tilesight_s5000/README.md)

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

[完整公式、七个参数和计算示例](docs/tilesight_s5000/unified_s5000.md#耗时预测公式)与 [TileSight 9739de6 的实现](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/tilesight/tilelang/s5000_chip.py#L55-L66)对应。

### 如何用报告优化算子

比较同一算子的不同实现时，固定输入形状和数据类型，每次只改一个参数。例如，增加流水线级数可能隐藏更多访存等待，也可能占用更多共享内存，减少能同时驻留的线程块。对比两次报告中的驻留线程块数、瓶颈和最终预测耗时，再选择值得上卡实测的实现。

## 验证结果

在 **321 个可比较用例**中，默认模型的绝对百分比误差几何平均值为 **9.58%**，其中 **230 个（71.65%）** 的误差低于 20%。按算子族做 16 折交叉验证时，整体几何平均误差为 **10.52%**。

默认模型沿用 187 个固定用例拟合的参数。新增 FP64 支持后，可比较的用例包括 189 个固定用例和 132 个新形状。新形状的实测耗时未参与拟合。[分组结果与验证方法](docs/tilesight_s5000/unified_s5000.md#验证结果)

## 运行一次预测

先按[环境准备说明](docs/tilesight_s5000/unified_s5000.md#准备-checkout)检出指定版本的 TileSight，设置 `MUSA_TILESIGHT_ROOT`，再保存[示例算子](docs/tilesight_s5000/unified_s5000.md#cli-和-python)。从本仓库根目录运行以下命令。

```bash
python -m scripts.analyze_s5000_unified /tmp/s5000-kernel.py:add_one \
  --output /tmp/s5000-report.json
```

结果中的 `estimate.predicted_s` 是最终预测耗时，单位为秒。加上 `--no-mcc` 可跳过离线编译，仅使用 TIR 和启动信息。遇到不支持的代码或未绑定的形状参数，先查看 `refusal` 中的原因。

---

## 原有工具与校准记录

以下保留内置 DeepStack、`analyze_op.py`、硬件测量和 S4000 适配资料。通用 S5000 入口使用[单独检出的 TileSight](scripts/tilesight_checkout.py)。原有目录与交接说明见 [2026 年 9 月项目结构](docs/tilesight_s5000/current/00_project_map_20260928.md)。

## 一、项目结构

```
Tilelang_musa/
├── calibration_docs/          # 校准文档（P0~P7 共 30 篇）
├── scripts/                   # 统一分析入口、校准与验证脚本
│   ├── analyze_s5000_unified.py # 通用 S5000 分析入口
│   ├── tilesight_checkout.py  # 校验外部 TileSight 版本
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

## 三、S5000 硬件参数（已全部获取）

### 3.1 必须参数（9 个，全部到位）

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
| **register_capacity_per_sm_bytes** | 131,072 | musaGetDeviceProperties | ⭐⭐⭐⭐⭐ |

### 3.2 重要但可用默认值

| 参数 | 当前值 | 状态 |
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

## 四、跨校验（硬件参数可靠性）

| 验证链 | 理论值 | 实测值 | 效率 | 判定 |
|:-------|:------:|:------:|:----:|:----:|
| 显存带宽 | 640bit×20GHz÷8 = 1,600 GB/s | fill 1,401 GB/s | 87.6% | ✅ 正常 |
| FP32 算力 | 60×128×1.5G×2 = 23.0 TFLOP/s | 22.7 TFLOP/s | 98.5% | ✅ 正常 |
| Tensor Core 算力 | 60×1×(16×8×8×2)×1.5G = 184 TFLOP/s | 153.4 TFLOP/s | 83.3% | ✅ 正常 |

---

## 五、DeepStack 预测验证

| Case | S5000 实测 | DeepStack 预测 | 误差 |
|:-----|:---------:|:------------:|:----:|
| FP16 GEMM 4096³ (tile128 stage2) | 993.5 µs | 1,003.8 µs | **1.0%** |
| BF16 GEMM 128×7168×2048 | 59.7 µs | 55.3 µs | **7.3%** |
| FP16 GEMM 1024³ | 28.1 µs | 35.1 µs | 22.6% |

---

## 六、TileOPs 算子适配

| 算子簇 | 状态 | 适配方式 |
|:-------|:----:|:---------|
| **GEMM dense** | ✅ | MusaMP31DenseGemmKernel（独立实现） |
| **Elementwise unary**（Relu/Exp/Sigmoid 等 28 个） | ✅ | supported_archs + validation 补丁 |

---

## 七、使用方式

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

## 八、环境限制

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
