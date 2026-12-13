# S5000 采样算子 CPU 分析

这个入口覆盖 TileOPs-MUSA `eefa3d4` 在 S5000 MP31 上的默认 TopK、TopP
和 TopKTopP mask kernel。输入是连续 `[B, V]` 的 shape、dtype，以及
已知时按行相同的 `k` 和 `p`。执行分析和回放均在 CPU 上完成。

需要从 TileLang-MUSA PrimFunc 分析其他 kernel 时，使用[通用 S5000 CPU 前端](unified_s5000.md)。

## 从 shape 解析执行路径

| 路径 | 从 dispatch 推导的量 |
| --- | --- |
| TopK、TopKTopP | 每行一个 CTA，grid、block、每线程 slots。给定 `k` 后识别整数搜索或 `k >= V` 跳过分支。 |
| TopP | 根据 dtype、行长度、MP 数和共享内存预算确定向量宽度、线程数、每行 CTA 数、radix passes、重复读取量和 grid barrier。 |

默认规则来自固定版本的
[TileOPs-MUSA 采样源码](https://github.com/lqf0624/TileOPs-MUSA/tree/eefa3d4840eb8386168b2f3f64544433701f0ed5/src/tileops_musa/kernels/spec206/sampling)。
TopK 在 MP31 使用 scalar I/O，slots 仍按源码的 16 字节槽位容量计算。
`--residency` 是调度输入，默认每 MP 一个 CTA。需要更准确的驻留数时，
可根据同一二进制的 occupancy 证据传入。

## 运行

从本仓库根目录运行。准备一个独立的
[Rankf/TileSight checkout](https://github.com/Rankf/TileSight/tree/9739de616aef2b4a9f93851195ae6b128492bf07)，
固定到 `9739de616aef2b4a9f93851195ae6b128492bf07`，安装 Python 依赖
`numpy` 和 `scipy`。采样入口也兼容原通用提交 `37a57b4315ae56169097459589340bd9a6b8652d` 和旧采样提交 `6e8db90ff51e344d97273f318bbecc47f49f6235`。入口核对源码提交，并复用本仓库自带的
`DeepStack-ae/src/deepstack/mosaic/arch/s5000.py`。

```bash
python -m scripts.analyze_musa_sampling topk_topp \
    --batch 72 --vocab 98304 --dtype float32 \
    --tilesight-root /path/to/TileSight
```

报告包含 kernel、配置、`grid`、`block`、每 CTA 逻辑读写量和原生调度结果。
这个例子发出 72 个 CTA，默认每 MP 驻留一个 CTA，一波容纳 60 个 CTA，尾波为 12 个。
未提供 `k` 时，整数搜索分支标为 `conditional`。`logical_io_us` 是
按选定尾波策略计算的 I/O 耗时，默认使用尾波活跃 MP 数。
本入口在独立进程加载新版 TileSight。`analyze_op.py` 继续使用内置 DeepStack
版本。使用 `--tilesight-root` 时保留该 checkout 的 Git 元数据。

## 用场景证据校准阶段成本

使用 `--activity` 传入场景记录。`workload` 可从同一调用的 shape-only
报告复制。下面是一条 TopK FP16 留出用例的活动记录。

```json
{
  "schema_version": 1,
  "architecture": "mtt_s5000_mp31",
  "kernel_source_commit": "eefa3d4840eb8386168b2f3f64544433701f0ed5",
  "workload": {
    "operator": "topk", "batch": 1, "vocab": 57344, "dtype": "float16",
    "threads": 1024, "parts": 1, "residency": 1, "slots": 7,
    "passes": 0, "streamed_elements": 0, "grid_barriers": 0
  },
  "k": 50,
  "p": null,
  "distribution": "normal",
  "scenario": {
    "radix_rounds": 2, "padded_visits": 114688, "radix_hot": 958,
    "bypass_private_site_bytes": 0, "search_private_site_bytes": 80
  }
}
```

以 `topk --batch 1 --vocab 57344 --dtype float16 --k 50 --activity <文件>`
运行，并同样指定 TileSight 路径。TopK 需要匹配 dtype、宽度和分支的编译及
输入场景证据。归档 TopP 和融合 FP32 路径绑定 `p=0.9`，融合常规路径
还绑定 `k=50` 和 Normal logits。没有场景记录时，报告以
`calibration.status = activity_required` 标记剩余阶段成本。

校准预测使用 `full_wave_costs` 重算拟合时的分析基线，再加上按整个 launch
定义的阶段残差，同时报告调用方选定尾波策略下的 I/O 时间。
参数、公式与范围见 [TileSight 采样校准说明](https://github.com/Rankf/TileSight/blob/9739de616aef2b4a9f93851195ae6b128492bf07/examples/sampling.md)。

## CPU 验证与覆盖范围

```bash
MUSA_SAMPLING_TILESIGHT_ROOT=/path/to/TileSight \
    python -m unittest discover -s tests -p test_musa_sampling.py -v
```

PowerShell 中可先设置 `$env:MUSA_SAMPLING_TILESIGHT_ROOT`。测试对比
[14 个独立留出用例](../../tests/fixtures/sampling/s5000_holdout.json)
归档的 grid、block 和 kernel 配置，再重算分析基线和预测。14 项均保持
归档误差低于 20% 的结果。

独立的 205 个 TileOPs 主库固定 case 全量校准回验 MAPE 为 6.41%。
新形状实测中 171 项通过同路径核对，其中 158 项低于 20%。
这些是全量验证的统计。这里的 CPU 入口覆盖上述三种采样 mask 路径。
