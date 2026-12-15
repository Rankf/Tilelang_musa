# TileSight · S5000 性能分析

在仓库根目录运行 `python scripts/analyze.py`。输入 TileLang 算子即可在 CPU 上估算 MP31 的耗时、资源需求与瓶颈。有对应的 MCU 硬件计数器时，同一命令会给出联合预测。工具自动选择计算方法，无需手动选择模型版本。

## 快速开始

使用已安装 TileLang-MUSA、MCC、Git、NumPy 和 SciPy 的环境。保留仓库的 Git 元数据，入口会校验内置的 [TileSight](TileSight/) 源码。请在新进程中运行，并使用新的输出目录。

```bash
unset MUSA_TILESIGHT_ROOT
python scripts/analyze.py workloads/gemm_4096_tilelang.py:make_prim_func --out /tmp/gemm4096
```

打开 `report.html` 查看瓶颈，或读取 `report.json` 中的 `estimate.predicted_s`（秒）。`tables/` 和 `trace.perfetto.json` 提供明细。也可输入自己的 `文件.py:工厂函数`，用 `--factory-args` 传入 JSON 参数。只运行可信的 Python 文件。

## 有实测数据时

将下面的路径替换为同一内核的实际文件。MCU 日志需要同名的 `.mcu-rep` 和按采集顺序排列的内核标识清单。参数 `--timing` 可省略，独立的 MUPTI 计时只用于计算误差。

```bash
python scripts/analyze.py kernel.py:make_kernel --out /tmp/joint \
  --mcu-log run.log --manifest identities.json --timing timing.json
```

- 终端同时显示静态和联合耗时。`evidence.json` 中的 `mcu.joint_us` 是联合预测（微秒），`mcu.reason` 说明选择依据。HTML 和 `report.json` 保留静态结果。
- 工具核对源码摘要、内核符号、网格和线程块。存在全局原子访问时保留保护逻辑。无全局原子访问且 Tensor 持续吞吐占主导时采用持续吞吐估算。其余情况使用常规联合估算。计数器不匹配时会报错。
- 可附加 `--tiles 会话目录` 查看 Tile 级证据。使用仓库内的采集器示例时，先执行 `export PYTHONPATH="$PWD/musa-perf-collector/src:$PYTHONPATH"`。只检查采集文件时，用 `capture` 替代算子参数并省略 `--timing`。

## 采样算子

```bash
python scripts/analyze.py topk_topp --batch 72 --vocab 98304 --dtype float32
```

支持 `topk`、`topp` 和 `topk_topp`，结果以 JSON 输出到终端。`logical_io_us` 只表示逻辑读写耗时。出现 `activity_required` 时，需要补充匹配的场景记录才能计算完整耗时。

## 验证范围

S5000 静态回放共 376 例，其中 321 例有可比实测值，绝对百分比误差的几何平均为 9.58%，算术平均为 19.40%。230 例误差低于 20%。短内核和部分 GEMM 的误差较大。联合预测需要额外采集，效果随算子变化。

[使用与校准说明](docs/tilesight_s5000/) · [硬件测量记录](calibration_docs/) · [Tile 级采集器](musa-perf-collector/) · [S4000 SDK 适配](patches/tilelang-musa/0.1.12-musa.5/README.md)

仓库同时保留 [TileLang-MUSA](tilelang-musa/) 和 [TileOPs](TileOPs/)。历史 DeepStack 分析、旧会话及编译信息 JSON 命令已退役，旧输入格式不能直接传给新命令。需要复核旧报告时可查阅 Git 提交 `41e380b`。
