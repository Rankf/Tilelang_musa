# S5000 性能分析指南

从[仓库首页](../../README.md)开始。所有日常分析均使用 `scripts/analyze.py`。

| 使用场景 | 说明 |
| --- | --- |
| TileLang 源码、PrimFunc 或工厂函数 | [参数、公式和验证范围](unified_s5000.md) |
| TopK、TopP、TopKTopP | [采样参数与场景记录](musa_sampling.md) |
| 核对 MCU、Tile 会话和 MUPTI 数据 | [文件格式与匹配条件](../../TileSight/tilesight/tilelang/s5000_evidence.md) |

命令返回 0 表示完成，2 表示输入、环境或运行异常，3 表示拒绝预测或 Tile 只匹配了部分记录。请先检查终端提示。联合结果见 `evidence.json`，采样结果直接写入标准输出。
