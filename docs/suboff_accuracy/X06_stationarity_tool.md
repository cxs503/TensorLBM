# X06 — SUBOFF 定常判定工具

## 任务
把 SUBOFF 协议 §4 的定常三件（热身 ≥2 流经、两半窗口差 ≤2%、分块 CI95 ≤1%）做成 `tools/suboff_accuracy/x06_stationarity_tool.py` 通用函数 + 测试（含反例：未定常序列必须被判「未定常」）。

## 增量说明
- 已有 `tensorlbm.force_convergence.assess_force_stationarity` 提供底层分块统计（half-drift、CI95、trend），但不封装 SUBOFF 协议要求的三件套
- 本工具封装为 `check_stationarity()`，统一返回 `StationarityVerdict`，包含三项独立检查 + 聚合判定
- 所有车道（H1–H8）均可直接调用此工具判定自己的 C_T 是否有效

## 验收
容器内冒烟：9 个单元测试全部通过（3 定常 + 2 未定常 + 4 边界/边缘情况）。

```
Ran 9 tests in 0.022s
OK
```

## 文件清单
- `tools/suboff_accuracy/x06_stationarity_tool.py` — 主工具（~200 行）
- `tools/suboff_accuracy/test_x06_stationarity_tool.py` — 测试（~150 行）

## 测试用例
| 编号 | 序列类型 | 预期 | 通过 |
|------|----------|------|------|
| S1 | 恒定 C_T | 定常 | ✓ |
| S2 | 小噪声 (σ=0.1%) | 定常 | ✓ |
| S3 | 中噪声 (σ=0.5%) | 定常 | ✓ |
| S4 | 线性漂移 (5%/FTT) | 未定常 | ✓ |
| S5 | 大振荡 (10% 振幅) | 未定常 | ✓ |
| S6 | 热身不足 (0.5 FTT) | 未定常 | ✓ |
| S7 | 空序列 | 未定常 | ✓ |
| S8 | to_dict 序列化 | 结构完整 | ✓ |
| S9 | 协议常量 | 值正确 | ✓ |

## 资源消耗
- 容器内 Python 测试，无远端算力
- 墙钟 < 1 秒
- 工具调用：~15 次
