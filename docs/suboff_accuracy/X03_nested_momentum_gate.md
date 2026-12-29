# X03 — 嵌套多层块结构 AMR 回流动量残差与守恒门

验证对象：`NestedStaticBlockAMR3D`（2:1 严格嵌套静态块，3/4 层，D3Q19，MRT+streaming 子循环）。
验证日期：2026-12-29（UTC）。工具：`tools/suboff_accuracy/x03_nested_momentum_gate.py`；
证据：`docs/suboff_accuracy/X03_nested_momentum_gate_result.json`；测试：`tools/suboff_accuracy/x03_test_nested_momentum_gate.py`。

## 1 背景与动机

主锚 AFF-1（Re_L=1.1647e7，C_T_exp=0.003142）需要嵌套加密作为分辨率工具。嵌套 AMR 的
coarse–fine 界面靠「面局部回流」（`apply_face_local_reflux`）保证守恒：它把 fine–coarse
净输运投影到等温碰撞守恒的 4 个矩（质量 + 3 动量），再施加到界面外链上。因此**动量守恒是
回流设计的应有之义**，但既有测试只断言 `mass_residual`（`residual.sum()`），从未验证
`momentum_residual`（`(residual[:,None]*C).sum(dim=0)`）——这是验证欠账。

## 2 复现的既有测试失败

`tests/test_nested_static_block_amr.py::test_three_level_mrt_step_remains_finite_and_conservative`
在容器内（float32 根网格）失败：

- 断言：`maximum_residual < 2.0e-11`（`ledger.residual.abs().max()`，绝对每方向阈值）。
- 实测：`maximum_residual = 6.796869759758317e-06`（3 层，50 步，seed=23）。
- 同文件其它 11 个测试通过；`test_static_block_amr.py` 的 2 层动量对照也通过。

## 3 根因定位（区分实验）

`residual = requested - applied`，其中 `applied` 在 `_apply_population_total` 里按
**float32 可表示变化**测量（`updated = (values64 + values64*factor).to(values.dtype)`，
再 `(updated.to(f64) - values64).sum()`）。所以残差 = float32 舍入误差，不是限幅
（`limited_directions=0`）。

| 精度 | 每方向残差（abs 最大） | 质量漂移（相对） | 动量残差（相对总质量） |
|---|---|---|---|
| float32（既有测试） | 3 层 9.96e-6 / 4 层 2.31e-5 | 5.995e-8 | 3 层 2.34e-9 / 4 层 7.16e-9 |
| float64（同配置） | 2.39e-15 | — | — |

结论：**残差由 float32 舍入主导（~1e-5 绝对），相对总质量仅 ~1e-9；既有 2e-11 绝对阈值
在 float32 下不可达，但守恒本身成立**。这不是守恒缺陷，是阈值口径错误（绝对 vs 相对）。

## 4 正确的守恒门（本工具）

对 3/4 层各 50 步（seed=23，根网格 12×12×14，float32）：

- 质量漂移（相对）≤ 1e-7：实测 5.995e-8 ✅
- 动量残差（相对总质量）≤ 1e-8：实测 3 层 2.34e-9 / 4 层 7.16e-9 ✅
- 全程有限且密度为正：✅（`finite_everywhere=True`、`positive_density=True`）
- 判定：`CONSERVED_AND_STABLE`

## 5 反例（只查质量的门会漏检）

合成残差 `dir1(+x)=+1, dir3(+y)=-1`：`mass_residual = 0.0`（质量门通过），但
`momentum_residual = (1, -1, 0)`（动量门判 `MOMENTUM_NOT_CONSERVED`）。证明
**必须同时查质量与动量两个矩**，否则「零质量非零动量」的界面输运会被漏掉。

## 6 局限与适用范围

- 本门是守恒验证，不是阻力/精度声明；不报 C_T，不按参考值邻近度提升任何轨迹。
- 根网格 12×12×14、50 步是容器微型冒烟；更大网格/更长轨迹的守恒由同一门在队列算例上复跑。
- 4 层残差（2.31e-5）比 3 层（9.96e-6）大，符合「更多界面 → 更多舍入累积」的预期，
  相对总质量仍 ≤1e-8。

## 7 待独立复核

- 上述数值由本工具单次运行产生（`X03_nested_momentum_gate_result.json`），
  建议异模型/异环境重跑确认。
- 既有测试阈值（2e-11）是否应改为相对口径，由测试维护方裁决（本单不改既有断言）。
