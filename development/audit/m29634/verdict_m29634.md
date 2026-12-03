# 交差审计 m29634 → m29575（GAP-DIFFLBM-ADJOINT-VERDICT，TensorLBM）

**裁定：L4 · confirmed（消账）** · verdict 表 id=1112（repo=TensorLBM, scope=`m29575 GAP-DIFFLBM-ADJOINT-VERDICT`, verdict_by=board-audit）

## ① 对象与取证

- mission m29575：`succeeded`，PR #3216 已并入 main（merge commit 2c8e778e5，10 文件 +816/-1）。
- 报告 #26795：`published`，六段齐全（案例/方法/结果/图/注意/误差），3 图内嵌，md 3108 字符。
- 基准账 `tensor_benchmark_cases WHERE anchor_slug='GAP-DIFFLBM-ADJOINT-VERDICT'`：2 条 case（REFERENCE-GRADIENT / FROZEN-PROXY-GATE）。

## ② 验收三件套独立复核（本席复算，非自述）

| 项 | 声明 | 本席复算 | 判定 |
|---|---|---|---|
| run_artifacts 存在 | 2 个 git-tracked result.json | `benchmarks/verified/adjoint_verdict_fixed_point/result.json`、`benchmarks/verified/adjoint_shape_opt_driver/result.json` 均在 main 检出 | ✓ |
| 基准 got vs 容差 | 见基准账 | CASE-ADJOINT-VERDICT-REFERENCE-GRADIENT：got 1.565e-05 / 1.565e-05（R1 两点）/ 5.3e-06（streamwise）/ 3.19e-05（R2），容差 <1e-3 → 全部在容差内；CASE-ADJOINT-VERDICT-FROZEN-PROXY-GATE：cos 要求 ≥0.99，实测 -1.0000 / -0.9950 → FAIL（锚点预期判决：冻结场代理不可入优化路径，honest FAIL 非回归） | ✓ |
| repro_cmd 可执行 | `python benchmarks/verified/adjoint_verdict_fixed_point/run.py` | 本席实跑：verdict=PASS；g_fd=-4.773656e-03、g_fp=-4.772268e-03（rel err 2.91e-04）、g_frozen=+2.495331e-03（cos vs fp=-1.0000）、g_ship=-4.784309e-07、镜像 g 偶性 6.47e-12 —— 与入库 result.json 物理量逐项相等（仅时间戳/wall_seconds 差异，确定性复现） | ✓ |
| 测试 | 11 passed | `pytest tests/test_fixed_point_adjoint.py tests/test_adjoint_shape_opt_driver.py` → **11 passed (41.31s)** | ✓ |
| driver 集成 | pass=True | `python benchmarks/adjoint_shape_opt_driver.py --n-steps 1` → pass=True（伴随步进 C_L -6.364e-03→+1.908e-02 改善；冻结场负对照反向 -2.497e-02）；调用点 `benchmarks/adjoint_shape_opt_driver.py:121 out = fixed_point_adjoint(steady)` 实存 | ✓ |
| 实现真实性 | 真代码 | fixed_point_adjoint.py 279 行（matrix-free GMRES 转置 Krylov，`def fixed_point_adjoint` @146）、shape_gradient.py 612 行（`shape_gradient_through_flow` @456）、adjoint.py 393 行（冻结场代理，shape_derivative_only=True）——非 stub | ✓ |

## ③ 判级（L0-L5）

**L4（基准验证）**：真实流场响应伴随实现（输入→计算→输出）+ 完整算例（FD Richardson 参考 / 展开式 AD / 冻结场负对照 / 优化轨迹四路对照）+ 误差分析（fp vs FD 2.91e-04 ≪ 3% 生态线）+ 可复现（repro_cmd 实跑 PASS、工件 git-tracked）+ 集成（升力最大化循环消费伴随梯度）+ 11 测试。
不判 L5：单一已验证能力 + 论文级判决，非完整科研工程框架。
与 mission 自报 level=4 一致；gate 判据模拟（judge/impl_real/files_exist/callers_verified/has_numbers）无缺项。

## ④ 与历史 verdict 的关系

m22003（原单）曾判 L4 但 gate reopened→L1：run_artifacts 落在 gitignored 顶层 /artifacts/ 未入库。m29575 返修把工件移入 git-tracked `benchmarks/verified/<case>/result.json`（对齐 L4 范式），本席确认工件在生态检出内实存 → 原降级根因已消除。

## ⑤ 落表

```sql
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', 'm29575 GAP-DIFFLBM-ADJOINT-VERDICT', 29634, 4, '<JSON: impl_files/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd/external_anchor 全真实指针>', 'board-audit');
-- → id=1112, gate_state=pending（maturity_gate 自动裁定：confirmed=消账 / reopened=返修）
```

## ⑥ 审计限制

- 基准账 R1/R2（36x64、42x74 full 模式）got 数值取自 case 描述内记录（run_full/run.log 行），本席复算覆盖 quick 模式（24x16）；quick 与 full 配置不同，数值不直接可比，但符号/量级/判决方向一致（frozen cos=-1.0 两模式同）。
- 未重跑 full 模式（>10min 重计算，超出本审计短测试边界）；full 数值以基准账记录为准。
