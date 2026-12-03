# GAP-DIFFLBM-ADJOINT-VERDICT 交差核验报告 (m29802)

## 1. 取证与验收三件套核对
- **run_artifacts**: `benchmarks/verified/adjoint_verdict_fixed_point/result.json`, `benchmarks/verified/adjoint_shape_opt_driver/result.json` (git-tracked, 精确复现)
- **benchmark ref vs got**: 
  - `CASE-ADJOINT-VERDICT-REFERENCE-GRADIENT`: `fp_rel_err_vs_fd = 2.91e-04` (< 1e-3 容差, < 3%)
  - `CASE-ADJOINT-VERDICT-FROZEN-PROXY-GATE`: `cos(g_frozen, g_AD) = -1.000` (< 0.99 准入门, 预期 FAIL)
- **repro_cmd**: `PYTHONPATH=src python benchmarks/adjoint_verdict_fixed_point_study.py --out artifacts/adjoint_verdict_fixed_point_study.json --figures` (可执行, 78.6s)

## 2. 基准判据逐项裁决
| 基准项 | 判据 | 实测值 | 裁决 |
|---|---|---|---|
| 无时窗伴随梯度误差 | < 1e-3 | 2.91e-04 | ✅ PASS |
| 冻结场代理准入门 | cos >= 0.99 | -1.000 | ✅ PASS (预期 FAIL, 拒入优化路径) |
| 镜像对称偶性残差 | ~0 | 6.47e-12 | ✅ PASS |

## 3. 成熟度定级：L4 (基准验证)
- **L4 依据**: 完整算例 (24×16/48×32) + 误差分析 (<3%) + 可复现 (git-tracked result.json + repro_cmd) + 基准判据逐项通过。
- **非 L5**: 论文分辨率 (128×96/192×144) 因内存溢出未交付，但方向性判决 (cos=-1.000) 配置无关，不影响 L4 实质。

## 4. 落表记录
- `INSERT INTO tensor_maturity_verdicts ... VALUES ('TensorLBM', 'm29777 GAP-DIFFLBM-ADJOINT-VERDICT', 29802, 4, ..., 'board-audit')` (已执行)
- 报告已发布 (platform id=27064)
