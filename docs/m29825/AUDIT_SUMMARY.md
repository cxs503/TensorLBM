# m29825 交差审计 m29714（XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE）

**审计对象**：m29714（返修轮3，commit f21df6e07，已 succeeded）
**审计结论**：L2（与 m29142 前审一致）；gate 待机器复核（verdict id=1169）

## 三件套核验

| 工件 | 存在 | 内容 | 判定 |
|---|---|---|---|
| result.json | ✅ | 位等价 0.0；TG 1.92e-3/3.67e-4；Couette 1.23e-7/3.27e-5/3.29e-5；Poiseuille 2.94%/0.94%/2.00%/13.26%；方腔 0.3371/0.1571 FAIL | 真实 |
| benchmark.json | ✅ | 16 行全 ref=0.0→rel_error=NaN→passed=False | **缺陷** |
| verify.py | ✅ | EXIT=1，3 门失败 | **失败** |
| run_validation.py | ✅ | 语法/导入 OK，可复现 | 真实 |
| register_case.sql | ✅ | 容差文本声称方腔 0.026/0.048<15%、verify.py exit 0=pass | **误导** |
| REPORT.md | ✅ | 六段齐全，方腔 0.34>15% 如实 | 真实 |

## 独立复算（本审计）
- 位等价 200 步 max|diff|=0.0（PASS）
- aa_fused_step vs separate_step 50 步 0.0（PASS）

## 关键缺陷
1. **register_case.sql / DB 容差文本误导**（tensor_benchmark_cases id=258）：声称「方腔 0.0286/0.048<15%」实为独立实现（lid_driven_cavity.py Zou/He BC）数值，融合内核实测 0.337/0.157 FAIL——与 m29142 前审「不可复现」结论一致。
2. **benchmark.json 结构缺陷**：全部 ref=0.0 使 rel_error=NaN、passed=False，不构成「ref vs got 数值对照」。
3. **verify.py 机器裁判失败**：EXIT=1（cavity_L32/L64/overall 3 门），与 DB 声称「exit 0=pass」矛盾。
4. **总体 15% 门未过**：方腔 L2_u=0.337>15%。
5. **无测试**：tests/ 无本锚点测试。
6. **无 tensor_reports 报告**：mission_id=29714 在 tensor_reports 0 行。

## 判级依据
- L2（独立功能实现）：核心内核真实（位等价/TG/Couette/Poiseuille 全过）✅
- L3（系统集成）：solver.py:STEP_KERNELS、__init__.py 导出存在 ✅
- L4（基准验证）：benchmark.json 缺陷 + register_case.sql 误导 + verify.py 失败 ❌
- 结论：L2（最高诚实支持级；L4 未达）
