# 交差审计 m29873 · XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION（TensorLBM）

**审计单**: m29890（board-audit） · **verdict id=1179**（gate_state=pending 待 maturity_gate 机器复核） · **判级 L2**

## ① 案例介绍（物理背景 / 几何 / 参数）

Huang 2007（Phys. Rev. E 76, 066701）提出基于 Shan–Chen 润湿参数 f_w 的接触角标定-反演方法：
先用一组已知接触角标定 cos(theta)–f_w 曲线（含 Huang 斜率比修正），再对目标角反演 f_w 并用 LBM 独立测量验证。
本锚点历史：m17889 独立审计否决了原始 pass 声明（独立性不成立）；m17845/m23004/m18090 三轮交差审计均判 L2（基准表 0 行）。
m29873 为返修轮 2，交付 = 模块实现 + holdout/transfer 验证轮 + estimator-budget 误差预算轮。

几何/参数（holdout 轮）：nx=64, ny=32, radius=8.0, steps=5000, wall_rows=2, tau=1.0；
gate=15%（owner 精度标准：>15% 不可接受）。

## ② 怎么做的（方法 / 流程 / 工具链）

- 实现：src/tensorlbm/contact_angle_inversion/（6 文件 1361 行：calibration.py 531 / closure.py 236 / subcell.py 169 / synthetic.py 121 / validate.py 252 / __init__.py 52）。
- 入口：`PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py`（本审计验证模块可导入，导出 calibrate/invert/forward/inversion_branches/young_prediction）。
- 验证轮：holdout（A_inband_coarse 6 行 / B_fine_transfer 3 行 / C_tau_transfer 2 行，共 11 行）+ estimator_budget（D_budget/D_dense/E_delivered/E_refined/S_synthetic）。
- 审计动作：读 mission result / 工作树 / 工件 JSON；独立复跑 tests/test_contact_angle_inversion_closure.py；查 tensor_benchmark_cases 与 tensor_maturity_verdicts 历史。

## ③ 计算结果（数字全部程序化注入自工件 JSON，零手抄）

**Holdout 轮（真实 measured vs target，11 行）**：gate_counts = measured 11 / within_gate 11 / outside 0。
分臂：A_inband_coarse max 7.71%（mean 3.72%）；
B_fine_transfer max 11.03%（mean 7.37%）；
C_tau_transfer max 7.71%（mean 5.14%）。

| row_id | arm | theta_target (deg) | f_w | theta_measured (deg) | err_deg | err_pct | within_15% |
|---|---|---|---|---|---|---|---|
| A_th090 | A_inband_coarse | 90.0 | 0.6647 | 83.06 | 6.94 | 7.71 | PASS |
| A_th0955_first | A_inband_coarse | 95.5 | 0.5991 | 95.16 | 0.34 | 0.36 | PASS |
| A_th0955_last | A_inband_coarse | 95.5 | 0.6509 | 95.86 | 0.36 | 0.38 | PASS |
| A_th096 | A_inband_coarse | 96.0 | 0.5977 | 101.41 | 5.41 | 5.64 | PASS |
| A_th096_last | A_inband_coarse | 96.0 | 0.5977 | 101.41 | 5.41 | 5.64 | PASS |
| A_th108 | A_inband_coarse | 108.0 | 0.5655 | 105.22 | 2.78 | 2.57 | PASS |
| B_th090 | B_fine_transfer | 90.0 | 0.6647 | 80.07 | 9.93 | 11.03 | PASS |
| B_th108 | B_fine_transfer | 108.0 | 0.5655 | 104.64 | 3.36 | 3.11 | PASS |
| B_th120 | B_fine_transfer | 120.0 | 0.5268 | 110.44 | 9.56 | 7.97 | PASS |
| C_th090 | C_tau_transfer | 90.0 | 0.6647 | 83.06 | 6.94 | 7.71 | PASS |
| C_th108 | C_tau_transfer | 108.0 | 0.5655 | 105.22 | 2.78 | 2.57 | PASS |

**Analytical 表（results.json analytical_comparison，9 角 30–150°；Young 关系用 Huang 标定 f_w 的预测）**：1/9 在 15% 内。

| theta_target (deg) | f_w_young | f_w_huang_coarse | theta_young_from_huang_coarse (deg) | err vs target (deg) | within_15% |
|---|---|---|---|---|---|
| 30 | 0.889 | 0.65 | 54.73 | 24.73 | FAIL |
| 45 | 0.7574 | 0.6335 | 56.12 | 11.12 | FAIL |
| 60 | 0.5859 | 0.6051 | 58.46 | 1.54 | PASS |
| 75 | 0.3861 | 0.5671 | 61.49 | 13.51 | FAIL |
| 90 | 0.1718 | 0.5241 | 64.82 | 25.18 | FAIL |
| 105 | 0.0 | 0.4765 | 68.41 | 36.59 | FAIL |
| 120 | 0.0 | 0.4264 | 72.1 | 47.90 | FAIL |
| 135 | 0.0 | 0.3773 | 75.63 | 59.37 | FAIL |
| 150 | 0.0 | 0.3319 | 78.85 | 71.15 | FAIL |

**测试**：tests/test_contact_angle_inversion_closure.py 审计方独立复跑 = 8 passed, 1 skipped, 4.67s。

## ④ 结果图

嵌入 error_comparison.png（85.8 KB base64，三图中最小者；另两张 calibration_curve / cos_theta_vs_fw 因 POST /tensor/reports >250 KB 静默失败陷阱未嵌入，原件在 artifacts/.../figures/）。
本单为审计单（纯文档/核验），无新算例，故无新场量云图；下图为被审计交付的误差比较图。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **headline 声明无工件支撑（高）**：mission result 称 "8/9 cases within 15% error"，但 (a) results.json analytical 表仅 1/9 在 15% 内；(b) 真实 holdout 为 11/11；(c) docs/m29873/REPORT.md 自己的表格显示 8/9 FAIL 而其 verdict 行写 "PASS (8/9)"——内部矛盾。"8/9" 与任何工件都对不上。
2. **基准裁判表 0 行（高）**：tensor_benchmark_cases 中 anchor_slug='XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION' 无行，got 无法对 DB 容差逐项核——基准判据（唯一裁判）缺位。
3. **独立性不成立（中）**：holdout 是同一标定表的 round-trip；benchmark_case.json 自述 "A round trip through the same calibration table does not test this criterion"；m17889 独立审计即以此否决原始 pass。
4. **calibration_monotone=false（中）**：holdout 标定曲线非单调，数据质量旗标。
5. **无集成调用方（低）**：模块为独立件，L3 不成立。
6. 适用范围：Huang 2007 标定-反演在 90–120° 带内（holdout 实测带）误差 ≤11.03%；带外（30–150° 全带）Young 预测劣化至 82%（30° 角）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

- 基准裁判表（tensor_benchmark_cases）：**0 行** → 无 DB 注册基准可逐项核，原因=该锚点从未向基准表注册 ref/tolerance 行（历史三轮审计同判）。
- 工件内 ref vs got（holdout 11 行）：max 11.03% < 15% gate，但**是否 <3%？否**——max 11.03%、mean 3.72–7.37%，多数行 >3%（仅 A_th090 7.71% 等全部 >3%）。
- analytical 表（9 角）：max 82.4%（30°），仅 1/9 <15%；**是否 <3%？否**（仅 60° 角 2.6% 达标）。
- 结论：交付的 holdout 轮在其自设 15% gate 内全过，但 (i) 基准表缺位、(ii) 独立性不成立、(iii) headline "8/9" 声明与工件矛盾——**判 L2（独立功能实现成立；L3 无集成调用方；L4 基准验证不成立）**，与历史三轮审计（verdict 658/993/1062 均 L2）一致。honest 记录，不粉饰。

## 处置

verdict id=1179 已落 tensor_maturity_verdicts（level=2, verdict_by=board-audit, gate_state=pending）。
建议返修方向：向 tensor_benchmark_cases 注册本锚点 ref/tolerance 行；用独立测量（非同一标定表 round-trip）补 L4 证据；修正 mission result 的 "8/9" 声明与报告内部矛盾。
