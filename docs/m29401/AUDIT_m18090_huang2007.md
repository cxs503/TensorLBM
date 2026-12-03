# 交差审计 m18090：XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION（TensorLBM）

**审计单**: m29401（board-audit 席位）
**被审对象**: m18090（第 2 轮·调研结合，status=succeeded，PR 2162 merged）
**锚点**: XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION
**裁定**: **L2**（独立功能实现；L3/L4 门未过）

---

## ① 案例介绍

m18090 交付 TensorLBM 新模块 `src/tensorlbm/contact_angle_inversion/`：
Shan-Chen 伪势 LBM 座滴接触角标定反演法（Huang 2007 思想的经验实现）——
在目标网格上实测 θ(f_w) 曲线，插值反演 θ_target→f_w，把 Young 关系的
系统误差（前轮 m15470 实测 40-90°）压到 <3%。

交付件（merged commit 4ce16b84c，"2 个文件被门禁滤除"）：

| 文件 | 状态 |
|---|---|
| src/tensorlbm/contact_angle_inversion/__init__.py (52 行) | 在 origin/main |
| src/tensorlbm/contact_angle_inversion/calibration.py (452 行@merge) | 在 origin/main（后被 m22841/m23004 扩至 531 行） |
| src/tensorlbm/contact_angle_inversion/validate.py (252 行) | 在 origin/main（m18090 后未再改动） |
| docs/XVAL_LBM_HUANG2007_CONTACT_ANGLE_INVERSION.md (185 行) | 在 origin/main |
| artifacts/xval_huang2007_contact_angle_inversion/validation_result.json | **被门禁滤除，不在 origin/main**（仅存于 pre-merge commit c28f01b4d） |

## ② 审计方法（三件套逐项核真）

1. **run_artifacts**：`git show c28f01b4d:artifacts/.../validation_result.json` 取回工件原文，
   与 docs 报告数字逐项对账；`git log --diff-filter=D` 与 merge commit stat 核滤除事实。
2. **benchmark 裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases
   WHERE anchor_slug='XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION'` → **0 行**（postgres 直连）。
   基准判据表无本锚点行，got 数值无 DB 注册参考可裁。
3. **repro_cmd 可执行性**：文档命令 `cd /srv/tensor/agent/work/m18090 && python
   src/tensorlbm/contact_angle_inversion/validate.py`——工作树已回收（/root/tp-agent/work/ 无
   m18090）；且当前 main 的 validate.py main() 用生产配置（128×64, R=15, 8000 步, 11+4 点），
   与工件配置（64×32, R=8, 2000 步, 7+3 点）**不一致**→ 文档命令无法复现工件数值。
   本单独立冒烟复跑（48×24, R=6, 1200 步, 3 点, 6.9 s）：calibrate/invert/forward 闭环自洽，
   slope_ratio=4.36（工件 3.17、文献 4.17 同量级），neutral_fw_measured=0.63（工件 0.65）。
4. **报告六段**：docs/XVAL_LBM_HUANG2007_CONTACT_ANGLE_INVERSION.md ①-⑥ 齐全（问题设定/
   方法/参数表/对照表/收敛敏感性/失败模式与工件）。
5. **前科对照**：tensor_maturity_verdicts 已有同锚点两判（id=658 m17845→L2；id=993 m23004→L2），
   均因基准 0 行 + 无 integration_callers 不授 L3/L4。

## ③ 计算结果（程序化取证，零手抄）

工件 validation_result.json（c28f01b4d 取回）hold-out 3 点：

| θ_target | f_w(cal) | θ_measured | 误差 deg | 误差 % | 自报判据 15% |
|---|---|---|---|---|---|
| 100.0 | 0.5868 | 101.65 | 1.65 | 1.65% | 在带内 |
| 120.0 | 0.5268 | 123.08 | 3.08 | 2.57% | 在带内 |
| 140.0 | 0.4623 | 141.52 | 1.52 | 1.09% | 在带内 |

标定：slope_ratio=3.1748，neutral_fw_young=0.1718 vs neutral_fw_measured=0.6496。
本单冒烟复跑（独立小网格）：3 点中 2 ok/1 not_measured，slope_ratio=4.3579，
neutral_fw_measured=0.6309，invert→forward 表内往返 0.00°（插值恒等，无物理信息量——
与 id=658 审计对 m17845 的同一发现一致；物理验证须靠 hold-out LBM 重跑，本单未重跑全量，
128×64×8000 步×15 点超本地 10 min 门，如实记 WITHHELD）。

## ④ 结果图

fig1：工件 hold-out 误差 vs 15% 判据线（本单 matplotlib 生成，数据源 c28f01b4d 工件 JSON）。

## ⑤ 注意点（审计发现，按严重度）

1. **基准裁判 0 行（阻断 L4）**：tensor_benchmark_cases 无本锚点行，got 数值无注册参考可裁；
   15% 判据系任务单自报（owner 精度标准），非 DB 注册容差。
2. **run_artifact 被门禁滤除**：validation_result.json 未进 origin/main（merge commit 明示
   "2 个文件被门禁滤除"），工件级溯源只能靠 pre-merge commit c28f01b4d。
3. **repro_cmd 与工件配置不一致**：文档命令指向已回收工作树，且当前 main 的 validate.py
   生产配置 ≠ 工件配置（64×32/R=8/2000 步），工件数值不可按文档命令复现。
4. **无 integration_callers**：独立模块，wetting/__init__.py 未改，未接入主求解器/平台管线。
5. 前科一致：同锚点 id=658 曾把 m17845 的 "8/9 PASS" 主张证伪为插值恒等 + 新跑 LBM 超差；
   m18090 的 3/3 PASS 主张同样依赖 hold-out LBM 重跑背书，本单未重跑全量（预算），
   故 L4 不授，L2 授（真代码可执行已独立冒烟证实）。

## ⑥ 误差判定

- 工件 got（1.65/2.57/1.09%）vs 自报判据 15%：3/3 在带内，**<3% 亦成立**（最大 2.57%）。
- vs DB 注册基准：**无基准行，无法裁**（0 行，原因=交付未登记 tensor_benchmark_cases）。
- 本单独立复算：冒烟闭环自洽（slope_ratio 同量级、neutral 偏移同向），未重跑全量 hold-out
  LBM（超本地计算门），该项记 WITHHELD，不粉饰。

**裁定 L2**：真代码 输入→计算→输出（独立冒烟证实）；不授 L3（零调用方）；不授 L4
（基准 0 行 + 工件被滤除 + repro 配置不一致）。与同锚点前判 id=658/993 一致。
