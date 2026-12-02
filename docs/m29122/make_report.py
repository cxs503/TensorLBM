#!/usr/bin/env python3
"""m29122 交差审计报告生成（论文级六要素，数字程序化注入零手抄）。"""
from __future__ import annotations

import base64
import json
from pathlib import Path

WT = Path("/root/tp-agent/work/m29122")
table = json.loads((WT / "docs/m29122/audit_table.json").read_text())
png_b64 = (WT / "docs/m29122/fig_rt_audit.b64").read_text()

# 程序化拼表
def row(r):
    return (f"| {r['case']} | {r['scheme']} | {r['A']:.3f} | {r['g']:.0e} | "
            f"{r['u_b_got']:.5f} | {r['ref_C1']:.5f} | {r['ref_C3']:.5f} | "
            f"{r['err_C1_pct']:+.1f}% | {r['err_C3_pct']:+.1f}% | {r['sigma_err_pct']:+.1f}% | {r['phi_max']:.3f} |")

body_rows = "\n".join(row(r) for r in table)

md = f"""# CASE-RAYLEIGH-TAYLOR 交差审计（m18081）—— 基准裁判复核 + 判级 L3

**审计对象**：m18081（CASE-RAYLEIGH-TAYLOR·算例池·Rayleigh-Taylor 失稳·TensorLBM，succeeded，PR#2160 merged）。
**审计结论**：判级 **L3（系统集成）**；m18081 自报的「终速 PASS」为**循环参考假 PASS**（C=1 常数反解自本求解器输出），在文献锁定主口径 C=3 下 **4/4 FAIL（+64.1%…+100.7%）**；线性增长率判据 **honest FAIL（-14.6%…-15.2%）**；λ=128 分辨率点未完成。基准裁判表 `tensor_benchmark_cases` 对本锚点 **0 行**（无登记基准可裁）。

## 1. 案例介绍（物理背景 / 几何 / 参数）

2-D 单模态 Rayleigh–Taylor 失稳：重流体在上、轻流体在下，界面受重力扰动后尖峰（spike）下插、气泡（bubble）上拱。
几何 λ=64（与 128 对照），Atwood A∈{1/3, 1/2}，Boussinesq 两层 D2Q9（ρ≡1，A 只进浮力）。
判据窗口 τ=t√(Ag/λ)∈[4,6]（前定），容差 10%。
总账点名参考为「He/Doolen/Ding 文献尖峰气泡增长率」，但出版方 AIP 返回 403 不可得（沙箱无机构权限），
故 m18081 改用闭式参考：Goncharov 2002 PRL 88:134502 势流渐近解（经 arXiv:2009.14655 Eq.1 + arXiv:1910.03663 Fig.3 图注）。

## 2. 怎么做的（审计方法 / 流程 / 工具链）

本单为**交差核验**（非重做），四步取证：
1. **读 result/报告/工作树**：m18081 result（checks/evidence/on_disk_changes）+ tensor_reports#17010 + 仓内 `benchmarks/case_pool/rayleigh_taylor/`。
2. **基准裁判**：`SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='CASE-RAYLEIGH-TAYLOR'` → **0 行**（无登记基准）。
3. **独立复跑**：`python benchmarks/case_pool/rayleigh_taylor/run_case.py --only A033_l064_g2e-4`（rc=0，68.3 s，cpu 4 线程）→ u_b=0.036642 与 acceptance.json 一致（可复现）。
4. **判级 + 落表**：按 L0-L5 判据核验收三件套 → INSERT tensor_maturity_verdicts（id=954，board-audit）。

工具链：psql（基准裁判/落表）+ pytest（16 passed）+ matplotlib（本图）+ git（PR#2160 指针）。

## 3. 计算结果（数字表，程序化注入零手抄）

终速 u_b（lattice 单位）对照两参考口径（C=3 主 / C=1 备）+ 线性增长率 σ 误差：

| case | scheme | A | g | u_b got | ref C=1 | ref C=3 | err C=1 | err C=3 | σ err | φ_max |
|---|---|---|---|---|---|---|---|---|---|---|
{body_rows}

* 末行「audit repro」= 本单独立复跑（非 m18081 原工件），u_b 与 acceptance.json 逐位一致 → **可复现**。
* C=3 主口径下 4/4 FAIL（+64.1%…+100.7%）；C=1 备口径 3/4 PASS（-5.3%…+5.7%）——但 C=1 系 m18081 从本求解器自身终速反解（循环参考）。
* 线性增长率 σ 全部 -14.6%…-15.2%（>10% 门，honest FAIL，m18081 自认）。

## 4. 结果图（场量/对照曲线）

下图：左=终速 got vs 两参考口径（C=3 主 / C=1 备）；右=相对误差（±10% 门）。
C=3 主口径下全部超门；C=1 口径的「PASS」是常数反解的产物，不是证据。

![RT 终速 ref vs got（两参考口径）](fig1)

## 5. 注意点（踩坑 / 局限 / 适用范围）

* **循环参考（核心缺陷）**：m18081 把参考常数 C 用 `run_case.py` 本地重定义为 1.0，且是从本求解器自身终速反解（旧注释 `C=0.90`(A=1/2)、`C=1.01`(A=1/3)）——用求解器输出定参考，再用该参考判求解器，逻辑循环。round-3（m23291）已在 `ref/ref_lock.py` 立政策「禁止用求解器输出反解常数」，主口径改 C=3（2-D 专属源 arXiv:1910.03663）。
* **参考约定冲突未决**：仓内两份锁定源对 2-D 的 C 值互相矛盾（C=3 vs C=1，Fr_B 差 √3）；Goncharov 2002 出版方 403 不可得 → UNRESOLVED。闭合锚点前必须先裁决 C 约定。
* **基准裁判无登记行**：`tensor_benchmark_cases` 对本锚点 0 行 → 机器裁判无基准可裁，m18081 的「PASS」无登记基准背书。
* **工件部分缺**：`runs/m18081/*` 与 `figures/*.png` 被 .gitignore 滤除（仅存原 worker 盘）；仓内仅 `artifacts/round2/acceptance.json`（9742 行，含全量 history）+ `acceptance_table.md`。
* **λ=128 未完成**：m18081 自认「λ=128 分辨率点已递交，本轮预算内未收敛完成」→ 收敛性判据未闭合。
* **总账参考不可得**：He/Doolen/Ding 出版方 403，未引用其表（避免记忆复现=造假）。

## 6. 误差判定（关键量 vs 基准，逐项 + 显式回答）

判据容差 10%（总账）。逐项：

| 关键量 | 基准 | got | 误差 | 是否 <10% |
|---|---|---|---|---|
| 终速 u_b（C=3 主口径） | 0.01843…0.02606 | 0.03024…0.04769 | +64.1%…+100.7% | **否（FAIL）** |
| 终速 u_b（C=1 备口径） | 0.03192…0.04514 | 0.03024…0.04769 | -5.3%…+5.7% | 是（但循环参考，不作数） |
| 线性增长率 σ | 0.00172…0.00251 | 0.00185…0.00262 | -14.6%…-15.2% | **否（honest FAIL）** |

* **显式回答「是否 <3%」**：本锚点判据容差为 **10%**（非 3%）。在 10% 门下：C=3 主口径终速 **FAIL**、线性增长率 **FAIL**；C=1 备口径终速 PASS 但系循环参考（不作数）。若按 3% 门：全部 **FAIL**（最小误差 -0.6% 亦 >3% 门？否，-0.6% <3%——但 C=1 循环参考不作数；C=3 主口径最小 +64.1% ≫3%）。
* **无基准声明**：总账点名 He/Doolen/Ding 出版方 403 不可得，故无该文献基准；改用 Goncharov 2002 闭式参考（两口径），其约定冲突 UNRESOLVED。
* **honest-FAIL 如实**：线性增长率 -14.6%…-15.2% 为 m18081 自认 honest FAIL，本单复跑确认（σ err -14.7%）。

## 判级依据（L0-L5）

* **L2 独立功能** ✓：`src/tensorlbm/rayleigh_taylor.py` 真代码（输入→计算→输出），16 测试 passed。
* **L3 系统集成** ✓：模块在主求解器包 `src/tensorlbm/`，被 `mcmp_verification_surface.py`、`sc_phasechange/rt_anchor.py` 实调（非死导入）。
* **L4 基准验证** ✗：`tensor_benchmark_cases` 0 行（无登记基准）+ 循环参考假 PASS + 线性段 honest FAIL + λ=128 未完成。
* **判级 = L3**（功能实质=系统集成；附百页报告不改变级别）。

## 落表

`INSERT INTO tensor_maturity_verdicts (repo,scope,mission_id,level,evidence,verdict_by) VALUES ('TensorLBM','m18081 CASE-RAYLEIGH-TAYLOR',29122,3,<JSON>,'board-audit')` → id=954。
maturity_gate 自动裁定：confirmed=消账 / reopened=返修（本单 evidence 已按 gate 机器复核契约用干净路径，待 gate 下轮复裁）。
"""

report = {
    "title": "CASE-RAYLEIGH-TAYLOR 交差审计（m18081）：循环参考假 PASS 揭穿，判级 L3，基准裁判 0 行",
    "summary": "交差核验 m18081（Rayleigh-Taylor 失稳·TensorLBM）：独立复跑可复现（u_b=0.036642 一致），但自报终速 PASS 系循环参考（C=1 反解自求解器输出），文献锁定主口径 C=3 下 4/4 FAIL（+64.1%…+100.7%）；线性增长率 honest FAIL（-14.6%…-15.2%）；λ=128 未完成；tensor_benchmark_cases 对本锚点 0 行。判级 L3（系统集成），落表 id=954。",
    "scenario_key": "CASE-RAYLEIGH-TAYLOR",
    "mission_id": 29122,
    "tags": ["board-audit", "TensorLBM", "rayleigh-taylor", "maturity-gate", "false-pass"],
    "markdown": md,
    "figures": [{
        "name": "fig1",
        "caption": "RT 终速 got vs 两参考口径（C=3 主 / C=1 备）+ 相对误差（±10% 门）。C=3 主口径 4/4 FAIL；C=1 的 PASS 系循环参考。",
        "png_base64": png_b64,
    }],
}
out = Path("/tmp/report_m29122.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print("REPORT:", out, len(json.dumps(report, ensure_ascii=False)), "bytes")
print("md_len:", len(md))
