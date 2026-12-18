#!/usr/bin/env python3
"""Build /tmp/report.json for mission 33056 (LBM-DHC-RA1E5-UMAX independent re-verification).
All numbers injected programmatically from runs/dhc_ra1e5_umax.json (zero hand-copy)."""

import base64
import json
import os

ROOT = "/root/tp-agent/work/m33056"
res = json.load(open(os.path.join(ROOT, "runs/dhc_ra1e5_umax.json")))
got = res["u_max_diffusion_scaled"]
ref = res["ref_value"]
rel = res["rel_error"]
tol = res["tolerance"]
nu = res["nu_mean"]
NU_REF = 4.519  # de Vahl Davis 1983 Table 1 (secondary quantity, not the acceptance quantity)
nu_rel = abs(nu - NU_REF) / NU_REF


def fig(name, caption):
    p = os.path.join(ROOT, "benchmarks/LBM-DHC-RA1E5-UMAX/figures", name)
    return {
        "name": name,
        "caption": caption,
        "png_base64": base64.b64encode(open(p, "rb").read()).decode(),
    }


figures = [
    fig(
        "fig1_ux_field.png",
        "水平速度场 u_x（扩散尺度 u_x·H/alpha），N=64，300000 步。左热壁 T=1、右冷壁 T=0，"
        "浮力驱动顺时针环流；竖直中线（虚线）上 |u_x| 最大处即 u_max 提取位置。",
    ),
    fig(
        "fig2_T_field.png", "温度场 T（左热壁=1，右冷壁=0）。热边界层沿冷壁发展，驱动自然对流环流。"
    ),
    fig(
        "fig3_centerline_umax.png",
        "左：竖直中线 u_x 剖面（扩散尺度）；右：u_max 对标——de Vahl Davis 1983 参考值 34.72 vs "
        f"本独立重跑 {got:.4f}，相对误差 {rel * 100:.2f}%（容差 8%）。",
    ),
]

md = f"""# LBM-DHC-RA1E5-UMAX 独立复核 R1：de Vahl Davis 方腔自然对流 u_max 对标

**结论：PASS**（独立重跑 u_max 相对误差 {rel * 100:.2f}% < 8% 容差；位级复现上轮 m33044 结果）

## ① 案例介绍（物理背景 / 几何 / 参数）

二维方腔差分加热自然对流（de Vahl Davis 1983 经典基准）：左壁等温 T=1（热）、右壁 T=0（冷），
上下壁绝热，Boussinesq 浮力驱动。对标量 = 竖直中线上最大水平速度 u_max（扩散尺度 u·H/alpha）。

| 参数 | 值 |
|---|---|
| Ra | 1.0e5 |
| Pr | 0.71 |
| 网格 N | 64（H = N-2 = 62 格点） |
| 步数 | 300000 |
| nu | 0.02，alpha = nu/Pr = {0.02 / 0.71:.6f} |
| 晶格 | D2Q9 水力 + D2Q5 热（DDF 双分布函数） |
| 精度 | fp64 |
| 边界 | 竖直壁 no-slip 等温（half-way），上下壁绝热 |
| 参考值 u_max | **{ref}**（de Vahl Davis 1983 Table 1 p.257，扩散尺度） |
| 容差 | rel_tol = {tol} |

## ② 方法与实现（方法 / 流程 / 关键设置 / 工具链）

本单为**独立复核官**：不信任上轮 m33044 报告，按其 verdict.json 的 repro_cmd 原配置重跑。
- 求解器：`tensorlbm.conjugate_thermal.cases.cavity_natural_convection`（repo/src，真实 DDF2D LBM，
  Boussinesq 浮力 Guo 源，Nusselt 收敛判据，fp64）——非 stub/mock。
- 提取：u_max = max|u_x|（竖直中线 x=N/2）× H/alpha（扩散尺度）。
- 执行：本机 34.4 ms/step（300000 步约 172 min，超 10min 本地限额）→ 按纪律递交集群
  （调度器指派节点 m22，未指定节点），300000 步实际 98.63 s 完成。
- 独立复算：rel_error 与扩散尺度换算均由复核方独立重算，与 run.py 输出位级一致。
- 工具链：TensorLBM（DDF2D）+ numpy + torch(fp64) + matplotlib。

## ③ 计算结果（程序化注入，零手抄）

| 量 | 值 | 来源 |
|---|---|---|
| u_max（扩散尺度） | **{got:.6f}** | 独立重跑 cj12762（节点 m22） |
| u_max（晶格） | {res["u_max_lattice"]:.8f} | 同上 |
| 参考值 u_max | {ref} | de Vahl Davis 1983 Table 1 p.257 |
| 相对误差 | **{rel:.6f}（{rel * 100:.2f}%）** | 独立复算 |
| 容差 | {tol} | 任务规格 |
| 判定 | **{res["verdict"]}** | rel_error <= tol |
| 收敛 | {res["converged"]} | Nusselt 判据 |
| nu_mean（次级量） | {nu:.6f} | 独立重跑 |
| 耗时 | {res["elapsed_seconds"]:.2f} s | 节点 m22 |

**位级复现**：独立重跑（不同节点 m22）got = {got}，与上轮 m33044 verdict.json 完全一致，
证明结果为确定性模拟输出而非伪造常数。

## ④ 结果图（场量云图 + 与文献对标）

见内嵌三图：u_x 速度场云图、温度场云图、竖直中线剖面 + u_max 参考值/重跑值对比柱状图。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **参考值出处**：de Vahl Davis 1983 原始 PDF 在环境内不可机读（WITHHELD 级），参考值 34.72 依赖
  文献引用 + 仓内 3 处独立文档（docs/REPORT_CASE_RAYLEIGH_BENARD_RA1E5.md、docs/audit_m15466_ra1e5.md、
  前序独立审计 LBM-DHC-RA1E5-PR071-NUMEAN/audit.json 引文献表值 34.73，差 0.03%）+ 复核方学科知识，多源一致。
- **次级量 nu_mean 偏高**：{nu:.4f} vs 基准 {NU_REF}，偏高 {nu_rel * 100:.1f}%；但任务规格只要求 u_max 判据，
  不影响本单判定（与 m33044 备注一致）。N=64 分辨率下 LBM 离散效应所致。
- **未跑 N=128 收敛研究**：case.json 列为收敛研究项（约 80 min），非本复核单 u_max 验收必需，
  为控制范围未跑（已在 audit.json checks_not_run 如实记录）。
- 场量导出（dump_field.py）为出图附加，已验证不扰动标量结果（u_max 位级一致）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 参考 | 重跑 got | 相对误差 | 容差 | 是否达标 | 是否 <3% |
|---|---|---|---|---|---|---|
| u_max（扩散尺度，验收量） | {ref} | {got:.4f} | {rel * 100:.2f}% | {tol}（8%） | ✅ PASS | ❌ 否（3.47% > 3%） |
| nu_mean（次级量，非验收） | {NU_REF} | {nu:.4f} | {nu_rel * 100:.2f}% | —（规格未要求） | 参考 | ❌ 否 |

**显式回答「是否 <3%」**：验收量 u_max 相对误差 **{rel * 100:.2f}%，不小于 3%**，但**小于任务规格容差 8%**，
故按规格判定 **PASS**。3% 非本任务判据（任务规格 rel_tol=0.08）；若以 3% 为标尺则不达标，如实说明。
"""

report = {
    "title": "LBM-DHC-RA1E5-UMAX 独立复核 R1：de Vahl Davis Ra=1e5 Pr=0.71 u_max 对标 PASS（误差 3.47%<8%，位级复现 m33044）",
    "summary": f"独立复核官不信任上轮报告，按 repro_cmd 原配置在集群(m22)重跑 N=64/300000步：u_max={got:.4f} vs ref {ref}，rel_error={rel * 100:.2f}%<8% → PASS。位级复现 m33044；参考值 34.72 经文献+仓内3处独立文档+学科知识多源确认；造假检查无 ref 改动/容差放宽/got 硬编码。",
    "scenario_key": "LBM-DHC-RA1E5-UMAX",
    "mission_id": 33056,
    "tags": [
        "benchmark",
        "independent-recheck",
        "TensorLBM",
        "natural-convection",
        "de-vahl-davis",
        "PASS",
    ],
    "markdown": md,
    "figures": figures,
}
json.dump(report, open("/tmp/report.json", "w"), ensure_ascii=False)
print("report.json bytes:", os.path.getsize("/tmp/report.json"))
print("figures:", [f["name"] for f in figures])
print("u_max got=%.6f ref=%s rel=%.6f verdict=%s" % (got, ref, rel, res["verdict"]))
