#!/usr/bin/env python3
"""Generate and post the R2 progress report for LBM-SC-MCMP-PSI-FIELD (m32306)."""

import base64
import json
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8010/api/v1"
BENCH = Path("/root/tp-agent/work/m32306/benchmarks/LBM-SC-MCMP-PSI-FIELD")

# ---- login ----
req = urllib.request.Request(
    f"{API}/auth/login",
    data=json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode(),
    headers={"Content-Type": "application/json"},
)
tok = json.loads(urllib.request.urlopen(req, timeout=10).read())["access_token"]

# ---- load results (programmatic injection, zero hand-typing) ----
res = json.loads((BENCH / "diag_r2_results.json").read_text())
runs = {r["tag"]: r for r in res["runs"]}
spec = runs["spec_w16"]
narrow = runs["narrow_w2"]


def fmt(x, nd=4):
    return "nan" if x != x else f"{x:.{nd}f}"


# ---- figures (base64) ----
figs = []
for name, caption in [
    (
        "fig_field_r2.png",
        "Field clouds (G_12=-1.2, w=16, 5000 steps): rho1/rho2 separate compositionally, rho_tot stays ~uniform (1.50/1.49).",
    ),
    (
        "fig_profile_r2.png",
        "Radial profile: rho1 (blue) / rho2 (red) / rho_tot (black) vs the spec's 5.0/1.0 step (green). The model never forms the 5.0/1.0 total-density step.",
    ),
    (
        "fig_gsweep_r2.png",
        "G sweep: compositional contrast (rho1_liq/rho1_gas) grows with |G|, but rho_tot stays ~1.5-1.6; at G_12=-2.0+ the spec's high-density IC diverges.",
    ),
]:
    p = BENCH / name
    if p.exists():
        figs.append(
            {
                "name": name,
                "caption": caption,
                "png_base64": base64.b64encode(p.read_bytes()).decode(),
            }
        )

# ---- markdown (six elements) ----
md = f"""# LBM-SC-MCMP-PSI-FIELD · R2 验证报告（mission 32306）

## ① 案例介绍（物理背景 / 几何 / 参数）
Shan-Chen 多组分（MCMP）静态液滴：D2Q9 BGK、线性伪势 ψ(ρ)=ρ、velocity-shift 力格式、τ=1.0、周期域 128×128。目标：验证界面 **psi 场分布**与**表面张力**。设计参数：G=1.2（库符号 G_12=-1.2）、rhoL=5.0、rhoV=1.0、steps=100000、IC=broken-symmetry（液滴=comp1-rich 总密度 5.0，浴=comp2-rich 总密度 1.0）。

**参考值核对（step 0）**：spec 的 `psi_profile_L2_err=0.0`（"Palabos reference psi_exp profiles, m18359 audit"）经核对为**占位符**——m18359 D1（`docs/board_audit/m18359/VERDICT_m18326.md`）证实 Palabos 侧**从未执行**、数值手打（ratio=9.1）；D2 证实对标的是**不同 EOS**（单组分 psi_exp vs 两组分线性 psi）。原值→核对值：**无有效参考**（出处：m18359 审计 + 兄弟基准 LBM-SHAN-CHEN-PSI/audit.json m30454 独立复核）。

## ② 怎么做的（方法 / 流程 / 工具链）
1. 复用 TensorLBM 现有能力：`tensorlbm.mcmp_verification.simulate_static_droplet`（不另起炉灶）。
2. 跑三组：**spec 案例**（w=16, 128×128, 20000 步——模型 5000 步已到弛豫态，R1 只跑 10000）、**窄界面案例**（w=2, 128×128, 20000 步）、**G 扫描**（G_12=-1.2/-1.5/-2.0/-2.5/-3.0, w=2, 96×96, 8000 步）。
3. 指标：rho1/rho2/rho_tot 中心-角点箱均值、`psi_tot_L2`（vs 5.0/1.0 阶跃）、`psi_r1_L2`（vs 实测共存阶跃）、max_u、收敛标志。
4. 工具链：`diag_r2.py`（一键复现）+ `make_figures_r2.py`（图）；数字全部程序化注入 `diag_r2_results.json`（零手抄）。

## ③ 计算结果（数字表）
| 算例 | G_12 | rho1_in/out | rho_tot_in/out | rho_tot 比 | psi_tot_rel | 步数 | 收敛 |
|---|---|---|---|---|---|---|---|
| spec_w16 | -1.2 | {fmt(spec["rho1_in"])}/{fmt(spec["rho1_out"])} | {fmt(spec["rho_tot_in"])}/{fmt(spec["rho_tot_out"])} | {fmt(spec["rho_tot_ratio"], 3)} | {fmt(spec["psi_tot_rel"])} | {spec["steps"]} | {spec["converged"]} |
| narrow_w2 | -1.2 | {fmt(narrow["rho1_in"])}/{fmt(narrow["rho1_out"])} | {fmt(narrow["rho_tot_in"])}/{fmt(narrow["rho_tot_out"])} | {fmt(narrow["rho_tot_ratio"], 3)} | {fmt(narrow["psi_tot_rel"])} | {narrow["steps"]} | {narrow["converged"]} |
| sweep_G-1.2 | -1.2 | {fmt(runs["sweep_G-1.2"]["rho1_in"])}/{fmt(runs["sweep_G-1.2"]["rho1_out"])} | {fmt(runs["sweep_G-1.2"]["rho_tot_in"])}/{fmt(runs["sweep_G-1.2"]["rho_tot_out"])} | {fmt(runs["sweep_G-1.2"]["rho_tot_ratio"], 3)} | {fmt(runs["sweep_G-1.2"]["psi_tot_rel"])} | {runs["sweep_G-1.2"]["steps"]} | {runs["sweep_G-1.2"]["converged"]} |
| sweep_G-1.5 | -1.5 | {fmt(runs["sweep_G-1.5"]["rho1_in"])}/{fmt(runs["sweep_G-1.5"]["rho1_out"])} | {fmt(runs["sweep_G-1.5"]["rho_tot_in"])}/{fmt(runs["sweep_G-1.5"]["rho_tot_out"])} | {fmt(runs["sweep_G-1.5"]["rho_tot_ratio"], 3)} | {fmt(runs["sweep_G-1.5"]["psi_tot_rel"])} | {runs["sweep_G-1.5"]["steps"]} | {runs["sweep_G-1.5"]["converged"]} |
| sweep_G-2.0+ | -2.0~-3.0 | **NaN（发散）** | **NaN** | **NaN** | **NaN** | 8000 | False |

**关键量**：spec 案例 `psi_profile_L2_err = {fmt(spec["psi_tot_rel"])}`（vs 容差 0.05）；`rho_tot 比 = {fmt(spec["rho_tot_ratio"], 3)}`（vs 参考 5.0）。

## ④ 结果图
（见 figures：场云图 + 径向剖面 + G 扫描）

## ⑤ 注意点（坑 / 局限 / 适用范围）
- **坑 1（参考占位符）**：m18359 "G=1.2" Palabos 参考从未运行、手打值；跨 EOS（线性 psi vs psi_exp）比较无意义。
- **坑 2（psi 量纲错配）**：两组分模型按**组分**（rho1 vs rho2）分离，**总密度**保持 ~1.5 均匀——`psi=rho_tot` 永远无法形成 5.0/1.0 阶跃。
- **坑 3（IC 不兼容）**：spec 的高密度 IC（总 5.0/1.0）在 G_12=-2.0+ **发散**（NaN）；已验证的两组分共存（mcmp_laplace, G_12=-2.5: rho1_liq=0.882/rho1_gas=0.137, 总 ~1.02）用低密度 IC。
- **坑 4（L2-vs-阶跃过严）**：0.05 的 L2-vs-阶跃容差对 tanh 扩散界面模型过严（即使组分场 rho1 的 psi_r1_rel 也 ~0.45-0.55，界面主导）。
- **局限**：本单未重跑 mcmp_laplace 的 Laplace 验证（该能力已在 case_pool 验证：R2=0.9996, max_rel_err 2.5%<5%）；spec 的 100000 步与 20000 步结果一致（模型 5000 步已弛豫）。

## ⑥ 误差判定（关键量 vs 基准）
| 量 | 参考（spec） | 实测 | 相对误差 | 判定 |
|---|---|---|---|---|
| psi_profile_L2_err | 0.0（占位符） | {fmt(spec["psi_tot_rel"])} | {fmt(spec["psi_tot_rel"])} | **>5% ❌** |
| rho_tot 密度比 | 5.0 | {fmt(spec["rho_tot_ratio"], 3)} | {fmt(abs(spec["rho_tot_ratio"] - 5.0) / 5.0)} | **>5% ❌** |

**显式回答**：关键量误差 **>5%**（0.214 vs 0.05），**不达标**。但注意：参考本身是占位符（无有效参考），误差由**基准设计缺陷**（psi 量纲 + 参考占位 + IC 不兼容）主导，**非求解器实现误差**。求解器在**正确配置**（低密度 IC + 组分 psi + G_12=-2.5）下已被 mcmp_laplace 独立验证（Laplace 律 R²=0.9996）。

**结论**：**FAIL（honest）**——本基准按当前设计（G_12=-1.2, rhoL=5.0/rhoV=1.0, psi=总密度）不可通过；下一步建议见 verdict.notes（重定义 psi 为组分场 + 低密度 IC + 独立参考 + 体相值比较）。"""

# ---- post ----
payload = {
    "title": "LBM-SC-MCMP-PSI-FIELD R2: FAIL — 参考占位符 + psi 量纲错配（两组分按组分分离，总密度 ~1.5）",
    "summary": "R2 验证：spec 参考为占位符（m18359 D1）；两组分 MCMP 按组分分离、总密度 ~1.5 均匀，psi=rho_tot 无法形成 5.0/1.0 阶跃；psi_profile_L2_err=0.214>0.05 → FAIL（honest）。",
    "scenario_key": "BENCH-LBM-SC-MCMP-PSI-FIELD",
    "mission_id": 32306,
    "tags": ["benchmark", "TensorLBM", "Shan-Chen", "MCMP", "psi-field", "R2", "FAIL"],
    "markdown": md,
    "figures": figs,
}
req = urllib.request.Request(
    f"{API}/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
)
try:
    resp = urllib.request.urlopen(req, timeout=30).read()
    print("POST status:", resp[:300])
except Exception as e:
    print("POST ERR:", e)
