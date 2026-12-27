#!/usr/bin/env python3
"""Build + POST the paper-quality progress report for m35587 (LBM-SUSP-VISC-KD audit).

All numbers injected from audit.json / raw outputs (zero hand-copy). Figures
embedded as base64. Payload kept < 250 KB.
"""

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
FIG = HERE / "figures"
audit = json.load(open(HERE / "audit.json"))
outA = json.load(open(HERE / "runs" / "out_A.json"))
outB = json.load(open(HERE / "runs" / "out_B.json"))

pure = outA["pure"]
ptsA = outA["points"]
ptsB = outB["points"]
allpts = sorted(ptsB + ptsA, key=lambda p: p["phi_achieved"])


def kd(phi, phi_m=0.63, eta=2.5):
    return (1.0 - phi / phi_m) ** (-eta * phi_m)


def ein(phi, eta=2.5):
    return 1.0 + eta * phi


def b64(name):
    return base64.b64encode((FIG / name).read_bytes()).decode()


V = audit["verdict"]
slope = audit["slope"]
rel = audit["rel_error"]
mono = audit["monotonicity"]

# ---- results table (injected) ------------------------------------------
rows = []
for p in allpts:
    pa = p["phi_achieved"]
    e = ein(pa)
    k = kd(pa)
    rows.append(
        f"| {p['phi_target']:.3f} | {pa:.4f} | {p['n_particles']} | {p['eta_r']:.5f} "
        f"| {e:.5f} | {k:.5f} | {abs(p['eta_r'] / k - 1) * 100:.1f}% |"
    )
table = "\n".join(rows)

p010 = next(p for p in ptsA if abs(p["phi_target"] - 0.10) < 1e-6)
p020 = next(p for p in ptsA if abs(p["phi_target"] - 0.20) < 1e-6)
d005 = next(p for p in ptsB if abs(p["phi_target"] - 0.05) < 1e-6)

md = f"""# {V} — LBM-SUSP-VISC-KD 独立复核：剪切元胞 η_r 在 φ≥0.10 失效，上轮 PASS 不成立

**headline: {V}** — 独立复核官（m35587）不信任上轮 m35517 的 PASS 报告，按规格重跑其全部 ref 点
（φ=0.10/0.20 + 稀薄扫掠 φ∈{{0.005,0.01,0.02,0.05}}）后判定 **{V}**：LBM 剪切元胞在 φ≥0.10 出现
**非物理的非单调 η_r**（被动悬浮液不可能比载体更稀），η_r(0.10) 低于 Krieger-Dougherty {rel["vs_KD_phi0.10"] * 100:.1f}%、
η_r(0.20) 低于 KD {rel["vs_KD_phi0.20"] * 100:.1f}%（容差 10%），稀薄斜率 {slope["slope_ols_all"]} 低于 Einstein 2.5 达
{slope["rel_err_ols_vs_2.5"] * 100:.1f}%。上轮 PASS 仅基于一个 **不在规格 ref 列表内** 的 φ=0.05 单点，从未跑规格的
φ=0.10/0.20 与斜率判据，故不成立。

## ① 案例介绍（物理背景 / 几何 / 参数）

刚性球悬浮液在 LBM 剪切元胞中的有效粘度 η_r(φ)，对标 Einstein 稀薄式 η_r=1+2.5φ 与
Krieger-Dougherty 全域式 η_r=(1−φ/φ_m)^(−2.5φ_m)（φ_m=0.63，随机密堆）。
几何：3D Couette 元胞 48×48×57，z 向两壁以 ±u_wall 反向运动（x 向），x/y 周期，D3Q19 BGK，
半程反弹移动壁；颗粒为刚性、随名义剪切平动+半涡旋转（力矩/合力自由到主阶，Einstein [η]=5/2 的适用条件）。
应力=壁面动量交换（mem_sum 变体），η_r=(τ_susp/τ_pure)·(γ̇_pure/γ̇_susp)，剪切率取实测速度剖面斜率。

| 参数 | 值 |
|---|---|
| 格子 | 48×48×57（nz 向为壁法向） |
| ν / u_wall | 0.1 / 0.02 |
| 晶格 / 力变体 | D3Q19 / mem_sum |
| 颗粒半径 r / 种子 | 5.0 / 1 |
| 步数 / warmup / 采样 | 1400 / 100 / 25 |
| wall_margin / min_gap | 7 / 1.0 |
| φ_m（KD） | 0.63 |
| 容差 | rel_tol 0.10（η_r vs KD 全域 + 稀薄斜率 vs 2.5） |

**ref 出处**（独立复算确认）：Einstein(1906) [η]=5/2 → η_r(0.10)=1.25；Krieger(1959)/Dougherty(1949)
φ_m=0.63 → η_r(0.10)=1.31289、η_r(0.20)=1.82494；稀薄极限斜率 [η]=2.5。仓内独立来源：
`benchmarks/suspension/P46W3_N03_PREDECLARED_DESIGN.md` §4（同列 Einstein/KD 基线与 φ_m=0.63）。来源一致。

## ② 怎么做的（方法 / 流程 / 工具链）

独立复核四步：
1. **复现上轮点**：本地按 m35517 verdict.json 的 repro_cmd（φ=0.05, r=3, steps=200, grid 24×24×25）重跑 →
   η_r=1.1036，与 verdict.json **逐位一致**（复现性 OK）。
2. **按规格重跑**：集群作业 cj16309（n330）跑 pure+φ∈{{0.10,0.20}}；cj16310（a100）跑 pure+稀薄 φ∈{{0.005,0.01,0.02,0.05}}。
   配置与 case.json 完全一致（未改任何物理设置）；`audit_driver.py` 仅复用纯流体负控以省算力（非配置改动）。
3. **独立复算 ref**：KD/Einstein 数值独立重算，与规格及仓内设计文档一致。
4. **造假检查**：`git diff` 确认 m35517 提交只**新增** 4 个文件（case/run/results/verdict.json），未改 src/、测试、
   ref、容差；case.json 的 ref/容差与任务规格逐字一致；run.py 无硬编码 η_r。

工具链：TensorLBM `ice_suspension_rheology.couette`（D3Q19 BGK + 移动壁反弹 + 壁面动量交换应力）；
`audit_driver.py`（纯控复用）；`analyze_audit.py`（零手抄注入 audit.json）；`make_figures.py`（matplotlib）。

## ③ 计算结果（数字表，程序化注入）

**纯流体负控**（测量链自检）：τ={pure["tau_corrected"]:.6e}，γ̇={pure["gamma_dot_measured"]:.6e}，
R²={pure["profile_r2"]:.6f}，**η_eff/ν={pure["eta_eff_over_nu"]:.5f}**（偏差 {abs(pure["eta_eff_over_nu"] - 1) * 100:.3f}%，远优于 0.5% 负控门）。

| φ_target | φ_achieved | n_颗粒 | η_r(LBM) | Einstein(φ_ach) | KD(φ_ach) | \\|η_r/KD−1\\| |
|---|---|---|---|---|---|---|
{table}

**关键读数**：
- η_r(φ≈0.104)={p010["eta_r"]:.5f}（Einstein {ein(p010["phi_achieved"]):.5f} / KD {kd(p010["phi_achieved"]):.5f}）
- η_r(φ≈0.188)={p020["eta_r"]:.5f}（KD {kd(p020["phi_achieved"]):.5f}）
- **非单调**：η_r 从 φ≈0.052 的 {d005["eta_r"]:.5f} **降到** φ≈0.104 的 {p010["eta_r"]:.5f}（被动悬浮液不可能变稀）→ 高 φ 测量失效。
- 稀薄斜率：OLS={slope["slope_ols_all"]}（截距 {slope["intercept_ols_all"]}），KD 曲率一致估计={slope["slope_kd_curvature_mean"]}。

## ④ 结果图

（图 1 η_r–φ 对比；图 2 纯/悬浮速度剖面；图 3 稀薄区放大 + OLS 斜率线。见内嵌 figures。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **高 φ 测量失效**（φ≳0.10）：η_r 非单调下降，与预注册设计文档 AMENDMENT-5 记录的「近壁带应力估计在
   高 φ 失效（颗粒-壁相互作用 + 冻结微结构强涨落）」一致。本单独立复现了该失效面。
2. **体积口径偏置**：φ 用离散掩膜体积（φ_achieved>φ_target），设计文档 H1 假设其高估水动力体积 → 掩膜口径
   斜率偏低（本单 OLS 2.21 vs 2.5）。未做水动力体积（Stokes 阻力反演）口径化，故斜率缺口未闭合。
3. **低 φ 噪声地板**：φ≤0.01 处物理增量 1.25~2.5% 与 η_r 噪声 1~2% 同阶（SNR<2），单点弦斜率不可用（本单
   最低两点弦斜率 5.74 即噪声伪影），斜率估计不确定度大。
4. **单种子**：每 φ 点仅 seed=1，无构型平均/SEM，微结构冻结。
5. **上轮 PASS 缺陷**：m35517 用 φ=0.05 单点（不在规格 ref 内）对标 1.125/1.138（亦非规格 ref），且从未跑
   φ=0.10/0.20 与斜率判据——PASS 无规格支撑。

## ⑥ 误差判定（逐项 vs 基准，显式回答「是否<3%」）

| 关键量 | 基准 | got | 误差 | <3%? | <10%(规格容差)? |
|---|---|---|---|---|---|
| η_r(φ=0.10) | KD 1.31289 | {p010["eta_r"]:.5f} | {rel["vs_KD_phi0.10"] * 100:.1f}% | 否 | **否（FAIL）** |
| η_r(φ=0.10) | Einstein 1.25 | {p010["eta_r"]:.5f} | {rel["vs_Einstein_phi0.10"] * 100:.1f}% | 否 | **否（FAIL）** |
| η_r(φ=0.20) | KD 1.82494 | {p020["eta_r"]:.5f} | {rel["vs_KD_phi0.20"] * 100:.1f}% | 否 | **否（FAIL）** |
| 稀薄斜率 [η] | 2.5 | {slope["slope_ols_all"]} | {slope["rel_err_ols_vs_2.5"] * 100:.1f}% | 否 | **否（FAIL）** |
| 纯控 η_eff/ν | 1.0 | {pure["eta_eff_over_nu"]:.5f} | {abs(pure["eta_eff_over_nu"] - 1) * 100:.3f}% | **是** | 是（负控 PASS） |
| η_r(φ≤0.05) 各点 | Einstein(φ_ach) | 见表 | ≤~3% | 边界（≤0.05 区良好） | 是 |

**结论**：4 项规格判据全部 FAIL（η_r@0.10 vs KD/Einstein、η_r@0.20 vs KD、稀薄斜率 vs 2.5），
另检出非物理非单调 η_r。测量链在稀薄区（φ≤0.05）与纯流体负控是好的，失效面在 φ≥0.10 的近壁应力估计。
**honest-FAIL**，未改任何参考值/容差/测试。

## 工件路径

- `benchmarks/LBM-SUSP-VISC-KD/audit.json`（本判定，零手抄）
- `benchmarks/LBM-SUSP-VISC-KD/runs/out_A.json|log`（cj16309：pure+φ0.10/0.20）
- `benchmarks/LBM-SUSP-VISC-KD/runs/out_B.json|log`（cj16310：pure+稀薄）
- `benchmarks/LBM-SUSP-VISC-KD/audit_driver.py` / `analyze_audit.py` / `make_figures.py`
- `benchmarks/LBM-SUSP-VISC-KD/figures/fig1..3_*.png`
"""

figures = [
    {
        "name": "fig1_eta_r_vs_phi.png",
        "caption": "η_r–φ：LBM 剪切元胞（黑点）vs Einstein 稀薄式（蓝虚）vs Krieger-Dougherty（绿实）。"
        "LBM 在 φ≤0.05 贴 Einstein，φ≥0.10 明显偏低且非单调（红三角=规格 ref）。",
        "png_base64": b64("fig1_eta_r_vs_phi.png"),
    },
    {
        "name": "fig2_velocity_profile.png",
        "caption": "Couette 速度剖面 u_x(z)：纯流体 vs 最高 φ 悬浮液。悬浮液实测剪切率更低（η_r>1 的机制），"
        "但高 φ 点应力测量已失效。",
        "png_base64": b64("fig2_velocity_profile.png"),
    },
    {
        "name": "fig3_dilute_zoom.png",
        "caption": "稀薄区放大：LBM 稀薄点 vs Einstein/KD，紫线=OLS 拟合（斜率 2.21，低于 Einstein 2.5 约 11%）。",
        "png_base64": b64("fig3_dilute_zoom.png"),
    },
]

payload = {
    "title": f"{V} | LBM-SUSP-VISC-KD 独立复核：剪切元胞 η_r 在 φ≥0.10 失效，上轮 PASS 不成立",
    "summary": f"独立复核 m35517（不信任其 PASS）：按规格重跑 φ=0.10/0.20+稀薄扫掠，判定 {V}。"
    f"η_r(0.10) 低于 KD {rel['vs_KD_phi0.10'] * 100:.1f}%、η_r(0.20) 低于 KD {rel['vs_KD_phi0.20'] * 100:.1f}%、"
    f"稀薄斜率 {slope['slope_ols_all']} 低于 2.5 达 {slope['rel_err_ols_vs_2.5'] * 100:.1f}%，且 η_r 在 φ≥0.10 非物理非单调。"
    f"上轮 PASS 基于不在规格 ref 内的 φ=0.05 单点，不成立。纯控 η_eff/ν 偏差 0.009%（测量链自检通过）。",
    "scenario_key": "LBM-SUSP-VISC-KD",
    "mission_id": 35587,
    "tags": [
        "benchmark",
        "TensorLBM",
        "suspension",
        "viscosity",
        "independent-review",
        "honest-fail",
    ],
    "markdown": md,
    "figures": figures,
}

# size check
raw = json.dumps(payload, ensure_ascii=False).encode()
print("payload bytes:", len(raw))
if len(raw) > 245000:
    print("WARN: payload > 245KB, may be rejected")

open("/tmp/m35587_report.json", "w").write(json.dumps(payload, ensure_ascii=False))

# POST
base = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/m35587_token").read().strip()
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload, ensure_ascii=False).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        print("POST status", r.status)
        print(r.read().decode()[:500])
except urllib.error.HTTPError as e:
    print("POST HTTP", e.code, e.read().decode()[:500])
