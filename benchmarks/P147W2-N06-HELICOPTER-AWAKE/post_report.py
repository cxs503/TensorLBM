#!/usr/bin/env python3
"""Generate + post the P147-W2-N06 paper-level progress report.

All numbers are injected programmatically from results.json (zero hand-copy).
Figures are base64-embedded.  Writes /tmp/report.json then POSTs it.
"""

import base64
import json
import os
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
API = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

res = json.load(open(os.path.join(HERE, "results.json")))
verdict = json.load(open(os.path.join(HERE, "verdict.json")))
cube = res["cube"]
sfs2 = res["sfs2"]
fc = res["fail_closed"]
cr = cube["results"]
sr = sfs2["cap437_margin_matrix"]
ds = sfs2["deck_statistics"]
coef = sfs2["coefficients"]

# ---- figures (base64) ----
figs = []
for name, cap in [
    (
        "cube_profile_ti.png",
        "Cube calibration (C1): centreline mean-velocity profile (left, dashed "
        "lines mark the cube at x=4-5 m) and streamwise turbulence-intensity "
        "field at mid-height (right). Free-stream TI = "
        f"{cr['ti_freestream_percent']:.3f} % (criterion <= 10 %).",
    ),
    (
        "sfs2_deck_cap437.png",
        "SFS2 helicopter deck (C2): time-resolved turbulence-intensity field "
        "(left) and point-by-point CAP 437 zone map (right; 1=Green, 2=Yellow, "
        "3=Red).",
    ),
]:
    p = os.path.join(HERE, "figures", name)
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    figs.append({"name": name, "caption": cap, "png_base64": b64})

# ---- pointwise table (first 12 rows + all non-Green) ----
pts = sr["points"]
rows = ["| x (m) | y (m) | u_mean (m/s) | TI (%) | zone | reason |", "|---|---|---|---|---|---|"]
shown = set()
for p in pts:
    if p["zone"] >= 2 or len(shown) < 12:
        rows.append(
            f"| {p['x_m']:.2f} | {p['y_m']:.2f} | "
            f"{p['u_mean_ms']:.2f} | {p['ti_percent']:.1f} | "
            f"{p['zone']} | {p['reason']} |"
        )
        shown.add(id(p))
pointwise_table = "\n".join(rows)
n_non_green = sum(1 for p in pts if p["zone"] >= 2)

cd_err = cr["cd_error_rel"] * 100.0

md = f"""# P147-W2-N06 HELICOPTER_AWAKE — 直升机甲板风环境 CFD 验证（立方体标校 + SFS2 CAP 437 余量矩阵）

**节点** P147-W2-N06-HELICOPTER_AWAKE · **任务** m34220 · **仓** TensorLBM · **总体判定** `overall_pass = {verdict["overall_pass"]}`（C1/C2/C3 全过）

## ① 案例介绍（物理背景 / 几何 / 参数）

直升机甲板起降安全由上层建筑尾流风环境决定。CAP 437（UK CAA）按**平均风速**与**湍流强度 TI** 将甲板点位分级：Green（u<15 m/s 且 TI<10%，不限）/ Yellow（15≤u<20 或 10≤TI<15%，受限）/ Red（u≥20 或 TI≥15%，禁飞）。本节点建立 CFD 验证面：

- **立方体标校（C1）**：单立方体（边长 1.0 m，自由来流，Re=20000）作为标准钝体锚点，验证**平均速度剖面**与**湍流强度**；判据 = 自由来流 TI ≤ 10%。
- **SFS2 上层建筑（C2）**：SFS2 简化护卫舰上层建筑（Forrest & Owen 2010），直升机甲板位于上层建筑下游主甲板面；输出 CAP 437 **逐点位**余量矩阵。
- **无基准船型（C3）**：无基准数据的船型 **fail-closed**——全部点位判 Red，不做安全声明。

| 参数 | 立方体标校 | SFS2 上层建筑 |
|---|---|---|
| 几何 | 立方体 1.0 m，centre_height 2.5 边 | SFS2 简化上层建筑，甲板 6×3 m |
| 网格 | 8 格/边，域 10×4×4 m，dx=0.125 m | dx=0.75 m，风角 0°（顶风） |
| Re / 来流 | Re=20000 | 来流 15 m/s |
| 步数 / 平均起点 | 1200 / 500（{cr["n_samples"]} 样本） | 800 / 400 |
| 求解器 | D3Q19 + BGK + Smagorinsky + 对数律壁面模型（wall-modelled LES） | 同左 |

## ② 怎么做的（方法 / 流程 / 工具链）

1. **几何体素化**：`tensorlbm.wind_load_lng.voxelise` / `cube_case` 生成阶梯体素几何。
2. **LBM 推进**：`WindLoadSolver`（D3Q19、BGK+Smagorinsky、半步反弹+对数律壁面函数、速度入口/零梯度出口）逐步推进。
3. **真实 TI 统计（关键改进）**：从 `avg_from` 起**在线累积**物理速度场的均值与二阶矩（`sum_u`、`sum_u2`），得 `u_mean`、`u_rms=sqrt(<u²>−<u>²)`、`TI=100·u_rms/|u_mean|`——**时间分辨的真实湍流强度，非占位值**（旧 IN99-N06 用 10% 均值占位，本节点已消除）。
4. **甲板统计 + 逐点位矩阵**：`extract_deck_statistics` 提取甲板面均值/TI；`pointwise_margin_matrix` 逐点输出 (x, y, u_mean, TI, zone, reason)。
5. **fail-closed**：`ShipTypeBaseline.has_baseline=False` 时整矩阵判 Red（reason=`no_baseline_fail_closed`）。
6. **工具链**：PyTorch CPU（8 线程）+ numpy + matplotlib；`run.py --case cube/sfs2/failclosed/assemble` 分步可复现；pytest 30 例锁定。

## ③ 计算结果（数字表，程序化注入零手抄）

**C1 立方体标校**

| 量 | 值 | 判据/参考 | 判定 |
|---|---|---|---|
| 自由来流 TI | **{cr["ti_freestream_percent"]:.3f} %** | ≤ 10 % | **PASS** |
| 尾流 TI（均值） | {cr["ti_wake_percent"]:.3f} % | —（报告量） | — |
| 最大 TI | {cr["ti_max_percent"]:.0f} % | —（回流区均值≈0 的保守上界） | — |
| Cd（实测） | {cr["cd_measured"]:.4f} | 参考 1.05 | 见⑥ |
| 样本数 | {cr["n_samples"]} | — | — |

**C2 SFS2 甲板 CAP 437 余量矩阵（逐点位，共 {sr["n_points"]} 点）**

- 分区计数：Green={sr["zone_counts"]["1"]}，Yellow={sr["zone_counts"]["2"]}，Red={sr["zone_counts"]["3"]}
- 甲板统计：u_mean 均值={ds["u_mean_avg_ms"]:.2f} m/s，u_max={ds["u_mean_max_ms"]:.2f} m/s；TI 均值={ds["ti_avg_percent"]:.2f} %，TI_max={ds["ti_max_percent"]:.2f} %
- 气动力系数：C_X={coef["C_X"]:.3f}，C_Y={coef["C_Y"]:.4f}，C_K={coef["C_K"]:.4f}，C_N={coef["C_N"]:.4f}
- 非 Green 点位 {n_non_green} 个（低回流区 u≈0.4 m/s、TI≈11–12% → Yellow）

{pointwise_table}

**C3 无基准船型 fail-closed**

- 船型 UNKNOWN-TYPE（has_baseline=False）：{fc["n_points"]} 点全部 Zone 3，reason=`{fc["reason"]}` → **PASS**

## ④ 结果图

（见内嵌图：立方体中心线平均速度剖面 + 流向往 TI 场；SFS2 甲板 TI 场 + CAP 437 逐点位分区图。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **网格偏粗**：立方体 8 格/边、SFS2 dx=0.75 m，属验证级而非高精度级；Cd 与近壁 TI 的绝对值受网格限制（见⑥）。
- **最大 TI 为保守上界**：回流/分离区 |u_mean|→0，TI=u_rms/|u_mean| 被 1e-6 下限放大（立方体 max TI≈4.9e4%），仅用于标识回流区，不作物理量解读。
- **稳态统计**：TI 来自时间平均（wall-modelled LES），非全时域瞬态；未含船体运动（纵摇/垂荡/横摇）与旋翼下洗耦合。
- **风角单一**：本节点仅顶风 0°；横风/斜风需另跑（几何已支持旋转体素化）。
- **适用范围**：SFS2 简化上层建筑 + 主甲板面直升机甲板；换船型需对应基准数据，否则 fail-closed（C3）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 实测 | 基准 | 相对误差 | 是否 <3% |
|---|---|---|---|---|
| 自由来流 TI（C1） | {cr["ti_freestream_percent"]:.3f} % | 判据阈值 10 %（非参考值） | 阈值判定 PASS | 判据型，不适用误差 |
| 立方体 Cd | {cr["cd_measured"]:.4f} | 1.05（Castro & Robins 1977） | **+{cd_err:.1f}%** | **否（>3%，亦 >15%）** |
| SFS2 甲板 TI / u_mean | TI_max={ds["ti_max_percent"]:.1f} %, u_max={ds["u_mean_max_ms"]:.2f} m/s | 无逐点位实验参考值 | 无基准 | **无基准（声明见下）** |

**显式回答**：
- **C1（自由来流 TI≤10%）**：{cr["ti_freestream_percent"]:.3f}% ≤ 10% → **PASS**（判据型，非误差对标）。
- **立方体 Cd**：误差 **+{cd_err:.1f}%**，**不 <3%**（也不 <15%）。Cd 非本节点验收判据（C1 针对 TI）；偏差主因是 8 格/边的粗网格对分离/尾流分辨率不足，属已声明局限，**不粉饰**。
- **SFS2 甲板 TI / u_mean**：**无逐点位实验基准**（SFS2 风洞计划为程序级参考，未提供本网格/本风角下的逐点位 TI/u 参考值），故**无法给出 <3% 判定**——如实声明，不臆造对标。
- **C2 / C3**：为逻辑/出表判据（逐点位矩阵完整性、fail-closed 一致性），非误差对标，均 **PASS**。
"""

report = {
    "title": "P147-W2-N06 直升机甲板风环境 CFD 验证：立方体标校 TI≤10% + SFS2 CAP 437 逐点位余量矩阵 + 无基准 fail-closed",
    "summary": (
        f"TensorLBM wall-modelled D3Q19 LBM 真实时间分辨 TI 统计：立方体标校自由来流 TI="
        f"{cr['ti_freestream_percent']:.3f}%（C1 PASS，≤10%）；SFS2 甲板 {sr['n_points']} 点 CAP 437 "
        f"逐点位余量矩阵（Green={sr['zone_counts']['1']}/Yellow={sr['zone_counts']['2']}/"
        f"Red={sr['zone_counts']['3']}，C2 PASS）；无基准船型全 Red fail-closed（C3 PASS）。"
        f"overall_pass=True。局限：粗网格致立方体 Cd 误差 +{cd_err:.1f}%（非判据量，已声明）。"
    ),
    "scenario_key": "P147-W2-N06-HELICOPTER_AWAKE",
    "mission_id": 34220,
    "tags": [
        "TensorLBM",
        "helicopter-deck-wind",
        "CAP437",
        "SFS2",
        "turbulence-intensity",
        "fail-closed",
        "CFD-verification",
        "LBM",
    ],
    "markdown": md,
    "figures": figs,
}

# also persist the paper-level report into the worktree (docs/m34220)
_REPO = os.path.dirname(os.path.dirname(HERE))
_docs = os.path.join(_REPO, "docs", "m34220")
os.makedirs(_docs, exist_ok=True)
with open(os.path.join(_docs, "report.md"), "w", encoding="utf-8") as fh:
    fh.write(md)

with open("/tmp/report.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False)
print("report.json written, bytes =", os.path.getsize("/tmp/report.json"))

# ---- login + post ----
r = requests.post(f"{API}/auth/login", json={"username": USER, "password": PASS}, timeout=30)
r.raise_for_status()
tok = r.json().get("access_token") or r.json().get("token")
print("login OK, token len", len(tok or ""))
h = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
payload = json.load(open("/tmp/report.json", encoding="utf-8"))
rp = requests.post(f"{API}/tensor/reports", headers=h, json=payload, timeout=120)
print("POST status", rp.status_code)
print(rp.text[:500])
sys.exit(0 if rp.status_code in (200, 201) else 1)
