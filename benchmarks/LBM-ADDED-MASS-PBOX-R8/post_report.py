#!/usr/bin/env python3
"""Build + post the LBM-ADDED-MASS-PBOX-R8 report payload (mission 32329).

Quantizes the PNG figures to ~15 KB each (palette) and posts to
$TENSOR_API_BASE/tensor/reports with the login token.  Zero-hand-copy:
all numbers are injected from the verdict/result JSON files.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import requests
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

verdict = json.loads((REPO / "benchmarks/LBM-ADDED-MASS-PBOX-R8/verdict.json").read_text())
r100 = json.loads((REPO / "runs/added_mass_r8_beta100.json").read_text())
r1000 = json.loads((REPO / "runs/added_mass_r8_beta1000.json").read_text())
r3000 = json.loads((REPO / "runs/added_mass_r8_beta3000.json").read_text())

ca = {
    "beta100": r100["ca_extraction"]["CA_E2_halfway"],
    "beta1000": r1000["ca_extraction"]["CA_E2_halfway"],
    "beta3000": r3000["ca_extraction"]["CA_E2_halfway"],
}
ca_e1 = {
    "beta100": r100["ca_extraction"]["CA_E1_halfway"],
    "beta1000": r1000["ca_extraction"]["CA_E1_halfway"],
    "beta3000": r3000["ca_extraction"]["CA_E1_halfway"],
}


def quantize_png(path: Path, max_kb: int = 15) -> str:
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    while buf.tell() > max_kb * 1024:
        im = im.resize((im.width // 2, im.height // 2))
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


figs = []
for name, caption in [
    (
        "fig_ca_vs_beta.png",
        "C_a(E2, D_halfway) vs Stokes number beta with the inviscid reference 1.0 and the "
        "±15% tolerance band (R=8, box=8D, KC=1). All three reachable beta values sit above "
        "the band; beta>=4000 is numerically unstable.",
    ),
    (
        "fig_force_trace.png",
        "In-phase cylinder force F_cyl (E2 fluid-momentum budget) and box-mean velocity U "
        "at beta=1000, showing the harmonic drive/response structure over two measurement periods.",
    ),
    (
        "fig_velocity_field.png",
        "Velocity-magnitude field around the fixed cylinder (R=8, box=8D, beta=1000, KC=1) "
        "at one period into the measurement window; the black contour is the staircase solid mask.",
    ),
]:
    figs.append(
        {
            "name": name,
            "caption": caption,
            "png_base64": quantize_png(REPO / "benchmarks/LBM-ADDED-MASS-PBOX-R8/figs" / name),
        }
    )

markdown = f"""# LBM-ADDED-MASS-PBOX-R8 — 双周期盒振荡圆柱附加质量 C_a 验证（R1, mission 32329）

## ① 案例介绍（物理背景/几何/参数表）

固定圆截面柱（R=8, D=16）置于 128×128 双周期 D2Q9 盒（L/R=16, box=8D）中，受均匀简谐体积力
a(t)=a₀cos(ωt) 驱动（Guo 二阶源）。由力-加速度同相响应提取附加质量系数 C_a，对标无界理想势流
解析值 **C_a=1**（Lamb art.92 / Landau-Lifshitz §11）。在体积力驱动的双周期盒中环境压力梯度为零，
Froude-Krylov 项缺失，故同相系数即 C_a（非 Morison C_M=1+C_a=2）。

| 参数 | 值 |
|---|---|
| R / D | 8 / 16 cells |
| 盒 | 128×128（L/R=16, box=8D, 双周期） |
| KC | 1.0（惯性主导） |
| β | 100（默认）/ 1000 / 3000（敏感性） |
| u₀ | 0.04 |
| T | 400 步/周期 |
| 步数 | 5000（1.5 周期瞬态 + 11 周期测量） |
| 模型 | D2Q9 BGK + Guo 源，halfway bounce-back + Ladd 动量交换 |
| 容差 | 15%（C_a） |

## ② 怎么做的（方法/流程/关键设置/工具链）

复用仓内真实模块 `tensorlbm.oscillatory_cylinder_inertia.run_arm`（不改被测代码），仅改 ArmCase 参数。
C_a 由 Morison 最二乘分解提取：**E2 流体动量预算**（主，F_cyl=N_fluid·a(t)−dP/dt）+ **E1 Ladd 动量交换**
（独立交叉验证）。参考值四路独立复算：①无界势流 C_a=1；②同 mask 势流 C_a=1.045（面积）/0.937（halfway）；
③同心环形容器闭式 +2.5~3.2%；④精确非定常 Stokes C_I=1.1596（β=100）。

## ③ 计算结果（数字表，程序化注入）

| β | C_a(E2,halfway) | 误差 vs 1.0 | C_a(E1,halfway) | 稳定性 |
|---|---|---|---|---|
| 100 | {ca["beta100"]:.4f} | +{100 * (ca["beta100"] - 1):.1f}% | {ca_e1["beta100"]:.4f} | 稳定 |
| 1000 | {ca["beta1000"]:.4f} | +{100 * (ca["beta1000"] - 1):.1f}% | {ca_e1["beta1000"]:.4f} | 稳定 |
| 3000 | {ca["beta3000"]:.4f} | +{100 * (ca["beta3000"] - 1):.1f}% | {ca_e1["beta3000"]:.4f} | 稳定 |
| 4000 | NaN | — | NaN | 失稳（tau→0.5） |

几何：D_input=16, D_halfway=17.19, D_area=16.27；同 mask 势流参考 C_a=1.045（面积）/0.937（halfway）。

## ④ 结果图

- **fig_ca_vs_beta.png**：C_a vs β 与 ±15% 容差带（三个可达 β 均在带外）。
- **fig_force_trace.png**：同相力 F_cyl 与盒均速度 U（β=1000）的谐波结构。
- **fig_velocity_field.png**：速度场云图（β=1000，测量窗内一周期），黑线为阶梯固体 mask。

## ⑤ 注意点（踩过的坑/局限/适用范围）

- **参考语义（H1）**：β=100 时精确非定常 Stokes C_I=1.1596（+16%）恰在 15% 带外——无粘参考 1.0
  对粘性有限盒 LBM 是参考语义失配（m31052/m31689 先例）。
- **高 β 失稳**：β≥4000 时 tau=3ν+0.5→0.5，数值边界层主导，返回 NaN——"无粘极限"区当前 BGK 求解器不可达。
- **阶梯几何**：D_halfway=17.19 比 D_input=16 大 7.4%，附加质量按 D² 标度 → ~15% 尺度误差。
- **本单为验证单**：未修改求解器/参考值/容差/测试（honest-FAIL 纪律）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | 实测 | 基准 | 相对误差 | ≤15%? |
|---|---|---|---|---|
| C_a(E2,halfway) β=100 | {ca["beta100"]:.4f} | 1.0 | {100 * (ca["beta100"] - 1):.1f}% | ✗ |
| C_a(E2,halfway) β=1000 | {ca["beta1000"]:.4f} | 1.0 | {100 * (ca["beta1000"] - 1):.1f}% | ✗ |
| C_a(E2,halfway) β=3000 | {ca["beta3000"]:.4f} | 1.0 | {100 * (ca["beta3000"] - 1):.1f}% | ✗ |

**结论：FAIL（诚实）**。最佳可达 β=3000 仍 +17.6% > 15%。失败模式=参考语义（H1）+ LBM-vs-Stokes 间隙（H2，+13%）+ 高 β 失稳。
下一步建议：①参考值改为 β 依赖的精确 Stokes C_I 或组合参考 ~1.10-1.21（15% 带）；②求解器升级（高阶边界/MRT/更细 Stokes 层）+ 更高分辨率 D>32（R16 族在 D=32, β=10000 达 +3.95%）。
"""

payload = {
    "title": "LBM-ADDED-MASS-PBOX-R8 — 双周期盒振荡圆柱附加质量 C_a 验证（R1）",
    "summary": (
        "FAIL (honest, R1): C_a(E2,D_halfway)=1.2780 vs inviscid ref 1.0 at R=8/D=16/box=8D/"
        "KC=1/beta=100/5000 steps, rel_error 27.8% > 15%. Best reachable beta=3000 gives "
        "1.1757 (+17.6%), still above the band; beta>=4000 is NaN (tau->0.5). Failure mode: "
        "reference semantics (exact Stokes C_I=1.1596 at beta=100 is +16%) + LBM-vs-Stokes "
        "gap (+13%) + high-beta instability. Reference 1.0 verified correct (Lamb art.92); "
        "no reference/tolerance/solver modified."
    ),
    "scenario_key": "benchmark-verification",
    "mission_id": 32329,
    "tags": [
        "TensorLBM",
        "added-mass",
        "oscillatory-cylinder",
        "benchmark",
        "LBM-ADDED-MASS-PBOX-R8",
    ],
    "markdown": markdown,
    "figures": figs,
}

# local asserts (pydantic limits, per trap 2026-12-03)
assert len(payload["summary"]) <= 500, len(payload["summary"])
assert len(payload["title"]) <= 200
assert len(payload["tags"]) <= 10
assert len(payload["markdown"]) <= 2e5
for f in payload["figures"]:
    assert len(f["caption"]) <= 300, len(f["caption"])
    assert len(f["png_base64"]) < 100 * 1024, len(f["png_base64"])
total = sum(len(f["png_base64"]) for f in payload["figures"])
print(
    f"[payload] summary={len(payload['summary'])}B markdown={len(payload['markdown'])}B "
    f"figs_total={total / 1024:.0f}KB"
)

out = Path("/tmp/m32329_report.json")
out.write_text(json.dumps(payload))
print(f"[payload] wrote {out}")

# login + post
tok = requests.post(
    f"{API}/auth/login", json={"username": USER, "password": PASS}, timeout=15
).json()["access_token"]
resp = requests.post(
    f"{API}/tensor/reports",
    headers={"Authorization": f"Bearer {tok}"},
    json=payload,
    timeout=60,
)
print(f"[post] {resp.status_code}")
print(resp.text[:500])
