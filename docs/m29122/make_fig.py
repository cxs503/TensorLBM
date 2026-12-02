#!/usr/bin/env python3
"""m29122 交差审计图：m18081 CASE-RAYLEIGH-TAYLOR 终速 ref vs got（C=3 主口径 / C=1 备口径）。

数据零手抄：从仓内 artifacts/round2/acceptance.json（PR#2160 入 git）+ 本单独立复跑
/tmp/rt_repro_audit/A033_l064_g2e-4/case.json 程序化注入。
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WT = Path("/root/tp-agent/work/m29122")
acc = json.loads((WT / "benchmarks/case_pool/rayleigh_taylor/artifacts/round2/acceptance.json").read_text())
# 本单独立复跑（A033_l064_g2e-4）
repro = json.loads(Path("/tmp/rt_repro_audit/A033_l064_g2e-4/case.json").read_text())

# 只取 allen_cahn 三例 + legacy bgk 对照
rows = [c for c in acc if c["name"] in ("A050_l064_g1e-4", "A050_l064_g2e-4", "A033_l064_g2e-4", "A050_l064_g2e-4_legacy")]
labels = [c["name"].replace("_l064", "").replace("_legacy", "*") for c in rows]
u_b = [c["u_b"] for c in rows]
# C=1 参考（round-2 所用，= acceptance.json 的 ref 字段）
ref_c1 = [c["ref"] for c in rows]
# C=3 参考（round-3 锁定主口径）：u_ref(C=3) = u_ref(C=1) / sqrt(3)
import math
ref_c3 = [r / math.sqrt(3.0) for r in ref_c1]

err_c1 = [(b - r) / r * 100.0 for b, r in zip(u_b, ref_c1)]
err_c3 = [(b - r) / r * 100.0 for b, r in zip(u_b, ref_c3)]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
x = range(len(rows))
ax = axes[0]
ax.bar([i - 0.2 for i in x], u_b, width=0.4, label="got u_b (sim)", color="#2b7bba")
ax.bar([i + 0.2 for i in x], ref_c3, width=0.4, label="ref C=3 (locked, 2-D primary)", color="#d62728")
ax.plot(list(x), ref_c1, "k--o", ms=5, label="ref C=1 (round-2, back-solved)")
ax.set_xticks(list(x))
ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
ax.set_ylabel("terminal velocity u_b (lattice)")
ax.set_title("RT terminal velocity: got vs two reference conventions")
ax.legend(fontsize=7)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.bar([i - 0.2 for i in x], err_c3, width=0.4, label="err vs C=3 (primary)", color="#d62728")
ax.bar([i + 0.2 for i in x], err_c1, width=0.4, label="err vs C=1 (alt)", color="#2b7bba")
ax.axhline(10, color="k", ls=":", lw=1)
ax.axhline(-10, color="k", ls=":", lw=1)
ax.text(len(rows) - 0.4, 11, "±10% gate", fontsize=7)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
ax.set_ylabel("relative error (%)")
ax.set_title("Error vs reference convention (C=3 primary: 4/4 FAIL)")
ax.legend(fontsize=7)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=110)
png_b64 = base64.b64encode(buf.getvalue()).decode()
out = WT / "docs/m29122/fig_rt_audit.png"
out.write_bytes(buf.getvalue())
print("FIG:", out, len(buf.getvalue()), "bytes")

# 数值表（程序化注入，零手抄）
table = []
for c, l, e1, e3 in zip(rows, labels, err_c1, err_c3):
    table.append({
        "case": c["name"], "scheme": c["scheme"], "A": c["A"], "g": c["g"],
        "u_b_got": round(c["u_b"], 5), "ref_C1": round(c["ref"], 5),
        "ref_C3": round(c["ref"] / math.sqrt(3.0), 5),
        "err_C1_pct": round(e1, 2), "err_C3_pct": round(e3, 2),
        "sigma_err_pct": round(c["sigma_err"], 2), "phi_max": c["phi_max"],
    })
# 本单独立复跑行
table.append({
    "case": "A033_l064_g2e-4 (audit repro)", "scheme": "allen_cahn", "A": 1/3, "g": 2e-4,
    "u_b_got": round(repro["u_bubble_sim"], 5), "ref_C1": round(repro["u_ref_alt"], 5),
    "ref_C3": round(repro["u_bubble_ref"], 5),
    "err_C1_pct": round(repro["u_bubble_rel_error_pct_alt_C1"], 2),
    "err_C3_pct": round(repro["u_bubble_rel_error_pct"], 2),
    "sigma_err_pct": round(repro["sigma_rel_error_vs_viscous_pct"], 2),
    "phi_max": 1.0,
})
(WT / "docs/m29122/audit_table.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))
print("TABLE rows:", len(table))
print("png_b64_len:", len(png_b64))
(WT / "docs/m29122/fig_rt_audit.b64").write_text(png_b64)
