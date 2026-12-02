#!/usr/bin/env python3
"""m29529 交差审计 m23013：报告值 vs 本单在 m23013 提交(f6091fe4c)复跑值。

数据源（零手抄）：
- 报告值: docs/m23013/analysis_summary.json (sha256=fcabed01...) + REPORT.md 表格
- 复跑值: 本单在 /root/tp-agent/work/.audit_m23013 (HEAD=f6091fe4c) 实跑
  audit_dens5   = --fast --density-ratio 5.0 (120 步, 对应报告「冒烟/密度比测试」行)
  audit_std300  = 240x160 标准参数 300 步 (对应报告「标准测试」行)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
W = Path("/root/tp-agent/work/.audit_m23013")

rep = json.loads((HERE.parent / "m23013" / "analysis_summary.json").read_text())
dens5 = json.loads((W / "outputs/droplet_impact/audit_dens5/run_metadata.json").read_text())
std = json.loads((W / "outputs/droplet_impact/audit_std300/run_metadata.json").read_text())

rows = [
    ("mass_drift @120 (dens5)", rep["density_ratio_test"]["final_mass_drift"], dens5["final_metrics"]["relative_phase_mass_drift"]),
    ("max_speed @120 (dens5)", rep["density_ratio_test"]["final_max_speed"], dens5["final_metrics"]["max_speed"]),
    ("phi_min @120 (dens5)", rep["density_ratio_test"]["phi_min"], dens5["final_metrics"]["phi_min"]),
    ("phi_max @120 (dens5)", rep["density_ratio_test"]["phi_max"], dens5["final_metrics"]["phi_max"]),
    ("centroid_y @120 (dens5)", rep["density_ratio_test"]["final_centroid_y"], dens5["final_metrics"]["liquid_centroid_y"]),
    ("mass_drift @300 (std)", rep["gh408_short"]["final_mass_drift"], std["final_metrics"]["relative_phase_mass_drift"]),
    ("max_speed @300 (std)", rep["gh408_short"]["final_max_speed"], std["final_metrics"]["max_speed"]),
    ("phi_min @300 (std)", rep["gh408_short"]["phi_min"], std["final_metrics"]["phi_min"]),
    ("phi_max @300 (std)", rep["gh408_short"]["phi_max"], std["final_metrics"]["phi_max"]),
    ("centroid_y @300 (std)", rep["gh408_short"]["final_centroid_y"], std["final_metrics"]["liquid_centroid_y"]),
]

labels = [r[0] for r in rows]
reported = np.array([r[1] for r in rows])
repro = np.array([r[2] for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
x = np.arange(len(labels))
w = 0.38
axes[0].bar(x - w / 2, reported, w, label="reported (m23013)", color="#4878a8")
axes[0].bar(x + w / 2, repro, w, label="reproduced @f6091fe4c", color="#d95f02")
axes[0].set_xticks(x, labels, rotation=40, ha="right", fontsize=7.5)
axes[0].set_title("reported vs reproduced (absolute values)")
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.3)

rel = np.abs(repro - reported) / np.maximum(np.abs(reported), 1e-12) * 100.0
axes[1].bar(x, rel, color="#1a9850")
axes[1].axhline(3.0, color="red", ls="--", lw=1, label="3% band")
axes[1].set_xticks(x, labels, rotation=40, ha="right", fontsize=7.5)
axes[1].set_title("relative deviation of reproduced vs reported (%)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.3)
for xi, v in zip(x, rel):
    axes[1].text(xi, v + 0.05, f"{v:.3g}%", ha="center", fontsize=6.5)

fig.suptitle("m23013 LBM-P0-DROPLET board audit (m29529): short-run numbers reproduce at commit f6091fe4c", fontsize=10)
fig.tight_layout()
out = HERE / "fig_reported_vs_reproduced.png"
fig.savefig(out, dpi=140)
print("saved", out)

summary = {
    "commit_audited": "f6091fe4c (Merge #2597 m23013)",
    "rows": [
        {"metric": r[0], "reported": r[1], "reproduced": r[2], "rel_dev_pct": float(rel[i])}
        for i, r in enumerate(rows)
    ],
    "max_rel_dev_pct": float(rel.max()),
}
(HERE / "fig_data.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
