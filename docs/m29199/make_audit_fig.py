#!/usr/bin/env python3
"""m29199: 审计图——从 results.json 程序化生成（零手抄）：
目标接触角 vs 各口径回代 Young 律的预测角，含 ±15% 判据带。"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("/root/tp-agent/work/m29199/benchmarks/xval_huang2007_contact_angle_inversion/results.json"))
rows = d["analytical_comparison"]
tgt = [r["theta_target"] for r in rows]
young = [r["theta_young_predicted"] for r in rows]
hc = [r["theta_young_from_huang_coarse"] for r in rows]
hf = [r["theta_young_from_huang_fine"] for r in rows]

fig, ax = plt.subplots(figsize=(8, 5.5), dpi=110)
ax.fill_between(tgt, [t * 0.85 for t in tgt], [t * 1.15 for t in tgt],
                color="green", alpha=0.12, label="owner gate: got within 15% of target")
ax.plot(tgt, tgt, "k--", lw=1, label="identity (got = target)")
ax.plot(tgt, young, "o-", color="tab:blue", label="Young law (repo baseline)")
ax.plot(tgt, hc, "s--", color="tab:red", label="Huang2007 f_w (coarse) -> Young")
ax.plot(tgt, hf, "^--", color="tab:orange", label="Huang2007 f_w (fine) -> Young")
ax.set_xlabel("theta_target [deg]")
ax.set_ylabel("theta predicted from f_w via Young [deg]")
ax.set_title("m23004 audit: Huang2007 inversion vs Young law (results.json, programmatic)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("/root/tp-agent/work/m29199/docs/m29199/fig_audit_huang2007.png")
print("saved fig_audit_huang2007.png")
