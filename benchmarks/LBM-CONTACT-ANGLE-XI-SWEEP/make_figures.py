#!/usr/bin/env python3
"""Generate report figures for LBM-CONTACT-ANGLE-XI-SWEEP (m33182).

Reads runs/lbm_contact_angle_xi_sweep/results.json (zero hand-copied numbers)
and writes:
  artifacts/fig_theta_vs_psiw.png  - measured vs analytic Young law, xi=2/4
  artifacts/fig_fields.png         - psi=0 level sets on the wall for 4 arms
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "runs" / "lbm_contact_angle_xi_sweep"
ART = REPO / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

results = json.loads((OUT / "results.json").read_text())
arms = results["arms"]
by_xi = {}
for a in arms:
    by_xi.setdefault(a["xi"], []).append(a)
for v in by_xi.values():
    v.sort(key=lambda a: a["psi_w"])

# ---- Figure 1: theta vs psi_w, measured vs analytic -------------------------
fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=100)
pw = np.linspace(-0.62, 0.62, 400)
th_ref = np.degrees(np.arccos(np.clip((3 * pw - pw**3) / 2, -1, 1)))
ax.plot(pw, th_ref, "k-", lw=2, label="analytic Young law")
colors = {2.0: "tab:blue", 4.0: "tab:red"}
for xi in sorted(by_xi):
    v = by_xi[xi]
    ax.plot(
        [a["psi_w"] for a in v],
        [a["theta_circle_deg"] for a in v],
        "o-",
        color=colors[xi],
        lw=1.5,
        ms=7,
        label=f"measured xi={xi:g} (circle fit)",
    )
    ax.plot(
        [a["psi_w"] for a in v],
        [a["theta_cap_deg"] for a in v],
        "s--",
        color=colors[xi],
        alpha=0.45,
        ms=5,
        label=f"cap inversion xi={xi:g} (cross-check)",
    )
ax.set_xlabel(r"wall order parameter $\psi_w$")
ax.set_ylabel(r"static contact angle $\theta$ (deg)")
ax.set_title("LBM-CONTACT-ANGLE-XI-SWEEP: emergent contact angle vs Young law")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="center left")
fig.tight_layout()
fig.savefig(ART / "fig_theta_vs_psiw.png")
plt.close(fig)

# ---- Figure 2: psi fields for 4 representative arms -------------------------
fields = torch.load(OUT / "fields_psi.pt", map_location="cpu")
picks = ["xi2_psiw-0.50", "xi2_psiw+0.50", "xi4_psiw-0.50", "xi4_psiw+0.50"]
fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), dpi=100)
for ax, key in zip(axes.ravel(), picks):
    psi = fields[key].numpy()
    ny, nx = psi.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    ax.contourf(X, Y, psi, levels=20, cmap="RdBu_r")
    cs = ax.contour(X, Y, psi, levels=[0.0], colors="k", linewidths=1.6)
    ax.clabel(cs, fmt="psi=0", fontsize=8)
    ax.axhline(-0.5, color="gray", ls=":", lw=1)
    ax.text(1, -1.6, "wall plane y=-0.5", fontsize=7, color="gray")
    xi = 2.0 if key.startswith("xi2") else 4.0
    pw = -0.5 if "-0.50" in key else 0.5
    ax.set_title(f"xi={xi:g}, psi_w={pw:+.1f}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
fig.suptitle("equilibrium psi fields (black: psi=0 level set)", fontsize=10)
fig.tight_layout()
fig.savefig(ART / "fig_fields.png")
plt.close(fig)

# ---- summary table for the report -------------------------------------------
rows = []
for a in arms:
    rows.append(
        {
            "xi": a["xi"],
            "psi_w": a["psi_w"],
            "ref_deg": a["theta_ref_deg"],
            "got_deg": a["theta_circle_deg"],
            "rel_error": a["rel_error"],
            "cap_deg": a["theta_cap_deg"],
            "drift": a["solver"]["drift"],
        }
    )
(ART / "summary_table.json").write_text(json.dumps(rows, indent=2))
print("figures + summary written to", ART)
for r in rows:
    print(
        f"xi={r['xi']:g} psi_w={r['psi_w']:+.2f} ref={r['ref_deg']:8.3f} "
        f"got={r['got_deg']:8.3f} rel={r['rel_error']:.4f}"
    )
