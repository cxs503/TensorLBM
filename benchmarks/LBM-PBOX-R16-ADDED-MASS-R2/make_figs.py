#!/usr/bin/env python3
"""Generate report figures from cluster job logs (zero hand-copy)."""

import base64
import io
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

JOBS = Path("/root/tp-agent/cluster/jobs")
OUT = Path("benchmarks/LBM-PBOX-R16-ADDED-MASS-R2")


def parse_log(jid):
    p = JOBS / f"{jid}.log"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    tail = d.get("output_tail", "")
    rc = d.get("rc")
    m = re.search(
        r"steps=(\d+).*?C_a\(E1,halfway\)=([\d.nan]+)\s+C_a\(E2,halfway\)=([\d.nan]+)\s+C_a\(E1,area\)=([\d.nan]+)",
        tail,
    )
    if not m:
        return {
            "jid": jid,
            "rc": rc,
            "steps": None,
            "e1h": None,
            "e2h": None,
            "e1a": None,
            "nan": "NaN" in tail,
        }

    def f(x):
        x = x.strip()
        return float("nan") if x.lower() == "nan" else float(x)

    return {
        "jid": jid,
        "rc": rc,
        "steps": int(m.group(1)),
        "e1h": f(m.group(2)),
        "e2h": f(m.group(3)),
        "e1a": f(m.group(4)),
        "nan": "NaN" in tail,
    }


probes = [parse_log(j) for j in ("cj14920", "cj14923", "cj14916")]
probes = [p for p in probes if p]
print("parsed probes:", json.dumps(probes, indent=1))

# ---- figure 1: C_a vs steps (instability) ----
fig, ax = plt.subplots(figsize=(7, 5))
steps, e1h, e2h, e1a = [], [], [], []
for p in probes:
    if p["steps"] is None:
        continue
    steps.append(p["steps"])
    e1h.append(p["e1h"])
    e2h.append(p["e2h"])
    e1a.append(p["e1a"])
# mark NaN points
for s, a, b, c in zip(steps, e1h, e2h, e1a):
    if np.isnan(a):
        ax.plot(s, 1.6, "x", color="red", ms=14, mew=3)
    else:
        ax.plot(s, a, "o-", color="tab:blue", label="C_a E1 (Ladd), D_halfway")
        ax.plot(s, b, "s--", color="tab:orange", label="C_a E2 (traction), D_halfway")
        ax.plot(s, c, "^:", color="tab:green", label="C_a E1 (Ladd), D_area")
ax.axhline(1.0, color="k", lw=1, label="spec ref C_a=1.0 (unbounded)")
ax.axhline(0.9593, color="r", lw=1, ls=":", label="periodic-box ref (D_halfway)=0.9593")
ax.axhline(1.0137, color="g", lw=1, ls=":", label="periodic-box ref (D_area)=1.0137")
ax.set_xlabel("steps")
ax.set_ylabel("C_a")
ax.set_title("LBM-PBOX-R16-ADDED-MASS-R2: C_a vs steps (NaN = divergence)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
fig1 = base64.b64encode(buf.getvalue()).decode()
(OUT / "fig_instability.png").write_bytes(buf.getvalue())
plt.close(fig)

# ---- figure 2: periodic-box correction vs box size ----
import sys

sys.path.insert(0, "src")
from tensorlbm.oscillatory_cylinder_inertia import potential_reference

Ls = [64, 128, 192, 256, 384]
raw, area, half = [], [], []
for L in Ls:
    pot = potential_reference(L, L, 32.0)
    raw.append(pot["c_a"])
    area.append(pot["c_a_area"])
    half.append(pot["c_a_halfway"])
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([L / 16 for L in Ls], raw, "o-", label="C_a raw (periodic box, same mask)")
ax.plot([L / 16 for L in Ls], area, "s--", label="C_a D_area normalised")
ax.plot([L / 16 for L in Ls], half, "^:", label="C_a D_halfway normalised")
ax.axhline(1.0, color="k", lw=1, label="unbounded C_a=1.0")
ax.set_xlabel("L/R (box side / cylinder radius)")
ax.set_ylabel("C_a (potential flow, same mask)")
ax.set_title("Periodic-image correction vs box size (D=32)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
fig2 = base64.b64encode(buf.getvalue()).decode()
(OUT / "fig_periodic_correction.png").write_bytes(buf.getvalue())
plt.close(fig)

json.dump({"fig1_b64": fig1, "fig2_b64": fig2}, open("/tmp/r2_figs.json", "w"))
print("fig1 len", len(fig1), "fig2 len", len(fig2))
print("periodic correction:", dict(zip(Ls, [round(x - 1.0, 4) for x in raw])))
