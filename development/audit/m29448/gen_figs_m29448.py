#!/usr/bin/env python3
"""Generate the m29448 report figures from the actual run artifacts."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ART = os.path.join(REPO, "artifacts", "adjoint_ootc_acceptance")
FIG = os.path.join(ART, "figures")
os.makedirs(FIG, exist_ok=True)

res = json.load(open(os.path.join(ART, "results.json")))
inv = json.load(open(os.path.join(ART, "inversion_convergence.json")))
g = res["gates"]

# ---- Fig 1: memory scaling (full-scale point + analytic lines) ----
fig, ax = plt.subplots(figsize=(6.4, 4.4))
N, Q = res["N"], 9
Tf = res["T"]
per_step_bptt = N * N * Q * 8 / 1024**3
Ts = np.array([250, 500, 1000, 2000, 5000, 10000])
ax.loglog(Ts, per_step_bptt * Ts, "k--", lw=1, label="analytic BPTT $T N Q \\cdot 8$ B")
k = 100
per_step_ootc = (k + 3) * N * N * Q * 8 / 1024**3
ax.loglog(Ts, per_step_ootc * np.ones_like(Ts), "k:", lw=1, label="analytic OOTC $(k{+}3) N Q \\cdot 8$ B")
ax.loglog([Tf], [g["bptt_hwm_gib"]], "o", ms=10, color="C3", label=f"BPTT full scale T={Tf} (measured)")
ax.loglog([Tf], [g["ootc_hwm_gib"]], "s", ms=10, color="C2", label=f"OOTC full scale T={Tf} (measured)")
for m in inv["memory"]:
    ax.loglog([m["T"]], [m["peak_gib"]], "s", ms=6, color="C2")
ax.axhline(8.0, color="r", ls="-.", lw=1.2, label="acceptance gate 8 GiB")
ax.set_xlabel("time steps T")
ax.set_ylabel("peak memory [GiB]")
ax.set_title("Adjoint peak memory: full storage vs out-of-core")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7.5, loc="upper left")
p1 = os.path.join(FIG, "fig1_memory_scaling.png")
fig.tight_layout()
fig.savefig(p1, dpi=150)
plt.close(fig)
print("saved", p1)

# ---- Fig 2: k-sweep (from results: k=100 and k=1000) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ks = [100, 1000]
rel_errs = [abs(res["variants"][f"ootc_k{k}"]["dJ"] - res["variants"]["bptt"]["dJ"]) / abs(res["variants"]["bptt"]["dJ"]) for k in ks]
mems = [res["variants"][f"ootc_k{k}"]["hwm_gib"] for k in ks]
ax1.semilogx(ks, [max(e, 1e-16) for e in rel_errs], "o-", color="#2980b9", linewidth=2)
ax1.axhline(1e-5, color="#e74c3c", linestyle="--", label="Gate: 1e-5")
ax1.set_xlabel("checkpoint interval k")
ax1.set_ylabel("relative gradient error")
ax1.set_title("Gradient accuracy vs checkpoint interval")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.semilogx(ks, mems, "s-", color="#27ae60", linewidth=2)
ax2.axhline(8.0, color="#e74c3c", linestyle="--", label="Gate: 8 GiB")
ax2.set_xlabel("checkpoint interval k")
ax2.set_ylabel("peak memory [GiB]")
ax2.set_title("Memory vs checkpoint interval")
ax2.legend()
ax2.grid(True, alpha=0.3)
p2 = os.path.join(FIG, "fig2_k_sweep.png")
fig.tight_layout()
fig.savefig(p2, dpi=150)
plt.close(fig)
print("saved", p2)

# ---- Fig 3: tau inversion trajectory ----
fig, ax = plt.subplots(figsize=(6.4, 4.4))
hist = inv["inversion_unbiased"]["history"]
taus = [h["tau"] for h in hist]
Js = [h["J"] for h in hist]
ax.plot(taus, Js, "o-", color="#2980b9", linewidth=2, label="inversion trajectory")
tau_star = inv["inversion_unbiased"]["tau"]
ax.axvline(tau_star, color="g", ls="--", lw=1, label=f"tau*={tau_star:.4f}")
ax.set_xlabel("tau")
ax.set_ylabel("J(tau)")
ax.set_title("Tau inversion: safeguarded Newton/Illinois")
ax.legend()
ax.grid(True, alpha=0.3)
p3 = os.path.join(FIG, "fig3_tau_inversion.png")
fig.tight_layout()
fig.savefig(p3, dpi=150)
plt.close(fig)
print("saved", p3)

# ---- Fig 4: full-scale gates ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
variants = ["bptt", "ootc_k100", "ootc_k1000", "fd"]
dJs = [res["variants"][v]["dJ"] for v in variants]
names = ["BPTT", "OOTC k=100", "OOTC k=1000", "FD"]
ax1.bar(range(len(variants)), [abs(d) for d in dJs], color=["#e74c3c", "#3498db", "#2ecc71", "#95a5a6"])
ax1.set_xticks(range(len(variants)))
ax1.set_xticklabels(names)
ax1.set_ylabel("|dJ/dtau|")
ax1.set_title("Gradient magnitude by variant")
ax1.grid(True, axis="y", alpha=0.3)
mems = [res["variants"][v]["hwm_gib"] for v in variants]
ax2.bar(range(len(variants)), mems, color=["#e74c3c", "#3498db", "#2ecc71", "#95a5a6"])
ax2.axhline(8.0, color="r", ls="--", lw=1.2, label="gate 8 GiB")
ax2.set_xticks(range(4))
ax2.set_xticklabels(names)
ax2.set_ylabel("peak memory [GiB]")
ax2.set_title("Peak memory by variant")
ax2.legend()
ax2.grid(True, axis="y", alpha=0.3)
p4 = os.path.join(FIG, "fig4_fullscale_gates.png")
fig.tight_layout()
fig.savefig(p4, dpi=150)
plt.close(fig)
print("saved", p4)

print("all figures done")
