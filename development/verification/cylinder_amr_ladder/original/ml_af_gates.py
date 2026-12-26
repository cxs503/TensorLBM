"""Coupling-operator gates: TGV effective dissipation vs neq transfer factor,
and the same factor's effect on the airfoil Cp/Cl bias."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "figure.dpi": 140})

R = "../runs/"
# TGV: decay rate per unit physical time (coarse step) -> ratio to uniform coarse
A0, N = 0.05, 250
def lam(A): return -np.log(A / A0) / N
uni32 = lam(0.00208)
nf = {0.0: 0.00220, 0.1: 0.00213, 0.25: 0.00202, 0.5: 0.00184, 1.0: 0.00149}

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
ks = sorted(nf)
r = [lam(nf[k]) / uni32 for k in ks]
b = ax[0].bar([f"{k:g}" for k in ks], r, color="#3b7dd8", width=0.6)
ax2 = ax[0].axhline(1.0, color="k", ls="--", lw=1.0, label="uniform baseline")
for bb, v in zip(b, r):
    ax[0].text(bb.get_x() + bb.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
ax[0].set_xlabel("LBM_NEQ_FACTOR (neq transfer scale)")
ax[0].set_ylabel(r"$\lambda_{\rm AMR}\,/\,\lambda_{\rm uniform}$")
ax[0].set_title("TGV 32 + full patch 64: excess dissipation")
ax[0].set_ylim(0.95, 1.16); ax[0].grid(alpha=.3, axis="y"); ax[0].legend(fontsize=8)

# airfoil: body patch vs uniform c/48
cases = {1.0: "../runs/amr_070", 0.2: "../runs/amr_070_nf02", 0.0: "../runs/amr_070_nf00"}
cp = {}
cl = {k: json.load(open(v + "/result.json"))["cl_c_mean"] for k, v in cases.items()}
u48 = "../runs/b48"
CU = json.load(open(u48 + "/result.json")); clU = CU["cl_c_mean"]
# offline reprobe with mean gauge for the new runs
import reprobe
for k, v in cases.items():
    p = reprobe.Probe(v, ref="mean")
    dd = p.cp(160, 0.06, 0.12); cp[k] = np.where((dd["x"] > .05) & (dd["x"] < .80), dd["upper"], np.nan)
pU = reprobe.Probe(u48, ref="mean"); dU = pU.cp(160, 0.06, 0.12)
cpU = np.where((dU["x"] > .05) & (dU["x"] < .80), dU["upper"], np.nan)
xs = dU["x"]
ax[1].axhline(0, color="k", lw=.4)
for k, c in [(1.0, "#d62728"), (0.2, "#3b7dd8"), (0.0, "#2ca02c")]:
    ax[1].plot(xs, cp[k], "-", color=c, lw=1.3, label=f"AMR body patch, s={k:g}")
ax[1].plot(xs, cpU, "k--", lw=1.5, label="uniform c/48")
ax[1].set_xlabel("$x/c$"); ax[1].set_ylabel("$C_p$")
ax[1].set_title(r"$C_p$: neq transfer scale moves the level")
ax[1].invert_yaxis(); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7.5)
ax[1].text(0.02, 0.06, "  ".join([f"s={k:g}: <Cp>={np.nanmean(cp[k]):.3f}" for k in [1.0, .2, 0.0]]),
           transform=ax[1].transAxes, fontsize=7)
fig.tight_layout()
fig.savefig("../runs/fig_af_gates.png")
print("lambda ratio:", dict(zip(ks, [round(x, 4) for x in r])))
print("Cp means:", {k: round(float(np.nanmean(cp[k])), 4) for k in cases}, "uniform48", round(float(np.nanmean(cpU)), 4))
print("Cl:", {k: round(cl[k], 4) for k in cases}, "uniform48", round(clU, 4))
json.dump({"tgv_lambda_ratio": {str(k): v for k, v in zip(ks, r)},
           "airfoil": {"cp_mean": {str(k): float(np.nanmean(cp[k])) for k in cases},
                       "cl": {str(k): cl[k] for k in cases},
                       "uniform48": {"cp_mean": float(np.nanmean(cpU)), "cl": clU}}},
          open("gate_coupling.json", "w"), indent=1)
