"""Shear-wave gate figure: exact linear viscosity of the composite grid."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "figure.dpi": 140})
import gate_shear as G
import multilevel as M

K = 2 * np.pi / G.L
def series(lev, n, nu, nf=1.0, steps=120):
    M.NEQ_FACTOR = nf
    ml = G.build(lev, n, nu)
    t, a = [], []
    for s in range(steps):
        ml.step(); t.append(s + 1); a.append(G.amp(ml))
    return np.array(t, float), np.array(a)

fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4))
cases = [("uniform 32 (single level)", 0, 32, 0.20, "k", 1.0),
         ("AMR, LBM_NEQ_FACTOR = 1.0", 1, 32, 0.20, "#d62728", 1.0),
         ("AMR, LBM_NEQ_FACTOR = 0.3", 1, 32, 0.20, "#2ca02c", 0.3)]
res = {}
for lab, lev, n, nu, c, nf in cases:
    t, a = series(lev, n, nu, nf)
    sl = np.polyfit(t[t > 4], np.log(a[t > 4]), 1)[0]
    nu_eff = -sl / K ** 2 if lev == 0 else -sl / K ** 2
    res[lab] = nu_eff
    ax[0].semilogy(t, a / G.A0, color=c, lw=1.6,
                   label=f"{lab}: $\\nu_{{eff}}$={nu_eff:.4f}"
                         f" ({100*(nu_eff/0.20-1):+.1f}%)")
t = np.linspace(1, 120, 50)
ax[0].semilogy(t, np.exp(-0.20 * K ** 2 * t), "k--", lw=1.2, label="exact, $\\nu$=0.20")
ax[0].set_xlabel("time (coarse steps)"); ax[0].set_ylabel("$A(t)/A_0$")
ax[0].set_title("Shear wave: exact linear decay")
ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=7.5, loc="lower left")

s = np.array([0, 0.2, 0.3, 0.4, 0.6, 1.0])
e = np.array([-5.89, -1.89, -0.03, 1.74, 5.07, 10.96])
ax[1].axhline(0, color="k", lw=.6)
ax[1].plot(s, e, "o-", color="#3b7dd8", lw=1.4, ms=5)
ax[1].axvline(0.786, color="#d62728", ls="--", lw=1.0)
ax[1].text(0.80, 8, "Chapman-Enskog\n$\\tau_c/(r\\tau_p)$=0.786", color="#d62728", fontsize=7.5)
ax[1].axvline(0.30, color="#2ca02c", ls=":", lw=1.2)
ax[1].text(0.31, -5, "measured optimum 0.30", color="#2ca02c", fontsize=7.5)
ax[1].set_xlabel("LBM_NEQ_FACTOR (multiplies $\\tau_c/(r\\tau_p)$)")
ax[1].set_ylabel(r"$\nu_{\rm eff}/\nu_{\rm nominal}-1$ (%)")
ax[1].set_title("Composite-grid viscosity error vs transfer scale")
ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("../runs/fig_gate_shear.png")
print({k: round(v, 5) for k, v in res.items()})
