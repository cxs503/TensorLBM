"""Ghost-ring construction variants: which channel carries the excess dissipation."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "figure.dpi": 140})

A0, N = 0.05, 250
def ratio(A): return np.log(A0 / A) / np.log(A0 / 0.00208)
items = [
    ("baseline (coarse neq rescaled)\ns = 0.786", 0.00149, "#d62728"),
    ("ghost ring fed by fine\nsolution itself", 0.00147, "#ff9896"),
    ("+ periodic wrap in\nsampling (correctness)", 0.00149, "#c5b0d5"),
    ("ditto, neq blended 0.5\nwith coarse neq", 0.00122, "#8c564b"),
    ("neq extrapolated from\nchild interior", np.nan, "#7f7f7f"),
    ("pure equilibrium\nprolongation (s->0)", 0.00220, "#2ca02c"),
]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
ys = np.arange(len(items))[::-1]
for y, (lab, A, c) in zip(ys, items):
    if np.isnan(A):
        ax.barh(y, 1.16, color=c, alpha=.35, hatch="xx")
        ax.text(1.163, y, "unstable (NaN)", va="center", fontsize=8, color="#7f7f7f")
    else:
        r = ratio(A)
        ax.barh(y, r, color=c, alpha=.9)
        ax.text(r + 0.004, y, f"{r:.3f}", va="center", fontsize=8)
ax.axvline(1.0, color="k", ls="--", lw=1.1)
ax.text(1.002, len(items) - 0.35, "uniform baseline", fontsize=8, rotation=90, va="top")
ax.set_yticks(ys); ax.set_yticklabels([it[0] for it in items], fontsize=8)
ax.set_xlim(0.9, 1.2)
ax.set_xlabel(r"$\lambda_{\rm AMR}\,/\,\lambda_{\rm uniform}$  (TGV, 250 steps, s = 0.786)")
ax.set_title("Every injection of coarse non-equilibrium into the ghost ring adds dissipation")
ax.grid(alpha=.3, axis="x")
fig.tight_layout(); fig.savefig("../runs/fig_af_ring.png")
print({lab.split('\n')[0]: (None if np.isnan(A) else round(ratio(A), 4)) for lab, A, _ in items})
