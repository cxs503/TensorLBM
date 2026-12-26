"""Wall boundary condition + resolution study for the NACA 0012 case."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reprobe import Probe

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
R = "/home/user/Doubao/chats/38459917648908034/runs"
RUNS = [("af0hw", "c/24 half-way", "0.55", "--"),
        ("b24", "c/24 Bouzidi", "C0", "-"),
        ("u48hw", "c/48 half-way", "0.55", "-."),
        ("b48", "c/48 Bouzidi", "C3", "-")]
OFFS = [(0.03, 0.06), (0.06, 0.12), (0.10, 0.20), (0.15, 0.30), (0.20, 0.40)]

cps, sweep, means = {}, {}, {}
for n, lab, col, st in RUNS:
    P = Probe(f"{R}/{n}")
    cp = P.cp(d1=0.06, d2=0.12)
    k = (cp["x"] > 0.05) & (cp["x"] < 0.80)
    cps[n] = cp
    means[n] = float(np.nanmean(cp["upper"][k]))
    np.savez(f"{R}/{n}/cp.npz", **cp)
    sweep[n] = [float(np.nanmean(P.cp(d1=a, d2=2 * a)["upper"][k])) for a, _ in OFFS]

fig, ax = plt.subplots(1, 4, figsize=(16.4, 3.7), gridspec_kw=dict(wspace=0.30,
                                                                  width_ratios=[1, 1.25, 0.8, 0.9]))
# (a) alpha=0 symmetry (runs without a dumped state: probe differs, but upper/lower
#     share it, so the symmetry statement is unaffected)
a = ax[0]
for n, lab, ls in (("a0_48hw", "half-way", "--"), ("a0_48", "Bouzidi", "-")):
    d = np.load(f"{R}/{n}/cp.npz")
    c = "0.45" if "hw" in n else "C3"
    a.plot(d["x"], d["upper_mean"], ls, color=c, lw=1.4, label=f"upper, {lab}")
    a.plot(d["x"], d["lower_mean"], ":", color=c, lw=1.0, label=f"lower, {lab}")
a.set_title("(a) alpha = 0, c/dx = 48: symmetry", fontsize=9)
a.set_xlabel("$x/c$"); a.set_ylabel("$C_p$"); a.set_xlim(0, 0.9)
a.set_ylim(0.10, -0.50); a.legend(fontsize=6.2, loc="lower right"); a.grid(alpha=0.3)

# (b) alpha = 6, four combinations
b = ax[1]
for n, lab, col, st in RUNS:
    b.plot(cps[n]["x"], cps[n]["upper"], st, color=col, lw=1.3, label=lab)
b.set_title("(b) alpha = 6, upper surface, solid-filled probe", fontsize=9)
b.set_xlabel("$x/c$"); b.set_ylabel("$C_p$"); b.set_xlim(0, 0.85)
b.set_ylim(-0.95, -0.15); b.legend(fontsize=7); b.grid(alpha=0.3)

# (c) mean suction level
c = ax[2]
labs = [r[1].replace(" ", "\n") for r in RUNS]
cols = [r[2] for r in RUNS]
c.bar(range(4), [means[r[0]] for r in RUNS], color=cols, width=0.62)
for i, r in enumerate(RUNS):
    c.text(i, means[r[0]] - 0.02, f"{means[r[0]]:.3f}", ha="center", va="top", fontsize=7.5)
c.set_xticks(range(4)); c.set_xticklabels(labs, fontsize=6.5)
c.set_ylabel("mean $C_p$ upper, $0.05<x/c<0.80$")
c.set_title("(c) level, same probe", fontsize=9)
c.grid(alpha=0.3, axis="y"); c.set_ylim(-0.75, 0)

# (d) probe-distance sensitivity: the level is not a post-processing artefact
d = ax[3]
dd = [o[0] for o in OFFS]
for n, lab, col, st in RUNS:
    d.plot(dd, sweep[n], st + "o", color=col, lw=1.2, ms=3.4, label=lab)
d.set_xlabel("inner probe distance $d_1/c$  ($d_2 = 2d_1$)")
d.set_ylabel("mean $C_p$ upper")
d.set_title("(d) probe sensitivity", fontsize=9)
d.grid(alpha=0.3); d.legend(fontsize=6.2)

fig.savefig(f"{R}/fig_af_wall_law.png", dpi=155, bbox_inches="tight")
print("means", json.dumps({k: round(v, 4) for k, v in means.items()}))
print("sweep", json.dumps({k: [round(x, 4) for x in v] for k, v in sweep.items()}))
