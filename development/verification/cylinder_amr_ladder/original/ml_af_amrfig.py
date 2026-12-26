"""Does a body patch on a coarse background reproduce the uniform fine answer?"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reprobe import Probe

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
R = "/home/user/Doubao/chats/38459917648908034/runs"
RUNS = [("b24", "c/24 uniform (background alone)", "0.55", "--"),
        ("amr_070", "c/24 + c/48 body patch", "C1", "-"),
        ("amr_whole", "patch covering the whole domain", "C4", "-."),
        ("b48", "c/48 uniform (target)", "C0", "-")]
cp, mean, cl = {}, {}, {}
for n, lab, col, st in RUNS:
    P = Probe(f"{R}/{n}")
    cp[n] = P.cp(d1=0.06, d2=0.12)
    k = (cp[n]["x"] > 0.05) & (cp[n]["x"] < 0.80)
    mean[n] = float(np.nanmean(cp[n]["upper"][k]))
    cl[n] = json.load(open(f"{R}/{n}/result.json"))["cl_c_mean"]

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(wspace=0.26))
for n, lab, col, st in RUNS:
    ax[0].plot(cp[n]["x"], cp[n]["upper"], st, color=col, lw=1.35, label=lab)
ax[0].set_xlabel("$x/c$"); ax[0].set_ylabel("$C_p$ upper")
ax[0].set_title("(a) body patch vs uniform fine grid, alpha = 6 deg", fontsize=9)
ax[0].invert_yaxis(); ax[0].set_xlim(0, 0.80); ax[0].set_ylim(-0.85, -0.20)
ax[0].legend(fontsize=6.6, loc="lower left"); ax[0].grid(alpha=0.3)

b = ax[1]
xs = np.arange(len(RUNS))
b.bar(xs, [mean[r[0]] for r in RUNS], color=[r[2] for r in RUNS], width=0.6)
for i, r in enumerate(RUNS):
    b.text(i, mean[r[0]] - 0.012, f"{mean[r[0]]:.3f}\n$C_l$={cl[r[0]]:.3f}",
           ha="center", va="top", fontsize=7)
b.set_xticks(xs)
b.set_xticklabels(["c/24\nuniform", "patch\nbody", "patch\nwhole", "c/48\nuniform"], fontsize=7.5)
b.set_ylabel("mean $C_p$ upper, $0.05<x/c<0.80$")
b.set_title("(b) one level buys 30% of the coarse error", fontsize=9)
b.grid(alpha=0.3, axis="y"); b.set_ylim(-0.60, 0)
fig.savefig(f"{R}/fig_af_amr.png", dpi=155, bbox_inches="tight")
print(json.dumps({k: round(v, 4) for k, v in mean.items()}))
print(json.dumps({k: round(v, 4) for k, v in cl.items()}))
