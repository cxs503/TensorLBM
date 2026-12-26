"""Resolution sequence c/dx = 24, 48, 96 for the NACA 0012 case."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reprobe import Probe

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
R = "/home/user/Doubao/chats/38459917648908034/runs"
SEQ = [("b24", 24, "Bouzidi"), ("af0hw", 24, "half-way"),
       ("b48", 48, "Bouzidi"), ("u48hw", 48, "half-way"),
       ("b96", 96, "Bouzidi")]
cp, mean, cl, re = {}, {}, {}, {}
for n, ch, law in SEQ:
    P = Probe(f"{R}/{n}")
    cp[n] = P.cp(d1=0.06, d2=0.12)
    r = json.load(open(f"{R}/{n}/result.json"))
    k = (cp[n]["x"] > 0.05) & (cp[n]["x"] < 0.80)
    mean[n] = float(np.nanmean(cp[n]["upper"][k]))
    cl[n] = r["cl_c_mean"]
    re[n] = r["re_eff"]

fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.7), gridspec_kw=dict(wspace=0.28))
# (a) Cp at the three resolutions
for n, ch, law in SEQ:
    c = {"24": "0.55", "48": "C0", "96": "C3"}[str(ch)]
    ax[0].plot(cp[n]["x"], cp[n]["upper"], "-" if law == "Bouzidi" else "--",
               color=c, lw=1.5 if law == "Bouzidi" else 1.0,
               label=f"c/dx={ch} {law}")
ax[0].set_xlabel("$x/c$"); ax[0].set_ylabel("$C_p$ upper")
ax[0].set_title("(a) resolution sequence, alpha = 6 deg", fontsize=9)
ax[0].invert_yaxis(); ax[0].set_xlim(0, 0.80); ax[0].set_ylim(-1.00, -0.15)
ax[0].legend(fontsize=6.5, loc="lower right")

ax[0].grid(alpha=0.3)

# (b) mean level vs dx
for law, mk, col in (("Bouzidi", "o-", "C3"), ("half-way", "s--", "0.45")):
    xs = [1.0 / ch for n, ch, l in SEQ if l == law]
    ys = [mean[n] for n, ch, l in SEQ if l == law]
    xs, ys = zip(*sorted(zip(xs, ys)))
    ax[1].plot(np.array(xs) * 100, ys, mk, color=col, ms=5, label=law)
    for x, y in zip(xs, ys):
        ax[1].annotate(f"{y:.3f}", (x * 100, y), textcoords="offset points",
                       xytext=(-14 if law == "Bouzidi" else 12, 6),
                       ha="center", fontsize=7, color=col)
ax[1].set_xlabel("$100\\,dx/c$"); ax[1].set_ylabel("mean $C_p$ upper")
ax[1].set_title("(b) second-order sequence, limit $\\approx-0.37$", fontsize=9)
ax[1].invert_xaxis(); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7, loc="lower right")
# Richardson: p = log2(d(24->48)/d(48->96)), limit = f96 + d(48->96)/(2^p - 1)
d1, d2 = mean["b24"] - mean["b48"], mean["b48"] - mean["b96"]
pR = np.log2(d1 / d2)
lim = mean["b96"] + d2 / (2 ** pR - 1)
ax[1].axhline(lim, color="C2", lw=1.0, ls=":")
ax[1].text(4.05, lim - 0.004, f"Rich. limit {lim:.3f}, order {pR:.2f}",
           fontsize=6.8, color="C2", va="top")
ax[1].set_ylim(-0.515, -0.365)

# (c) Cl sequence
xs = sorted({1.0 / ch for n, ch, law in SEQ})
b = ax[2]
for law, col, off in (("Bouzidi", "C3", 0.0), ("half-way", "0.45", 0.0)):
    px = [1.0 / ch + off for n, ch, l in SEQ if l == law]
    py = [cl[n] for n, ch, l in SEQ if l == law]
    order = np.argsort(px)
    b.plot(np.array(px)[order] * 100, np.array(py)[order], "o-", color=col, ms=5, label=law)
ax2 = b.twinx()
ax2.plot([1 / 96 * 100, 1 / 48 * 100, 1 / 24 * 100],
         [re["b96"], re["b48"], re["b24"]], ":", color="C0", lw=1.0)
ax2.set_ylabel("$Re_{eff}$", color="C0", fontsize=8)
ax2.tick_params(axis="y", labelcolor="C0", labelsize=7)
b.set_xlabel("$100\\,dx/c$"); b.set_ylabel("$C_l$ (contour)")
b.set_title("(c) lift converges too", fontsize=9)
b.invert_xaxis(); b.grid(alpha=0.3); b.legend(fontsize=7, loc="lower left")
fig.savefig(f"{R}/fig_af_convergence.png", dpi=155, bbox_inches="tight")

print(json.dumps({"mean": {k: round(v, 4) for k, v in mean.items()},
                  "cl": {k: round(v, 4) for k, v in cl.items()},
                  "re": {k: round(v, 1) for k, v in re.items()}}, indent=1))
