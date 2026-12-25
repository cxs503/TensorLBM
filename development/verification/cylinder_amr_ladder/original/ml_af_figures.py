"""Figures for the NACA 0012 nested-AMR runs (`ml_airfoil.py`).

    python3 ml_af_figures.py runs/af1 runs/af8 runs/af0 runs/af4w <outdir>
"""

from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans",
                     "figure.dpi": 130})
CS2 = 1.0 / 3.0


def load(run):
    f = np.load(os.path.join(run, "fields.npz"))
    v = np.load(os.path.join(run, "vort.npz"))["vort"]
    cp = np.load(os.path.join(run, "cp.npz"))
    s = np.load(os.path.join(run, "series.npz"))
    res = json.load(open(os.path.join(run, "result.json")))
    return dict(f=f, v=v, cp=cp, s=s, res=res, run=run)


def boxes(d):
    """Patch rectangles in physical coordinates, read from a fresh build."""
    import ml_airfoil as M
    res = d["res"]
    p = res["params"]
    ml, _ = M.build(res["levels"], p["chord"], math.radians(p["alpha"]),
                    p["wy"], p["nxd"], p["nu"], p["force"], p["nlev"],
                    p["seed"], p["u0"], p["foot"], p["nmax"])
    out = []
    for L in ml.levels[1:]:
        nx = L.solid.shape[1] - 2
        ny = L.solid.shape[0] - 2
        out.append((L.lvl,
                    L.origin[0] + L.dx, L.origin[0] + (nx + 1) * L.dx,
                    L.origin[1] + L.dx, L.origin[1] + (ny + 1) * L.dx))
    return out


def body_xy(res, n=400):
    p = res["params"]
    chord, alpha = p["chord"], math.radians(p["alpha"])
    g = res["geometry"]
    ca, sa = math.cos(alpha), math.sin(alpha)
    xc = np.linspace(0, 1, n)
    yt = 5 * 0.12 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2
                     + 0.2843 * xc ** 3 - 0.1036 * xc ** 4) * chord
    bx = xc * chord
    xu = g["x_le"] + bx * ca - yt * sa
    yu = g["y_c"] + bx * sa + yt * ca
    xl = g["x_le"] + bx * ca + yt * sa
    yl = g["y_c"] + bx * sa - yt * ca
    return xu, yu, xl, yl


def panel_field(ax, d, kind, title, lim=None):
    res = d["res"]
    X, Y = d["f"]["X"], d["f"]["Y"]
    if kind == "vort":
        Z = d["v"] * res["params"]["chord"] / max(res["u_ref"], 1e-9)
        Z = np.where(d["f"]["rho"] < 0.5, np.nan, Z)
        if lim is None:
            lim = float(np.nanpercentile(np.abs(Z), 99.5))
        im = ax.imshow(Z, origin="lower", extent=[X[0], X[-1], Y[0], Y[-1]],
                       cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="equal",
                       interpolation="bilinear")
    else:
        q = 0.5 * res["rho_ref"] * res["u_ref"] ** 2
        Z = (CS2 * d["f"]["rho"] - res["p_ref"]) / q
        Z = np.where(d["f"]["rho"] < 0.5, np.nan, Z)
        lim = 1.2
        im = ax.imshow(Z, origin="lower", extent=[X[0], X[-1], Y[0], Y[-1]],
                       cmap="coolwarm", vmin=-lim, vmax=1.0, aspect="equal",
                       interpolation="nearest")
    xu, yu, xl, yl = body_xy(res)
    ax.plot(np.r_[xu, xu[::-1]], np.r_[yu, yu[::-1]], "k-", lw=1.0)
    ax.plot(np.r_[xl, xl[::-1]], np.r_[yl, yl[::-1]], "k-", lw=1.0)
    for lvl, x0, x1, y0, y1 in boxes(d):
        if lvl == 1:
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-",
                    color="0.25", lw=0.9)
        else:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                       ec="0.15", lw=0.7, ls="--"))
    p = res["params"]
    ax.set_xlim(p["chord"] * (4 - 0.35), p["chord"] * (4 - 0.35) + 1.5 * p["chord"])
    ax.set_ylim(res["geometry"]["y_c"] - 0.36 * p["chord"],
                res["geometry"]["y_c"] + 0.36 * p["chord"])
    ax.set_title(title, fontsize=10)
    return im


def main():
    runs = sys.argv[1:-1]
    outdir = sys.argv[-1]
    ds = {os.path.basename(r.rstrip("/")): load(r) for r in runs}
    os.makedirs(outdir, exist_ok=True)

    # ---- figure 1: vorticity + Cp field, uniform vs eight levels
    a, b = ds["af1"], ds["af8"]
    lim = float(np.percentile(np.abs(a["v"] * a["res"]["params"]["chord"]
                                     / a["res"]["u_ref"]), 99.5))
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.4))
    im0 = panel_field(ax[0, 0], a, "vort", "(a) vorticity, level-1 patch", lim)
    im1 = panel_field(ax[0, 1], b, "vort", "(b) vorticity, eight levels", lim)
    plt.colorbar(im0, ax=ax[0, :], fraction=0.02, pad=0.01,
                 label=r"$\omega\,c/u_\infty$")
    im2 = panel_field(ax[1, 0], a, "cp", r"(c) $C_p$, level-1 patch")
    im3 = panel_field(ax[1, 1], b, "cp", r"(d) $C_p$, eight levels")
    plt.colorbar(im2, ax=ax[1, :], fraction=0.02, pad=0.01, label=r"$C_p$")
    for A in ax.ravel():
        A.set_xlabel("x"); A.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_af_fields.png"))
    plt.close(fig)

    # ---- figure 2: Cp(x/c) for every ladder, plus force history
    fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.4),
                           gridspec_kw=dict(width_ratios=[1.15, 1]))
    colors = {"af0": "0.55", "af1": "tab:blue", "af8": "tab:red",
              "af4w": "tab:green"}
    for k, d in ds.items():
        cp = d["cp"]
        up = cp["upper_mean"] if "upper_mean" in cp else cp["upper"]
        lo = cp["lower_mean"] if "lower_mean" in cp else cp["lower"]
        lbl = f"{k} (n={d['res']['levels']}, Re={d['res']['re_eff']:.0f})"
        ax[0].plot(cp["x"], up, color=colors.get(k, "k"), lw=1.4, label=lbl + " upper")
        ax[0].plot(cp["x"], lo, color=colors.get(k, "k"), lw=1.4, ls="--")
    ax[0].invert_yaxis()
    ax[0].set_xlabel("x/c"); ax[0].set_ylabel(r"$C_p$")
    ax[0].set_title(r"NACA 0012, $\alpha=6^\circ$: $C_p$ (solid upper, dashed lower)")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7.5)

    d = ds.get("af8", ds["af1"])
    s = d["s"]
    ax[1].plot(s["t"], s["cl"], lw=1.0, color="tab:blue", label=r"$C_l$ (exchange)")
    ax[1].plot(s["t"], s["cd"], lw=1.0, color="tab:red", label=r"$C_d$ (exchange)")
    if s["cl_c"].size:
        ax[1].plot(np.arange(1, s["cl_c"].size + 1) * 50, s["cl_c"], "o-",
                   ms=2.5, lw=1.0, color="tab:green", label=r"$C_l$ (contour)")
    ax[1].axhline(2 * math.pi * math.radians(6.0), color="0.4", ls=":", lw=1.0,
                  label=r"$2\pi\alpha$ (thin airfoil)")
    ax[1].set_xlabel("step"); ax[1].set_title("force history, eight levels")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_af_cp.png"))
    plt.close(fig)
    print("written", outdir)


if __name__ == "__main__":
    main()
