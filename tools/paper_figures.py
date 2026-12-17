"""Regenerate every CPU-only figure and number for the manuscript.

Run:  PYTHONPATH=src python3 tools/paper_figures.py [--only laplace,poiseuille,...]

Outputs go to results/paper/:  *.json (numbers) and *.png (figures).
Snapshots go to results/paper/snap_<case>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tensorlbm.modelh_entry.benchmarks import (
    dambreak_case, hydrostatic_case, laplace_case, piston_case, poiseuille_case,
    porous_case, two_branch_case,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 150,
    "savefig.bbox": "tight", "axes.grid": False,
    "mathtext.fontset": "cm", "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
})


def save_json(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=str)
    print("  ->", name, flush=True)


# --------------------------------------------------------------------- laplace
def do_laplace():
    ratios = [4, 6, 8, 12]
    rows = []
    for eta in (2.0, 3.0):
        for rn in ratios:
            R = int(round(eta * rn))
            res = laplace_case(radius=R, eta=eta, steps=400)
            rows.append(dict(eta=eta, R=R, ratio_nom=rn,
                             dp=res.dp, r_eff=res.radius_eff,
                             ratio=res.ratio, ratio_eff=res.ratio_eff))
            print("  laplace eta=%.1f R=%d ratio_eff=%.4f" %
                  (eta, R, res.ratio_eff), flush=True)
    save_json("laplace_scan.json", rows)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for eta, mk, col in ((2.0, "o-", "C0"), (3.0, "s-", "C1")):
        sub = [r for r in rows if r["eta"] == eta]
        ax[0].plot([r["ratio_nom"] for r in sub],
                   [r["ratio_eff"] for r in sub], mk, ms=4, lw=1.1,
                   color=col, label=r"$\eta=%.0f$" % eta)
    ax[0].axhline(1.0, color="k", lw=0.6, ls="--")
    ax[0].axhspan(0.99, 1.01, color="0.85", zorder=0)
    ax[0].set_xlabel(r"$R/\eta$")
    ax[0].set_ylabel(r"$\Delta p R_{\rm eff}/\sigma$")
    ax[0].set_ylim(0.96, 1.06)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) Laplace law", fontsize=9)

    # panel (b): schematic of the two error mechanisms, from the audit numbers
    ax[1].axis("off")
    ax[1].text(0.0, 0.98,
               "budget of the residual (R/$\\eta$=8, $\\eta$=2)\n"
               "  nominal radius instead of contour   +1.9 %\n"
               "  lattice interface energy 0.965$\\sigma$   +3.1 %\n"
               "  after calibration and $R_{\\rm eff}$     -0.4 %",
               va="top", ha="left", fontsize=7.6, family="monospace")
    ax[1].text(0.0, 0.34,
               "$\\gamma=\\sigma$ after $\\beta,\\kappa \\to \\beta,\\kappa/(1-d)$\n"
               "$d(\\eta)=\\min(0.128/\\eta^2,0.05)$,  $\\delta=\\eta$ preserved",
               va="top", ha="left", fontsize=7.6)
    fig.savefig(os.path.join(OUT, "fig_laplace.png"))
    plt.close(fig)


# ----------------------------------------------------------------- poiseuille
def do_poiseuille():
    rows = []
    for ny in (16, 24, 32, 48):
        res = poiseuille_case(ny=ny)
        rows.append(dict(ny=ny, linferr=res.linferr, wall_ratio=res.wall_ratio,
                         centre_ratio=res.centre_ratio))
        print("  poiseuille ny=%d Linf=%.5f wall=%.4f" %
              (ny, res.linferr, res.wall_ratio), flush=True)
    save_json("poiseuille.json", rows)

    prof = poiseuille_case(ny=32)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    y = np.arange(32) + 0.5
    ax[0].plot(prof.exact, y, "k-", lw=1.2, label="exact")
    ax[0].plot(prof.profile, y, "o", ms=3, mfc="none", color="C3", label="compact MAC")
    ax[0].set_xlabel(r"$u/u_{\max}$")
    ax[0].set_ylabel(r"$y/H$")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) steady profile, 32 cells", fontsize=9)

    ny = np.array([r["ny"] for r in rows], float)
    e = np.array([r["linferr"] for r in rows])
    ax[1].loglog(ny, e, "o-", ms=4, lw=1.1, color="C0")
    ax[1].loglog(ny, e[-1] * (ny / ny[-1]) ** -2.0, "k--", lw=0.7, label=r"$N^{-2}$")
    ax[1].axhline(0.02, color="C3", lw=0.8, ls=":", label="2% gate")
    ax[1].set_xlabel("cells across channel")
    ax[1].set_ylabel(r"$\|u-u_{\rm ex}\|_\infty/u_{\max}$")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("(b) convergence", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig_poiseuille.png"))
    plt.close(fig)


# --------------------------------------------------------------------- piston
def do_piston():
    res = piston_case(steps=2400, every=100)
    pts = [p.__dict__ for p in res.points]
    save_json("piston.json", {"points": pts, "v0": res.v0, "p0": res.p0,
                              "mg0": res.mg0,
                              "mass_drift_percent": res.mass_drift_percent})
    t = np.array([p["t"] for p in pts])
    v = np.array([p["gas_volume"] for p in pts])
    pe = np.array([p["p_eos"] for p in pts])
    pi = np.array([p["p_isothermal"] for p in pts])
    ratio = np.array([p["ratio"] for p in pts])
    mg = np.array([p["gas_mass"] for p in pts])
    vg = np.array([p["geometric_volume"] for p in pts])

    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.5))
    ax[0].plot(v / v[0], pe, "o", ms=3, mfc="none", color="C0",
               label=r"$p_g=c_g^2\rho_g$")
    ax[0].plot(v / v[0], pi, "-", lw=1.0, color="k", label="isothermal")
    ax[0].set_xlabel(r"$V_g/V_{g,0}$")
    ax[0].set_ylabel(r"$p/p_{g,0}$")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("(a) compression curve", fontsize=9)

    ax[1].plot(t, ratio, "-", lw=1.0, color="C2")
    ax[1].plot(t, vg / vg[0], "--", lw=0.8, color="0.4")
    ax[1].axhline(1.0, color="k", lw=0.6, ls=":")
    ax[1].set_ylim(0.985, 1.005)
    ax[1].set_xlabel("$t$")
    ax[1].set_ylabel(r"$p_gV_g/(p_{g0}V_{g0})$")
    ax[1].set_title("(b) isothermal relation", fontsize=9)

    ax[2].semilogy(t[1:], np.abs(mg[1:] - mg[0]) / mg[0] + 1e-17, "-", lw=1.0)
    ax[2].axhline(1e-4, color="C3", lw=0.8, ls=":")
    ax[2].set_xlabel("$t$")
    ax[2].set_ylabel(r"$|\Delta m_g|/m_{g,0}$")
    ax[2].set_title("(c) gas inventory", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig_piston.png"))
    plt.close(fig)

    print("  piston drift", mg[-1] - mg[0], "ratio range",
          ratio.min(), ratio.max(), flush=True)


# ------------------------------------------------------------------ two branch
def _cloud_panels(files, title, fname, cmap="RdBu_r", vmin=-1, vmax=1,
                  extra=None, nshow=4, cblabel="φ", mask=None):
    files = files[:: max(1, len(files) // nshow)][:nshow]
    fig, axes = plt.subplots(1, len(files), figsize=(1.95 * len(files), 2.5))
    if len(files) == 1:
        axes = [axes]
    last = None
    for ax, f in zip(axes, files):
        phi = np.load(f)
        last = ax.imshow(phi, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                         interpolation="nearest")
        if mask is not None:
            ax.imshow(np.where(mask, 1.0, np.nan), origin="lower", cmap="Greys",
                      vmin=0, vmax=1.6, interpolation="nearest", alpha=0.85)
        tag = os.path.basename(f).replace("phi_", "").replace(".npy", "")
        ax.set_title("step %d" % int(tag), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
        if extra is not None:
            extra(ax, phi)
    fig.suptitle(title, fontsize=9, y=1.02)
    cb = fig.colorbar(last, ax=list(axes), fraction=0.025, pad=0.01)
    cb.set_label(cblabel)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def do_branch():
    out = []
    for sig, tag in ((0.0, "sigma0"), (0.02, "sigma002")):
        d = os.path.join(OUT, "snap_branch_" + tag)
        res = two_branch_case(steps=1800, every=200, sigma=sig,
                              snap_dir=d, snap_every=450, verbose=True)
        out.append(dict(sigma=sig, tag=tag,
                        v_a0=res.v_a0, v_b0=res.v_b0, p0=res.p0,
                        final=res.final.__dict__,
                        points=[p.__dict__ for p in res.points]))
        print("  branch sigma=%.2f pA=%.5f pB=%.5f" %
              (sig, res.final.p_a, res.final.p_b), flush=True)
    save_json("branch.json", out)

    for tag, sig in (("sigma0", 0.0), ("sigma002", 0.02)):
        d = os.path.join(OUT, "snap_branch_" + tag)
        files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npy"))
        _cloud_panels(files, r"two-branch displacement, $\sigma=%.2f$" % sig,
                      "fig_branch_%s.png" % tag, nshow=4)


# --------------------------------------------------------------------- porous
def do_porous():
    d = os.path.join(OUT, "snap_porous")
    res = porous_case(steps=4000, every=400, snap_dir=d, snap_every=1000,
                      verbose=True)
    save_json("porous.json", dict(porosity=res.porosity, v0=res.v0, v1=res.v1,
                                  displaced_frac=res.displaced_frac,
                                  gas_mass=res.gas_mass,
                                  drift=res.gas_mass_drift, bins=res.bins,
                                  p_mean=res.p_mean, points=res.points))
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npy"))
    _cloud_panels(files, "gas displacement through a cylinder array",
                  "fig_porous.png", nshow=4)


# ------------------------------------------------------------------ dam break
def do_dambreak():
    d = os.path.join(OUT, "snap_dambreak")
    res = dambreak_case(steps=6000, every=200, snap_dir=d, snap_every=600)
    save_json("dambreak.json", dict(nx=res.nx, ny=res.ny, a=res.a, h=res.h,
                                    drift=res.liquid_drift_percent,
                                    points=[p.__dict__ for p in res.points]))
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npy"))
    _cloud_panels(files, "dam break: interface at six times", "fig_dambreak.png",
                  nshow=6)

    tau = [p.t for p in res.points]
    xs = [p.xstar / p.tau if p.tau > 0 else np.nan for p in res.points]
    taus = [p.tau for p in res.points]
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.plot(taus, xs, "-", lw=1.0)
    ax.set_xlabel(r"$\tau=t\sqrt{g/a}$")
    ax.set_ylabel(r"$X^*/\tau$")
    fig.savefig(os.path.join(OUT, "fig_dambreak_curve.png"))
    plt.close(fig)


# ------------------------------------------------------------------ hydrostat
def do_hydrostatic():
    res = hydrostatic_case()
    save_json("hydrostatic.json", res.__dict__)


BANDS = dict(laplace=do_laplace, poiseuille=do_poiseuille, piston=do_piston,
             branch=do_branch, porous=do_porous, dambreak=do_dambreak,
             hydrostatic=do_hydrostatic)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(BANDS))
    a = ap.parse_args()
    for k in [s.strip() for s in a.only.split(",") if s.strip()]:
        print("==", k, flush=True)
        BANDS[k]()
    print("done")
