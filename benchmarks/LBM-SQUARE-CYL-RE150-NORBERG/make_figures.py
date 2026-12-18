#!/usr/bin/env python3
"""Report figures for LBM-SQUARE-CYL-RE150-NORBERG (all numbers from run artifacts).

    python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/make_figures.py \
        --run runs/lbm_square_cyl_re150_norberg --out <figdir>

Produces:
  fig1_cd_cl_timeseries.png  Cd/Cl per-step history, analysis window shaded
  fig2_field_vorticity.png   final vorticity field (contour) + square body
  fig3_ref_comparison.png    Cd/St vs pinned reference with tolerance bands
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/lbm_square_cyl_re150_norberg")
    ap.add_argument("--out", default=str(HERE / "figures"))
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = json.loads((run / "results.json").read_text())
    p = res["params"]
    D, u_in = p["D"], p["u_in"]
    ref_cd, ref_st = res["ref"]["Cd"], res["ref"]["St"]
    tol_cd, tol_st = res["tolerance"]["Cd"], res["tolerance"]["St"]

    ser = np.load(run / f"series_D{D}.npz")
    cd, cl = ser["cd"], ser["cl"]
    w0 = int(ser["warmup_from"])
    t = np.arange(cd.size) / (u_in * D)  # convective time units D/u_in

    # ---- fig 1: Cd/Cl time series ------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, cd, lw=0.6, color="tab:blue")
    ax[0].axvline(w0 / (u_in * D), color="gray", ls="--", lw=0.8, label="analysis window start")
    ax[0].axhline(ref_cd, color="red", ls=":", lw=1.2, label=f"ref Cd = {ref_cd}")
    ax[0].axhline(
        res["got"]["Cd"],
        color="tab:blue",
        ls="-",
        lw=1.0,
        label=f"mean Cd = {res['got']['Cd']:.4f}",
    )
    ax[0].set_ylabel("Cd(t)")
    ax[0].legend(fontsize=8)
    ax[1].plot(t, cl, lw=0.6, color="tab:green")
    ax[1].axvline(w0 / (u_in * D), color="gray", ls="--", lw=0.8)
    ax[1].set_ylabel("Cl(t)")
    ax[1].set_xlabel("t (in D/u$_{in}$)")
    st_got = res["got"]["St"]
    st_txt = f"St = {st_got:.4f} (ref {ref_st})" if st_got is not None else "St unresolved"
    fig.suptitle(
        f"Square cylinder Re=150, D={D}, 40D×20D, blockage 5% — {res['verdict']}: {st_txt}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "fig1_cd_cl_timeseries.png", dpi=130)
    plt.close(fig)

    # ---- fig 2: vorticity field --------------------------------------------
    fld = np.load(run / f"field_D{D}.npz")
    ux, uy, mask = fld["ux"], fld["uy"], fld["mask"]
    dvdx = np.gradient(uy, axis=1)
    dudy = np.gradient(ux, axis=0)
    vort = dvdx - dudy
    fig, ax = plt.subplots(figsize=(9, 5))
    cs = ax.contourf(
        np.arange(vort.shape[1]),
        np.arange(vort.shape[0]),
        vort,
        levels=np.linspace(-np.abs(vort).max(), np.abs(vort).max(), 41),
        cmap="RdBu_r",
    )
    ax.contour(
        np.arange(vort.shape[1]),
        np.arange(vort.shape[0]),
        vort,
        levels=[0],
        colors="k",
        linewidths=0.5,
    )
    ax.imshow(mask, origin="lower", aspect="auto", cmap="gray", alpha=0.9)
    fig.colorbar(cs, ax=ax, label="vorticity (lattice units)")
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.set_title(f"Final vorticity field, step {p['steps_effective']} (square body in gray)")
    fig.tight_layout()
    fig.savefig(out / "fig2_field_vorticity.png", dpi=130)
    plt.close(fig)

    # ---- fig 3: ref comparison ----------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = ["Cd", "St"]
    refs = [ref_cd, ref_st]
    got = [res["got"]["Cd"], res["got"]["St"] if res["got"]["St"] is not None else 0.0]
    tols = [tol_cd, tol_st]
    x = np.arange(2)
    ax.bar(x - 0.2, refs, width=0.38, label="reference (pinned, VERIFIED_TABLE)", color="tab:gray")
    ax.bar(x + 0.2, got, width=0.38, label="this work (TensorLBM D2Q9 MRT)", color="tab:blue")
    for i, (r, g, tol) in enumerate(zip(refs, got, tols)):
        rel = abs(g - r) / r
        ok = rel <= tol
        ax.text(i + 0.2, g, f"{g:.3f}\n({rel:.1%})", ha="center", va="bottom", fontsize=9)
        ax.text(i - 0.2, r, f"{r:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(
            i,
            max(r, g) * 1.18,
            "PASS" if ok else "FAIL",
            ha="center",
            color="green" if ok else "red",
            fontsize=11,
            weight="bold",
        )
        ax.axhline(r * (1 + tol), color="green", ls=":", lw=0.8)
        ax.axhline(r * (1 - tol), color="green", ls=":", lw=0.8)
    ax.set_xticks(x, names)
    ax.set_ylabel("value")
    ax.set_title("Cd / St vs pinned reference (dotted = tolerance band)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_ref_comparison.png", dpi=130)
    plt.close(fig)

    print(f"figures -> {out}")
    for f in sorted(out.glob("*.png")):
        print(" ", f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
