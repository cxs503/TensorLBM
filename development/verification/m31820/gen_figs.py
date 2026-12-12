#!/usr/bin/env python3
"""m31820 — benchmark figures for LBM-DRIVER-CYLINDER-RESIST.

Reads the committed solver-run series (benchmarks/verified/cylinder/re100_dfg/
artifacts/level_D*_u0833.series.npz) and the D=20 field snapshot
(docs/m31630/field_D20.npz), re-applies the proper benchmark protocol
(transient=5 periods dropped, avg=12 tail periods) and renders:

* fig1_field.png  — D=20 vorticity field (Kármán vortex street)
* fig2a_series.png — C_D/C_L limit cycle on D=40 (tail window) vs the DFG C_D band
* fig2b_convergence.png — C_D vs lattice resolution (D=20/28/40) vs the DFG band

All numbers are read from the artifacts / recomputed from the series — nothing
is hand-copied.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.validation import cylinder_dfg as cdfg  # noqa: E402

ART = REPO / "benchmarks" / "verified" / "cylinder" / "re100_dfg" / "artifacts"
BAND = cdfg.REFERENCE_BANDS["2D-2"]
U = 0.0833


def tail_stats(D: int) -> dict:
    d = np.load(ART / f"level_D{D}_u0833.series.npz")
    cd = d["cd"].astype(np.float64)
    cl = d["cl"].astype(np.float64)
    dp = d["dp"].astype(np.float64)
    n = len(cd)
    period = cdfg.shedding_period_steps(D, U)
    avg = int(round(12 * period))
    w_cd = cd[-avg:]
    w_cl = cl[-avg:]
    w_dp = dp[-avg:]
    return {
        "D": D, "n": n, "period": period, "avg": avg,
        "cd": float(w_cd.mean()), "cd_std": float(w_cd.std()),
        "cl_amp": float(0.5 * (w_cl.max() - w_cl.min())),
        "st": None, "dp": float(w_dp.mean()),
        "cd_err_pct": cdfg.band_error(float(w_cd.mean()), BAND["cd"])["err_pct_vs_mid"],
        "cd_inside": bool(BAND["cd"][0] <= float(w_cd.mean()) <= BAND["cd"][1]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the archived m31820 DFG replay figures.")
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("runs/LBM-DRIVER-CYLINDER-RESIST/figures"))
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    rows = [tail_stats(D) for D in (20, 28, 40)]
    for r in rows:
        print(f"D={r['D']:2d}  cd={r['cd']:.4f}  err={r['cd_err_pct']:+.2f}%  "
              f"inside_band={r['cd_inside']}")

    # ---- fig1: D=20 vorticity field (Kármán vortex street) ----
    fld = np.load(REPO / "docs" / "m31630" / "field_D20.npz")
    vort = fld["vorticity"]
    solid = fld["solid"]
    dx = float(fld["dx"])
    fig, ax = plt.subplots(figsize=(10, 2.6))
    vmax = float(np.abs(vort).max())
    im = ax.imshow(vort, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   extent=[0, vort.shape[1] * dx, 0, vort.shape[0] * dx],
                   aspect="auto")
    ax.contour(solid, levels=[0.5], colors="k", linewidths=1.2,
               extent=[0, vort.shape[1] * dx, 0, vort.shape[0] * dx])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("DFG 2D-2 Re=100 — D=20 vorticity field (Kármán vortex street)")
    fig.colorbar(im, ax=ax, label="vorticity (1/s)")
    fig.tight_layout()
    fig.savefig(out / "fig1_field.png", dpi=150)
    print("fig1 saved ->", out / "fig1_field.png")

    # ---- fig2a: C_D/C_L limit cycle on D=40 (tail window) ----
    D = 40
    d = np.load(ART / f"level_D{D}_u0833.series.npz")
    cd = d["cd"].astype(np.float64)
    cl = d["cl"].astype(np.float64)
    period = cdfg.shedding_period_steps(D, U)
    avg = int(round(12 * period))
    start = len(cd) - avg
    steps = np.arange(start, len(cd))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, cd[start:], lw=0.7, label=f"$C_D$ (D={D})")
    ax.plot(steps, cl[start:], lw=0.7, label=f"$C_L$ (D={D})")
    ax.axhspan(BAND["cd"][0], BAND["cd"][1], color="C0", alpha=0.18,
               label=f"DFG $C_D$ band {BAND['cd'][0]:.3f}–{BAND['cd'][1]:.3f}")
    ax.axhline(rows[-1]["cd"], color="C0", ls="--", lw=1.2,
               label=f"$C_D$ mean {rows[-1]['cd']:.4f} "
                     f"(err {rows[-1]['cd_err_pct']:+.2f}%)")
    ax.set_xlabel("lattice step (proper tail window, 12 periods)")
    ax.set_ylabel("$C_D$, $C_L$")
    ax.set_title(f"DFG 2D-2 Re=100 — Cd/Cl limit cycle, D={D} "
                 f"(proper-protocol tail average)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2a_series.png", dpi=150)
    print("fig2a saved ->", out / "fig2a_series.png")

    # ---- fig2b: C_D vs resolution ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    Ds = [r["D"] for r in rows]
    cds = [r["cd"] for r in rows]
    errs = [r["cd_err_pct"] for r in rows]
    ax.plot(Ds, cds, "o-", color="C0", lw=1.5, label="TensorLBM (proper tail avg)")
    ax.axhspan(BAND["cd"][0], BAND["cd"][1], color="C2", alpha=0.25,
               label=f"DFG band {BAND['cd'][0]:.3f}–{BAND['cd'][1]:.3f}")
    ax.axhline(cdfg.band_mid(BAND["cd"]), color="C2", ls="--", lw=1,
               label=f"DFG mid {cdfg.band_mid(BAND['cd']):.4f}")
    for x, y, e in zip(Ds, cds, errs):
        ax.annotate(f"{e:+.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)
    ax.set_xlabel("lattice cells across cylinder diameter $D$")
    ax.set_ylabel("$C_D$")
    ax.set_title("DFG 2D-2 Re=100 — drag coefficient vs grid resolution")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2b_convergence.png", dpi=150)
    print("fig2b saved ->", out / "fig2b_convergence.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
