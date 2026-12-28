#!/usr/bin/env python3
"""Generate report figures for LBM-OSC-CYL-ADDED-MASS-CA2 (R3, mission 32751).

Inputs (run artifacts in runs/osc_cyl_added_mass_ca2_r3):
  res{16,24,32}/ca.json, res{16,24,32}/trace.npz, res{16,24,32}/result.json
  field_snapshot_D16.npz (local short run, snapshot_field.py)
  docs/m32751/regime_sweep.json (diagnostic arms: Ma, beta, KC, ladder, box)

Outputs: fig_convergence.png, fig_force_trace.png, fig_field.png, fig_regime.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = ROOT / "runs" / "osc_cyl_added_mass_ca2_r3"
SWEEP = ROOT / "docs" / "m32751" / "regime_sweep.json"

REF = 1.0
REL_TOL = 0.15


def load_ca(name: str) -> dict:
    return json.loads((RUNS / name / "ca.json").read_text())


def main() -> int:
    names = ["res16", "res24", "res32"]
    cas = {n: load_ca(n) for n in names}
    Ds = [cas[n]["D_input"] for n in names]
    case = json.loads((HERE / "case.json").read_text())
    beta = float(case["params"]["beta"])
    u0 = float(case["params"]["u0"])

    sys.path.insert(0, str(ROOT / "src"))
    from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
        compressible_added_mass_correction,
        potential_reference,
        stokes_cylinder_coefficients,
    )

    stokes = stokes_cylinder_coefficients(beta)
    ci_stokes = stokes["C_I_viscous"]
    pot = potential_reference(256, 256, 32)
    omega = 2.0 * math.pi / (float(case["params"]["KC"]) * 32.0 / u0)
    ac = compressible_added_mass_correction(omega, 16.0)
    pred_half = pot["c_a_halfway"] * ci_stokes * ac["K_inphase"]

    sweep = json.loads(SWEEP.read_text())

    # ---- fig 1: convergence of C_a vs D (R3 regime) + R2 ladder for contrast ----
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=100)
    ax.axhspan(
        REF * (1 - REL_TOL), REF * (1 + REL_TOL), color="green", alpha=0.12, label="15% pass band"
    )
    ax.axhline(REF, color="k", lw=1.6, label="ref C_a=1.0 (inviscid, Lamb art.92)")
    ax.axhline(
        pred_half,
        color="purple",
        lw=1.2,
        ls="--",
        label=f"analytic budget {pred_half:.3f} (same-mask potential x Stokes x K(z))",
    )
    for key, color, mk, lab in [
        ("CA_E2_halfway", "tab:blue", "o", "R3 E2 Ladd, D_halfway (headline)"),
        ("CA_E1_halfway", "tab:red", "^", "R3 E1 momentum budget, D_halfway"),
        ("CA_E2_area", "tab:cyan", "s", "R3 E2 Ladd, D_area"),
    ]:
        ax.plot(Ds, [cas[n][key] for n in names], marker=mk, color=color, lw=1.4, ms=7, label=lab)
    r2 = sweep["ladder_beta100_u004_D_area"]["rows"]
    ax.plot(
        [r["D"] for r in r2],
        [r["C_a"] for r in r2],
        marker="x",
        color="gray",
        ls=":",
        lw=1.1,
        label="R2 E2, D_area (beta=100, u0=0.04)",
    )
    ax.set_xlabel("cylinder diameter D [lattice cells]")
    ax.set_ylabel("in-phase coefficient C_a (Morison LS)")
    ax.set_title(f"CA2 R3: added mass vs resolution (KC=1, beta={beta:.0f}, u0={u0}, box=8D, D2Q9)")
    ax.set_xticks(Ds)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_convergence.png")
    plt.close(fig)

    # ---- fig 2: force trace + Morison fit at finest resolution ----
    n = "res32"
    tr = np.load(RUNS / n / "trace.npz")
    res = json.loads((RUNS / n / "result.json").read_text())
    t = np.asarray(tr["t"], float)
    F_mem = np.asarray(tr["F_mem"], float)
    U = np.asarray(tr["U"], float)
    om = float(tr["omega"])
    i0 = res["numerics"]["measure_start_step"]
    D_h = res["geometry"]["D_halfway"]

    sl = slice(i0, None)
    sl_m = slice(i0, len(t) - 1)
    tt = t[sl]
    cols = [np.ones_like(tt)]
    for k in (1, 2):
        cols += [np.cos(k * om * tt), np.sin(k * om * tt)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, U[sl], rcond=None)
    u_cos, u_sin = coef[1], coef[2]
    tm = t[sl_m]
    dU = -om * u_cos * np.sin(om * tm) + om * u_sin * np.cos(om * tm)
    Um = U[sl_m]
    V = math.pi * D_h**2 / 4.0
    b1 = V * dU
    b2 = 0.5 * D_h * Um * np.abs(Um)
    B = np.stack([b1, b2], axis=1)
    ca, cd = np.linalg.solve(B.T @ B, B.T @ F_mem[sl_m])
    F_fit = ca * b1 + cd * b2

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.4), dpi=100, sharex=True)
    ax1.plot(tm, F_mem[sl_m], lw=0.8, color="tab:blue", alpha=0.75, label="E2 Ladd force F(t)")
    ax1.plot(tm, F_fit, lw=1.6, color="tab:red", label=f"Morison fit: C_a={ca:.3f}, C_D={cd:.3f}")
    ax1.set_ylabel("force on cylinder [lattice units]")
    ax1.set_title(
        f"CA2 R3 res32 (D_halfway={D_h:.2f}): force trace vs Morison LS fit, last 3 periods"
    )
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    U_fit = u_cos * np.cos(om * tm) + u_sin * np.sin(om * tm)
    ax2.plot(tm, Um, lw=0.8, color="tab:green", alpha=0.8, label="measured box-mean U(t)")
    ax2.plot(tm, U_fit, lw=1.4, color="tab:orange", label="2-harmonic fit of U(t)")
    ax2.set_ylabel("box-mean velocity U(t)")
    ax2.set_xlabel("time [lattice steps]")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_force_trace.png")
    plt.close(fig)

    # ---- fig 3: velocity field snapshot (D=16, peak-velocity phase) ----
    snap = RUNS / "field_snapshot_D16.npz"
    fs = np.load(snap)
    ux, uy, mask = fs["ux"], fs["uy"], fs["mask"]
    speed = np.sqrt(ux**2 + uy**2)
    speed[mask] = np.nan
    fig, ax = plt.subplots(figsize=(5.6, 5.6), dpi=100)
    im = ax.pcolormesh(speed, shading="auto", cmap="viridis")
    ax.contour(mask, levels=[0.5], colors="k", linewidths=1.2)
    ax.set_title(
        f"CA2 R3 D=16: |u| field at t={int(fs['t'])} (T={fs['T']:.0f}), peak-velocity phase"
    )
    ax.set_xlabel("x [cells]")
    ax.set_ylabel("y [cells]")
    fig.colorbar(im, ax=ax, label="|u| [lattice units]")
    fig.tight_layout()
    fig.savefig(HERE / "fig_field.png")
    plt.close(fig)

    # ---- fig 4: regime diagnostics (Ma sweep and beta sweep, D=32) ----
    ma = sweep["ma_sweep_beta100_kc1_D32"]["rows"]
    bb = sweep["beta_sweep_u002_kc1_D32"]["rows"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=100)

    zs = np.linspace(0.0, 0.24, 60)
    kth = [compressible_added_mass_correction(z, 1.0, 1.0)["K_inphase"] for z in zs]
    c0 = ma[-1]["C_a"] / ma[-1]["K_acoustic_theory"]  # amplitude-normalised baseline
    axl.plot(
        zs,
        [c0 * k for k in kth],
        color="purple",
        ls="--",
        label=f"compressible K(z) x {c0:.3f} (anchored at z->0)",
    )
    axl.plot(
        [r["omega_R_over_cs"] for r in ma],
        [r["C_a"] for r in ma],
        "o-",
        color="tab:blue",
        label="LBM, beta=100, D=32 (u0=0.04/0.02/0.01)",
    )
    axl.axhline(REF, color="k", lw=1.2, label="inviscid C_a=1.0")
    axl.axhspan(REF * 1.15, REF * 1.35, color="red", alpha=0.06)
    axl.set_xlabel(r"acoustic compactness $z=\omega R/c_s=\pi\,Ma/KC$")
    axl.set_ylabel(r"$C_a$ ($D_{area}$ normalisation)")
    axl.set_title("R2 defect: finite-Ma acoustic bias (unresolved by the D ladder)")
    axl.legend(fontsize=7)
    axl.grid(alpha=0.3)

    bs = np.geomspace(60, 600, 80)
    gam = [stokes_cylinder_coefficients(b)["C_I_viscous"] for b in bs]
    axr.plot(
        bs,
        [pot["c_a_halfway"] * g for g in gam],
        color="purple",
        ls="--",
        label=r"same-mask potential ($D_{halfway}$) x Re $\Gamma(\beta)$",
    )
    axr.plot(
        bs,
        [pot["c_a_area"] * g for g in gam],
        color="orange",
        ls=":",
        label=r"same-mask potential ($D_{area}$) x Re $\Gamma(\beta)$",
    )
    axr.plot(
        [r["beta"] for r in bb],
        [r["C_a"] for r in bb],
        "s-",
        color="tab:blue",
        label="LBM E2 Ladd, D=32, u0=0.02",
    )
    axr.plot(
        [beta],
        [cas["res32"]["CA_E2_area"]],
        "D",
        color="tab:cyan",
        ms=9,
        label="R3 finest (D_area)",
    )
    axr.axhline(REF, color="k", lw=1.2)
    axr.axhspan(REF * (1 - REL_TOL), REF * (1 + REL_TOL), color="green", alpha=0.12)
    axr.set_xscale("log")
    axr.set_xlabel(r"Stokes number $\beta = D^2/(\nu T)$")
    axr.set_ylabel(r"in-phase coefficient $C_a$")
    axr.set_title(r"beta choice: exact unsteady-Stokes bias vs the 15% band")
    axr.legend(fontsize=7)
    axr.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_regime.png")
    plt.close(fig)

    print(
        "figures written:",
        [
            str(HERE / f)
            for f in (
                "fig_convergence.png",
                "fig_force_trace.png",
                "fig_field.png",
                "fig_regime.png",
            )
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
