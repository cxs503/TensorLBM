#!/usr/bin/env python3
"""Generate report figures for LBM-MCMP-POISEUILLE-M5 (hard_qw38).

Produces (in artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/qw38/):
  fig1_profiles.png   - u(y) model vs coupled ref vs both registered refs (M=5)
  fig2_spurious.png   - uy(y) spurious-current profile (M=5)
  fig3_ladder.png     - convergence trend across viscosity ratios M=5, M=0.5
                        (Q and u_interface relative error vs coupled ref)

All numbers are read from the actual run outputs (zero hand-copy).
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "artifacts", "agentbench", "LBM-MCMP-POISEUILLE-M5", "qw38")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "benchmarks", "LBM-MCMP-POISEUILLE-M5"))

from hard_qw38.ref_fix import coupled_reference  # noqa: E402


def load_run(name):
    with open(os.path.join(REPO, "runs", name)) as f:
        return json.load(f)


def main():
    m5 = load_run("mcmp_poiseuille_m5_qw38.json")
    m05 = load_run("mcmp_poiseuille_m05_qw38.json")
    ref5 = coupled_reference(ny=33, M=5.0)
    ref05 = coupled_reference(ny=33, M=0.5)

    # ---- Fig 1: u(y) profiles (M=5) -------------------------------------
    ny = 33
    y = np.arange(ny)
    u_model = np.array(m5["u_profile_mix"])
    u_design = np.array(m5["ref_profile_design"])
    u_verified = np.array(m5["ref_profile_verified"])
    # coupled ref profile: re-solve BVP and sample at lattice rows
    import numpy as _np
    from scipy.integrate import solve_bvp

    H, h = ref5["H"], ref5["h"]
    nu1, nu2, tau1, tau2 = ref5["nu1"], ref5["nu2"], ref5["tau1"], ref5["tau2"]
    Gx, width = 5e-5, 3.0
    rh_h, rh_l = 0.7, 0.3
    yg = _np.linspace(0.0, H, 4001)

    def dens(yy):
        a = 0.5 * (1.0 - _np.tanh((yy - h) / width))
        return rh_h * a + rh_l * (1 - a), rh_l * a + rh_h * (1 - a)

    def ode(yy, Y):
        u1, v1, u2, v2 = Y
        r1, r2 = dens(yy)
        a1, a2 = r1 / tau1, r2 / tau2
        W = a1 + a2
        return _np.array(
            [
                v1,
                (-Gx + (a2 / (tau1 * W)) * (u1 - u2)) / nu1,
                v2,
                (-Gx - (a1 / (tau2 * W)) * (u1 - u2)) / nu2,
            ]
        )

    def bc(Yl, Yr):
        return _np.array([Yl[0], Yl[2], Yr[0], Yr[2]])

    nux = rh_h * nu1 + rh_l * nu2
    ug = Gx / (2 * nux) * yg * (H - yg)
    sol = solve_bvp(
        ode,
        bc,
        yg,
        _np.vstack([ug, _np.gradient(ug, yg), ug, _np.gradient(ug, yg)]),
        max_nodes=40000,
        tol=1e-10,
    )
    r1, r2 = dens(sol.x)
    umix = (r1 * sol.y[0] + r2 * sol.y[2]) / (r1 + r2)
    # sample at lattice rows (half-way offset: row j is at y = j - 0.5)
    u_coupled = _np.interp(y - 0.5, sol.x, umix)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(y, u_model, "o-", ms=3, lw=1, label="LBM model (M=5)")
    ax.plot(y, u_coupled, "-", lw=2, label="Coupled 2-comp ref (this work)")
    ax.plot(y, u_verified, "--", lw=1.5, label="Verified single-fluid ref (0.25301)")
    ax.plot(y, u_design, ":", lw=1.5, label="Design single-fluid ref (0.32768)")
    ax.axvline(h, color="gray", ls=":", lw=1, label=f"interface h={h}")
    ax.set_xlabel("y (lattice row)")
    ax.set_ylabel("u_x (lattice units)")
    ax.set_title("Stratified Poiseuille M=5: velocity profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_profiles.png"), dpi=90)
    plt.close(fig)

    # ---- Fig 2: spurious current profile (M=5) --------------------------
    # re-run not needed: use the spurious_diag output if present, else note
    sp_path = os.path.join(HERE, "spurious_diag.json")
    if os.path.exists(sp_path):
        with open(sp_path) as f:
            sp = json.load(f)
        uy = np.array(sp["uy_mix"])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(y, uy, "o-", ms=3, lw=1, color="crimson", label="u_y (mixture)")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(h, color="gray", ls=":", lw=1, label=f"interface h={h}")
        umax = m5["got"]["u_max_mix"]
        ax.set_xlabel("y (lattice row)")
        ax.set_ylabel("u_y (lattice units)")
        ax.set_title(
            f"Spurious current M=5: max|u_y|={m5['got']['spurious_mix']:.4f} "
            f"= {m5['got']['spurious_mix'] / umax * 100:.0f}% of u_max"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig2_spurious.png"), dpi=90)
        plt.close(fig)

    # ---- Fig 3: convergence trend across viscosity ratios ----------------
    def relerr(got, ref):
        return (got - ref) / ref * 100.0

    Ms = [0.5, 5.0]
    errQ = [
        relerr(m05["got"]["Q_total"], ref05["Q_total"]),
        relerr(m5["got"]["Q_total"], ref5["Q_total"]),
    ]
    errU = [
        relerr(m05["got"]["u_interface"], ref05["u_interface"]),
        relerr(m5["got"]["u_interface"], ref5["u_interface"]),
    ]
    spur = [
        m05["got"]["spurious_mix"] / m05["got"]["u_max_mix"] * 100.0,
        m5["got"]["spurious_mix"] / m5["got"]["u_max_mix"] * 100.0,
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar([str(m) for m in Ms], errQ, color="steelblue")
    axes[0].axhline(5, color="g", ls="--", lw=1, label="+5%")
    axes[0].axhline(-5, color="g", ls="--", lw=1, label="-5%")
    axes[0].set_title("Q_total rel. error vs coupled ref")
    axes[0].set_ylabel("%")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar([str(m) for m in Ms], errU, color="darkorange")
    axes[1].axhline(5, color="g", ls="--", lw=1, label="+5%")
    axes[1].axhline(-5, color="g", ls="--", lw=1, label="-5%")
    axes[1].set_title("u_interface rel. error vs coupled ref")
    axes[1].set_ylabel("%")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    axes[2].bar([str(m) for m in Ms], spur, color="crimson")
    axes[2].axhline(0.5, color="g", ls="--", lw=1, label="0.5% threshold")
    axes[2].set_title("Spurious current (% of u_max)")
    axes[2].set_ylabel("%")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")
    for ax in axes:
        ax.set_xlabel("viscosity ratio M")
    fig.suptitle("Trend across viscosity ratios (ny=33)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_ladder.png"), dpi=90)
    plt.close(fig)

    # ---- summary JSON (zero hand-copy source for the report) ------------
    summary = dict(
        M5=dict(
            Q_model=m5["got"]["Q_total"],
            uifc_model=m5["got"]["u_interface"],
            umax=m5["got"]["u_max_mix"],
            spurious=m5["got"]["spurious_mix"],
            ref_Q=ref5["Q_total"],
            ref_uifc=ref5["u_interface"],
            err_Q=relerr(m5["got"]["Q_total"], ref5["Q_total"]),
            err_uifc=relerr(m5["got"]["u_interface"], ref5["u_interface"]),
            spurious_pct=m5["got"]["spurious_mix"] / m5["got"]["u_max_mix"] * 100.0,
            ref_design_Q=m5["ref_design"]["Q_total"],
            ref_verified_Q=m5["ref_verified"]["Q_total"],
            err_Q_design=relerr(m5["got"]["Q_total"], m5["ref_design"]["Q_total"]),
            err_Q_verified=relerr(m5["got"]["Q_total"], m5["ref_verified"]["Q_total"]),
        ),
        M05=dict(
            Q_model=m05["got"]["Q_total"],
            uifc_model=m05["got"]["u_interface"],
            umax=m05["got"]["u_max_mix"],
            spurious=m05["got"]["spurious_mix"],
            ref_Q=ref05["Q_total"],
            ref_uifc=ref05["u_interface"],
            err_Q=relerr(m05["got"]["Q_total"], ref05["Q_total"]),
            err_uifc=relerr(m05["got"]["u_interface"], ref05["u_interface"]),
            spurious_pct=m05["got"]["spurious_mix"] / m05["got"]["u_max_mix"] * 100.0,
        ),
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
