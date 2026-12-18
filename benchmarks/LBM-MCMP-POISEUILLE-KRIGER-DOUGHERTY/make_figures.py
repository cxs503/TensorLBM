"""Generate report figures for LBM-MCMP-POISEUILLE-KRIGER-DOUGHERTY."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "evidence")
os.makedirs(OUT, exist_ok=True)

PHI_M = 0.64
ETA0 = 2.5
G_X = 5e-05


def kd_eta_r(phi):
    return (1.0 - np.asarray(phi) / PHI_M) ** (-ETA0 * PHI_M)


def einstein_eta_r(phi):
    return 1.0 + ETA0 * np.asarray(phi)


def _load(f):
    with open(os.path.join(HERE, "cells", f"f{f}.json")) as fh:
        return json.load(fh)


def main():
    cells = {0.3: _load("0.3"), 0.5: _load("0.5"), 0.7: _load("0.7")}

    # --- Figure 1: eta_r vs phi ---
    fig, ax = plt.subplots(figsize=(5.5, 4))
    phi_grid = np.linspace(0.0, 0.62, 200)
    ax.plot(phi_grid, kd_eta_r(phi_grid), "b-", lw=2, label="Krieger-Dougherty (1959)")
    ax.plot(phi_grid, einstein_eta_r(phi_grid), "g--", lw=2, label="Einstein (1906) linear")
    ax.axhline(1.0, color="k", ls=":", lw=1.5, label="Measured (MCMP, tau_h = tau_l = 1.0)")

    phi_meas = sorted(cells.keys())
    eta_meas = [cells[f]["eta_r"] for f in phi_meas]
    ax.plot(phi_meas, eta_meas, "ro", ms=10, zorder=5, label="MCMP measured (this work)")
    for f, e in zip(phi_meas, eta_meas):
        ax.annotate(
            f"phi={f:g}\neta_r={e:.3f}",
            (f, e),
            textcoords="offset points",
            xytext=(10, 12),
            fontsize=9,
        )

    ax.set_xlabel("Heavy-phase volume fraction phi")
    ax.set_ylabel("Relative viscosity  eta_r = nu_eff / nu_0")
    ax.set_title(
        "SC-MCMP stratified channel: measured eta_r vs K-D / Einstein prediction\n"
        "No concentration dependence: both phases share tau = 1.0 (nu = 1/6)"
    )
    ax.set_xlim(0, 0.65)
    ax.set_ylim(0.8, 4.0)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eta_r_vs_phi.png"), dpi=80)
    plt.close(fig)
    print(f"saved {OUT}/eta_r_vs_phi.png")

    # --- Figure 2: velocity profile at phi=0.3 (measured vs analytic) ---
    c = cells[0.3]
    H = c["H"]
    nu = c["nu_0"]
    ny = c["ny"]
    y_meas = np.arange(ny) - 0.5  # half-way wall convention
    u_meas = np.array(c["u_profile_mix"])
    u_ana = np.where((y_meas >= 0) & (y_meas <= H), G_X * y_meas * (H - y_meas) / (2.0 * nu), 0.0)
    Q_ana = G_X * H**3 / (12.0 * nu)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(u_ana, y_meas, "b-", lw=2, label=f"Analytic single-phase Poiseuille (Q={Q_ana:.4f})")
    ax.plot(
        u_meas,
        y_meas,
        "ro",
        ms=4,
        alpha=0.7,
        label=f"MCMP measured at phi=0.3 (Q={c['Q_mix']:.4f})",
    )
    err = (c["Q_mix"] - Q_ana) / Q_ana
    ax.set_xlabel("u_x (lattice units)")
    ax.set_ylabel("y (lattice rows, half-way convention)")
    ax.set_title(
        f"Velocity profile at phi=0.3: Q error = {err * 100:+.2f}%\n"
        f"Flow is single-phase-equivalent (nu_eff = {c['nu_eff']:.5f} vs nu_0 = {nu:.5f})"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "profile_phi03.png"), dpi=80)
    plt.close(fig)
    print(f"saved {OUT}/profile_phi03.png")

    # --- Figure 3: alpha (heavy fraction) profile at phi=0.3 ---
    if c.get("alpha_profile"):
        a = np.array(c["alpha_profile"])
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(a, y_meas, "k-", lw=2)
        ax.axvline(0.5, color="r", ls="--", lw=1, label="alpha = 0.5 (interface)")
        target_h = 0.3 * H  # physical interface position (half-way convention)
        ax.axhline(
            c["interface_crossing"],
            color="g",
            ls=":",
            lw=1.5,
            label=f"measured crossing y={c['interface_crossing']:.2f} (target h={target_h:.2f})",
        )
        ax.set_xlabel("alpha (heavy-phase fraction)")
        ax.set_ylabel("y (lattice rows)")
        ax.set_title(
            f"Heavy-phase fraction profile at phi=0.3\n"
            f"phi_contrast={c['phi_contrast']:.3f} (stratified), "
            f"interface error={c['interface_position_error'] * 100:.2f}%"
        )
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "alpha_phi03.png"), dpi=80)
        plt.close(fig)
        print(f"saved {OUT}/alpha_phi03.png")


if __name__ == "__main__":
    main()
