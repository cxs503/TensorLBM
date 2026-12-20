#!/usr/bin/env python3
"""LBM-ADDED-MASS-PBOX-R8-STOKES — report figures (zero-hand-copy from JSON).

Fig 1: C_a estimators (E2/E1, D_halfway/D_area) vs the combined unsteady-Stokes
       + confinement reference C_a_ref=1.1964 with the 10% tolerance band.
Fig 2: E2 fluid-momentum-budget force F_cyl(t) and box-mean U(t) for the
       beta=100 arm, showing the in-phase/quadrature structure.
Fig 3: velocity-magnitude field snapshot around the cylinder (same D2Q9 BGK +
       Guo + halfway-bounce-back machinery as the benchmark run).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.boussinesq import apply_guo_forcing  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    _interior_nodes,
    circle_mask,
)
from tensorlbm.solver import stream  # noqa: E402

OUT = Path("benchmarks/LBM-ADDED-MASS-PBOX-R8-STOKES/figs")
OUT.mkdir(parents=True, exist_ok=True)

RESULT = Path("runs/added_mass_r8_stokes.json")
C_A_REF = 1.1964
REL_TOL = 0.10


def fig1_ca_comparison() -> None:
    """C_a estimators vs combined reference + tolerance band."""
    r = json.loads(RESULT.read_text())
    ca = r["ca_extraction"]
    labels = ["E2\nD_halfway", "E1\nD_halfway", "E2\nD_area", "E1\nD_area"]
    vals = [ca["CA_E2_halfway"], ca["CA_E1_halfway"], ca["CA_E2_area"], ca["CA_E1_area"]]
    errs = [
        100.0 * (ca["CA_E2_halfway"] - C_A_REF) / C_A_REF,
        100.0 * (ca["CA_E1_halfway"] - C_A_REF) / C_A_REF,
        100.0 * (ca["CA_E2_area"] - C_A_REF) / C_A_REF,
        100.0 * (ca["CA_E1_area"] - C_A_REF) / C_A_REF,
    ]
    colors = ["tab:red", "tab:blue", "tab:red", "tab:blue"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(C_A_REF, color="k", ls="--", lw=1.4, label=f"combined ref $C_a$={C_A_REF:.4f}")
    ax.axhspan(
        C_A_REF * (1 - REL_TOL),
        C_A_REF * (1 + REL_TOL),
        color="g",
        alpha=0.12,
        label=f"$\\pm${REL_TOL * 100:.0f}% tolerance band",
    )
    ax.axhline(1.0, color="gray", ls=":", lw=1.0, label="inviscid $C_a$=1 (Lamb art.92)")
    bars = ax.bar(labels, vals, color=colors, alpha=0.75, width=0.55)
    for b, v, e in zip(bars, vals, errs):
        ax.annotate(
            f"{v:.3f}\n({e:+.1f}%)",
            (b.get_x() + b.get_width() / 2, v),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("$C_a$ (added-mass coefficient)")
    ax.set_ylim(0.9, 1.55)
    ax.set_title(
        "LBM-ADDED-MASS-PBOX-R8-STOKES — $C_a$ estimators vs combined ref (R=8, $\\beta$=100)"
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ca_comparison.png", dpi=100)
    plt.close(fig)
    print(f"[fig1] wrote {OUT / 'fig_ca_comparison.png'}")


def fig2_force_trace() -> None:
    """E2 momentum-budget force vs box-mean velocity (in-phase/quadrature)."""
    r = json.loads(RESULT.read_text())
    omega = r["numerics"]["omega"]
    a0 = r["numerics"]["a0"]
    n_fluid = r["numerics"]["n_fluid"]
    i0 = r["numerics"]["measure_start_step"]
    T = r["numerics"]["T_steps"]
    t = np.arange(i0, i0 + 2 * int(T), dtype=float)
    U_amp = r["harmonic"]["U"]["amp"]
    U_fit = U_amp * np.sin(omega * t)
    a_ext = a0 * np.cos(omega * t) * n_fluid
    dP = n_fluid * omega * U_amp * np.cos(omega * t)
    F2 = a_ext - dP

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(t / T, F2, color="tab:red", lw=1.4, label="$F_{cyl}$ (E2 momentum budget)")
    ax.plot(t / T, U_fit * 1e3, color="tab:blue", lw=1.2, label="$U_{box}$ $\\times 10^3$")
    ax.set_xlabel("time [periods]")
    ax.set_ylabel("force / velocity (lattice units)")
    ax.set_title(
        "LBM-ADDED-MASS-PBOX-R8-STOKES — in-phase force vs box-mean velocity ($\\beta$=100)"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_force_trace.png", dpi=100)
    plt.close(fig)
    print(f"[fig2] wrote {OUT / 'fig_force_trace.png'}")


def fig3_velocity_field() -> None:
    """Velocity-magnitude field snapshot (same machinery, beta=100)."""
    torch.set_num_threads(4)
    case = ArmCase(
        name="pbox_r8_stokes_field",
        D=16,
        kc=1.0,
        beta=100.0,
        u0=0.04,
        box=8.0,
        transient=1.5,
        measure=3.0,
    )
    D = case.D
    nx = ny = int(round(case.box * D))
    T = case.kc * D / case.u0
    omega = 2.0 * math.pi / T
    a0 = omega * case.u0
    nu = D * D / (case.beta * T)
    tau = 3.0 * nu + 0.5
    mask = circle_mask(nx, ny, D)
    fluid = ~mask
    interior = _interior_nodes(mask)
    rho0 = torch.ones((ny, nx), dtype=torch.float64)
    zero = torch.zeros_like(rho0)
    f = bounce_back_cells(equilibrium(rho0, zero, zero), mask)
    Fx = torch.zeros((ny, nx), dtype=torch.float64)
    Fy = torch.zeros_like(Fx)

    snap_step = int(round((case.transient + 1.0) * T))  # one period into the measurement window
    for step in range(1, snap_step + 1):
        t = float(step)
        a_t = a0 * math.cos(omega * t)
        Fx[fluid] = a_t
        old_solid = f[:, mask].clone()
        f = apply_guo_forcing(f, torch.stack([Fx, Fy]), tau)
        f[:, mask] = old_solid
        f = stream(f)
        rho, ux, uy = macroscopic(f)
        f = bounce_back_cells(f, mask)
        f[:, interior] = 0.0

    umag = torch.sqrt(ux**2 + uy**2).numpy()
    mask_n = mask.numpy()

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(
        umag.T,
        origin="lower",
        cmap="viridis",
        extent=[0, nx, 0, ny],
        vmax=float(umag.max()),
    )
    ax.contour(np.arange(nx), np.arange(ny), mask_n.T, levels=[0.5], colors="k", linewidths=1.5)
    cb = fig.colorbar(im, ax=ax, label="$|\\mathbf{u}|$ (lattice units)")
    ax.set_xlabel("$x$ [cells]")
    ax.set_ylabel("$y$ [cells]")
    ax.set_title(
        f"LBM-ADDED-MASS-PBOX-R8-STOKES — velocity field, step {snap_step} "
        f"(R=8, box=8D, $\\beta$=100, KC=1)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_velocity_field.png", dpi=100)
    plt.close(fig)
    print(f"[fig3] wrote {OUT / 'fig_velocity_field.png'} (max|u|={float(umag.max()):.4f})")


def main() -> int:
    fig1_ca_comparison()
    fig2_force_trace()
    fig3_velocity_field()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
