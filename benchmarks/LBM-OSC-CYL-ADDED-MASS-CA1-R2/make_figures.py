#!/usr/bin/env python3
"""Generate report figures for LBM-OSC-CYL-ADDED-MASS-CA1-R2 (round 2).

Figures:
  fig1_resolution_ladder.png  -- C_a(E2/E1, D_halfway) vs resolution D with the
                                 ideal-fluid reference 1.0 and the 15% band.
  fig2_field_snapshot.png     -- velocity-magnitude / pressure field around the
                                 fixed cylinder at a representative phase (D=16).

Inputs: the per-case cm.json / result.json written by run.py (runs/...), plus a
short local D=16 field run for the snapshot.  All numbers are read from JSON
(no hand-typed values).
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

REPO = Path(__file__).resolve().parents[2]  # repo root (benchmarks/<case>/ -> 2 up)
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    circle_mask,
    geometry_readout,
    run_arm,
)
from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.boussinesq import apply_guo_forcing  # noqa: E402
from tensorlbm.d2q9 import C, equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402

REF = 1.0
REL_TOL = 0.15


def load_cm(runs_root: Path) -> list[dict]:
    """Load per-case cm.json from the run output directory."""
    rows = []
    if not runs_root.exists():
        return rows
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        cmf = d / "cm.json"
        if cmf.exists():
            rows.append(json.loads(cmf.read_text()))
    return rows


def fig_resolution_ladder(rows: list[dict], out: Path) -> None:
    """C_a vs resolution D: E2 (primary) and E1 (cross-check), 15% band."""
    Ds = [r["D_input"] for r in rows if r.get("status") == "ok"]
    e2 = [r["CM_E2_halfway"] for r in rows if r.get("status") == "ok"]
    e1 = [r["CM_E1_halfway"] for r in rows if r.get("status") == "ok"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhspan(REF * (1 - REL_TOL), REF * (1 + REL_TOL), color="0.9", label="15% band")
    ax.axhline(REF, color="k", ls="--", lw=1, label="ideal-fluid C$_a$=1")
    ax.plot(Ds, e2, "o-", color="C0", label="E2 momentum budget (primary)")
    ax.plot(Ds, e1, "s--", color="C1", label="E1 Ladd momentum exchange")
    for x, y in zip(Ds, e2):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8)
    ax.set_xlabel("resolution D [lattice cells]")
    ax.set_ylabel("C$_a$ (in-phase, D$_{halfway}$)")
    ax.set_title("Oscillating-cylinder added mass vs resolution (16D box, KC=0.5)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_field_snapshot(out: Path, D: int = 16, box: float = 16.0, kc: float = 0.5,
                       u0: float = 0.02, n_periods: float = 1.5) -> None:
    """Velocity-magnitude + pressure field around the fixed cylinder (D=16)."""
    torch.set_num_threads(8)
    case = ArmCase(name="snap", D=D, kc=kc, beta=100.0, u0=u0, box=box,
                   transient=0.0, measure=n_periods)
    nx = ny = int(round(case.box * D))
    T = case.kc * D / case.u0
    omega = 2.0 * math.pi / T
    a0 = omega * case.u0
    nu = D * D / (case.beta * T)
    tau = 3.0 * nu + 0.5
    mask = circle_mask(nx, ny, D)
    fluid = ~mask
    geo = geometry_readout(mask)
    from tensorlbm.oscillatory_cylinder_inertia import _interior_nodes
    interior = _interior_nodes(mask)
    rho0 = torch.ones((ny, nx), dtype=torch.float64)
    zero = torch.zeros_like(rho0)
    f = equilibrium(rho0, zero, zero)
    f = bounce_back_cells(f, mask)
    Fx = torch.zeros((ny, nx), dtype=torch.float64)
    Fy = torch.zeros_like(Fx)
    n_steps = int(round(n_periods * T))
    for step in range(1, n_steps + 1):
        t = float( step)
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
    press = (rho / 3.0).numpy()
    # mask the solid for the plot
    umag_m = np.ma.masked_where(mask.numpy(), umag)
    press_m = np.ma.masked_where(mask.numpy(), press)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    im0 = axes[0].imshow(umag_m.T, origin="lower", cmap="viridis", aspect="equal")
    axes[0].set_title(f"|u| (D={D}, box={box:.0f}D, KC={kc})")
    axes[0].set_xlabel("x [cells]"); axes[0].set_ylabel("y [cells]")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(press_m.T, origin="lower", cmap="RdBu_r", aspect="equal")
    axes[1].set_title("p = rho/3 (lattice)")
    axes[1].set_xlabel("x [cells]"); axes[1].set_ylabel("y [cells]")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig] field snapshot saved: {out}")


def main() -> int:
    # match the suggested repro command --out runs/osc_cyl_added_mass_ca1_r2.json (repo root)
    runs_root = REPO / "runs" / "osc_cyl_added_mass_ca1_r2.json"
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_cm(runs_root)
    if rows:
        fig_resolution_ladder(rows, out_dir / "fig1_resolution_ladder.png")
        print(f"[fig] ladder: {len(rows)} rows -> {out_dir / 'fig1_resolution_ladder.png'}")
    else:
        print("[fig] no cm.json rows found under", runs_root, "-- ladder figure skipped")
    fig_field_snapshot(out_dir / "fig2_field_snapshot.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
