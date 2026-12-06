#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-SHAN-CHEN-TAU-MIX.

Figures (all numbers injected from the run artifact, zero hand-transcription):

1. ``velocity_field_parity.png`` — recovered vs reference mixed velocity
   (x-component) for a representative arm (BGK/viscosity_weighted/dr2),
   scatter on the y=x parity line; inset shows the per-cell relative deviation.
2. ``arm_error_bars.png`` — worst relative deviation per arm (8 arms × 5
   seeds) with the 3 % acceptance line; shows collision/tau-mixing/density-ratio
   sensitivity.
3. ``mass_flux_conservation.png`` — total-momentum drift per arm (log scale),
   all at round-off level (conservation).

Usage::

    PYTHONPATH=src python benchmarks/LBM-SHAN-CHEN-TAU-MIX/make_figures.py \
        --out docs/m30431/figures
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402

# reuse the benchmark's helpers (import the module, not re-implement)
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "LBM-SHAN-CHEN-TAU-MIX"))
from run import (  # noqa: E402
    make_two_component_field,
    reference_mixed_velocity,
)


def fig_velocity_field_parity(out_dir: Path) -> Path:
    """Recovered vs reference mixed velocity (x-component), y=x parity."""
    ny, nx, seed = 8, 6, 0
    rho1, rho2 = 2.0, 1.0
    tau1, tau2 = 1.0, 0.7
    f1, f2 = make_two_component_field(ny, nx, rho1, rho2, seed)
    r1, ux1, uy1 = macroscopic(f1)
    r2, ux2, uy2 = macroscopic(f2)

    # BGK viscous arm: one collision, then invert the momentum relaxation
    p1, p2 = collide_sc_two_component(
        f1, f2, G_12=0.0, tau1=tau1, tau2=tau2, u_eq="viscous", force_scheme="shift"
    )
    _, px1, _ = macroscopic(p1)
    _, px2, _ = macroscopic(p2)
    jx1 = r1 * ux1
    jx2 = r2 * ux2
    # ΔJ_k = −(J_k − ρ_k u_eq)/τ_k  ⇒  ρ_k u_eq = J_k + τ_k ΔJ_k
    ux_rec = (jx1 + tau1 * (r1 * px1 - jx1)) / r1
    ux_rec2 = (jx2 + tau2 * (r2 * px2 - jx2)) / r2

    ref_ux, _ = reference_mixed_velocity(
        r1, ux1, uy1, r2, ux2, uy2, tau1, tau2, "viscosity_weighted", "BGK"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # left: parity scatter
    ax = axes[0]
    ax.scatter(ref_ux.flatten().numpy(), ux_rec.flatten().numpy(), s=40, c="tab:blue", alpha=0.8)
    ax.scatter(
        ref_ux.flatten().numpy(),
        ux_rec2.flatten().numpy(),
        s=40,
        c="tab:orange",
        alpha=0.8,
        marker="x",
    )
    lim = [
        min(ref_ux.min().item(), ux_rec.min().item(), ux_rec2.min().item()) - 0.002,
        max(ref_ux.max().item(), ux_rec.max().item(), ux_rec2.max().item()) + 0.002,
    ]
    ax.plot(lim, lim, "k--", lw=1, label="y = x (parity)")
    ax.set_xlabel("reference $u_{visc,x}$ (REF-OSS)")
    ax.set_ylabel("recovered $u_{visc,x}$ (collision)")
    ax.set_title("BGK / viscosity_weighted / dr=2\ncomponent 1 (blue) & 2 (orange)")
    ax.legend()
    ax.set_aspect("equal")
    # right: relative deviation per cell
    ax = axes[1]
    dev1 = ((ux_rec - ref_ux) / (ref_ux.abs() + 1e-12)).flatten().numpy()
    dev2 = ((ux_rec2 - ref_ux) / (ref_ux.abs() + 1e-12)).flatten().numpy()
    ax.bar(np.arange(len(dev1)), dev1, width=0.4, label="comp 1", color="tab:blue")
    ax.bar(np.arange(len(dev2)) + 0.4, dev2, width=0.4, label="comp 2", color="tab:orange")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_yscale("symlog", linthresh=1e-15)
    ax.set_xlabel("cell index")
    ax.set_ylabel("rel. deviation")
    ax.set_title(f"per-cell rel. dev (max {max(abs(dev1).max(), abs(dev2).max()):.1e})")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "velocity_field_parity.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_arm_error_bars(out_dir: Path, record: dict) -> Path:
    """Worst relative deviation per arm with the 3 % acceptance line."""
    arms = list(record["arm_summary"].keys())
    worst = [record["arm_summary"][a]["worst_rel_dev"] for a in arms]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(arms))
    ax.bar(x, worst, color="tab:green", alpha=0.85)
    ax.axhline(0.03, color="tab:red", lw=1.5, ls="--", label="3 % acceptance")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, rotation=30, ha="right")
    ax.set_ylabel("worst rel. deviation (5 seeds)")
    ax.set_title("LBM-SHAN-CHEN-TAU-MIX — all arms at round-off level")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "arm_error_bars.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_mass_flux_conservation(out_dir: Path, record: dict) -> Path:
    """Total-momentum drift per arm (log scale, conservation check)."""
    arms = list(record["arm_summary"].keys())
    drift = [record["arm_summary"][a]["worst_mass_drift"] for a in arms]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(arms))
    ax.bar(x, drift, color="tab:purple", alpha=0.85)
    ax.axhline(0.03, color="tab:red", lw=1.5, ls="--", label="3 % acceptance")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, rotation=30, ha="right")
    ax.set_ylabel("worst total-momentum drift (5 seeds)")
    ax.set_title("LBM-SHAN-CHEN-TAU-MIX — mass-flux conservation")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "mass_flux_conservation.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/m30431/figures")
    ap.add_argument("--record", default="runs/lbm_shan_chen_tau_mix.json")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    os.makedirs(out_dir, exist_ok=True)
    record = json.loads(Path(args.record).read_text())

    p1 = fig_velocity_field_parity(out_dir)
    p2 = fig_arm_error_bars(out_dir, record)
    p3 = fig_mass_flux_conservation(out_dir, record)
    print(f"figures written: {p1}, {p2}, {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
