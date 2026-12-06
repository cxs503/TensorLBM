#!/usr/bin/env python3
"""Independent TRT-arm re-verification for audit m30464 (does NOT import run.py).

The benchmark's TRT arm is a *benchmark-helper* collision (not in the library).
This script re-implements the D2Q9 TRT two-component collision independently
(equilibrium + TRT split, same Ginzburg magic parameter) and checks:

  * the common velocity the TRT collision actually imposes equals the
    τ₋-weighted REF-OSS formula ``Σ(Vel·Rho/τ₋)/Σ(Rho/τ₋)`` (round-off);
  * total momentum is conserved over the step (the τ₋-weighted relaxation
    terms sum to zero).

The reference formula is transcribed in plain numpy here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import OPPOSITE, equilibrium, macroscopic  # noqa: E402

LAMBDA_TRT = 3.0 / 16.0


def tau_minus(tau: float) -> float:
    return 0.5 + LAMBDA_TRT / (tau - 0.5)


def ref_vel_mix_tau_minus_np(rho1, ux1, uy1, rho2, ux2, uy2, tau1, tau2):
    """REF-OSS with per-component τ₋ weights (independent numpy transcription)."""
    t1, t2 = tau_minus(tau1), tau_minus(tau2)
    w1 = rho1 / t1
    w2 = rho2 / t2
    ux = (w1 * ux1 + w2 * ux2) / (w1 + w2)
    uy = (w1 * uy1 + w2 * uy2) / (w1 + w2)
    return ux, uy


def make_field(ny, nx, rho1, rho2, seed, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r1 = rho1 * (1.0 + 0.1 * torch.rand((ny, nx), dtype=dtype, generator=g))
    r2 = rho2 * (1.0 + 0.1 * torch.rand((ny, nx), dtype=dtype, generator=g))
    ux1 = 0.05 * torch.rand((ny, nx), dtype=dtype, generator=g)
    uy1 = 0.3 * 0.05 * torch.rand((ny, nx), dtype=dtype, generator=g)
    ux2 = -0.03 * torch.rand((ny, nx), dtype=dtype, generator=g)
    uy2 = 0.3 * -0.03 * torch.rand((ny, nx), dtype=dtype, generator=g)
    return equilibrium(r1, ux1, uy1), equilibrium(r2, ux2, uy2)


def trt_collide(f1, f2, tau1, tau2, u_eq):
    """Independent D2Q9 TRT two-component collision (τ₊/τ₋ split)."""
    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)
    rho1_s = torch.clamp(rho1, min=1e-12)
    rho2_s = torch.clamp(rho2, min=1e-12)
    if u_eq == "viscous":
        w1 = rho1_s / tau_minus(tau1)
        w2 = rho2_s / tau_minus(tau2)
        ux = (w1 * ux1 + w2 * ux2) / (w1 + w2)
        uy = (w1 * uy1 + w2 * uy2) / (w1 + w2)
    else:  # mixture (barycentric)
        rt = rho1_s + rho2_s
        ux = (rho1_s * ux1 + rho2_s * ux2) / rt
        uy = (rho1_s * uy1 + rho2_s * uy2) / rt
    feq1 = equilibrium(rho1, ux, uy)
    feq2 = equilibrium(rho2, ux, uy)
    opp = OPPOSITE.to(f1.device)

    def _trt(f, feq, tau):
        tm = tau_minus(tau)
        fp = 0.5 * (f + f[opp])
        fm = 0.5 * (f - f[opp])
        feqp = 0.5 * (feq + feq[opp])
        feqm = 0.5 * (feq - feq[opp])
        return f - (fp - feqp) / tau - (fm - feqm) / tm

    return _trt(f1, feq1, tau1), _trt(f2, feq2, tau2)


def probe(f1, f2, tau1, tau2, tau_mixing):
    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)
    post1, post2 = trt_collide(
        f1,
        f2,
        tau1,
        tau2,
        u_eq="viscous" if tau_mixing == "viscosity_weighted" else "mixture",
    )
    _, px1, py1 = macroscopic(post1)
    _, px2, py2 = macroscopic(post2)
    jx1, jy1 = rho1 * ux1, rho1 * uy1
    jx2, jy2 = rho2 * ux2, rho2 * uy2
    # TRT relaxes momentum with τ₋: ΔJ = −(J − ρ u_eq)/τ₋ ⇒ ρ u_eq = J + τ₋·ΔJ
    t1, t2 = tau_minus(tau1), tau_minus(tau2)
    ux_rec1 = (jx1 + t1 * (rho1 * px1 - jx1)) / rho1
    uy_rec1 = (jy1 + t1 * (rho1 * py1 - jy1)) / rho1
    ux_rec2 = (jx2 + t2 * (rho2 * px2 - jx2)) / rho2
    uy_rec2 = (jy2 + t2 * (rho2 * py2 - jy2)) / rho2

    ref_ux, ref_uy = ref_vel_mix_tau_minus_np(
        rho1.numpy(),
        ux1.numpy(),
        uy1.numpy(),
        rho2.numpy(),
        ux2.numpy(),
        uy2.numpy(),
        tau1,
        tau2,
    )
    scale = max(float(np.abs(ref_ux).max()), float(np.abs(ref_uy).max()), 1e-300)
    dev = max(
        float(np.abs(ux_rec1.numpy() - ref_ux).max()) / scale,
        float(np.abs(uy_rec1.numpy() - ref_uy).max()) / scale,
        float(np.abs(ux_rec2.numpy() - ref_ux).max()) / scale,
        float(np.abs(uy_rec2.numpy() - ref_uy).max()) / scale,
    )
    j0 = float((jx1 + jx2).sum())
    j1 = float((rho1 * px1 + rho2 * px2).sum())
    drift = abs(j1 - j0) / (abs(j0) + 1e-300)
    return dev, drift


def main():
    worst_dev = 0.0
    worst_drift = 0.0
    results = {}
    for tau_mixing in ("common", "viscosity_weighted"):
        for dr in (2.0, 10.0):
            tau1, tau2 = (1.0, 1.0) if tau_mixing == "common" else (1.0, 0.7)
            for seed in range(5):
                f1, f2 = make_field(8, 6, dr, 1.0, seed)
                dev, drift = probe(f1, f2, tau1, tau2, tau_mixing)
                worst_dev = max(worst_dev, dev)
                worst_drift = max(worst_drift, drift)
                results[f"{tau_mixing}/dr{dr:g}/s{seed}"] = {
                    "rel_dev": dev,
                    "mass_drift": drift,
                }
    print(
        json.dumps(
            {
                "independent_trt_worst_rel_dev": worst_dev,
                "independent_trt_worst_mass_drift": worst_drift,
                "n_cases": len(results),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
