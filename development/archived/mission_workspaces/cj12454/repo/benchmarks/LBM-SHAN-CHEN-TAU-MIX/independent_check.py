#!/usr/bin/env python3
"""Independent re-verification for audit m30464 (does NOT import run.py).

Second-implementation cross-check of the LBM-SHAN-CHEN-TAU-MIX claim:

  * REF-OSS formula ``vel_mix = Σ(Vel·Rho/τ)/Σ(Rho/τ)`` transcribed here in
    plain numpy (independent of ``tensorlbm.mcmp_tau_mixed.oss_vel_mix``);
  * the library collision ``collide_sc_two_component(u_eq='viscous')`` is
    probed as a black box: one force-free step, the imposed common velocity is
    recovered by inverting the momentum relaxation, and compared with the
    independent formula;
  * total-momentum (mass-flux) conservation over the step is checked directly.

Only the *library* collision is imported (that is the object under test); the
reference formula and the recovery algebra are re-implemented here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402

CS2 = 1.0 / 3.0
LAMBDA_TRT = 3.0 / 16.0


def tau_minus(tau: float) -> float:
    """TRT anti-symmetric relaxation time τ₋ = ½ + Λ/(τ₊ − ½)."""
    return 0.5 + LAMBDA_TRT / (tau - 0.5)


def ref_vel_mix_np(rho1, ux1, uy1, rho2, ux2, uy2, tau1, tau2):
    """Independent transcription of REF-OSS: vel_mix = Σ(Vel·Rho/τ)/Σ(Rho/τ)."""
    w1 = rho1 / tau1
    w2 = rho2 / tau2
    ux = (w1 * ux1 + w2 * ux2) / (w1 + w2)
    uy = (w1 * uy1 + w2 * uy2) / (w1 + w2)
    return ux, uy


def make_field(ny, nx, rho1, rho2, seed, dtype=torch.float64):
    """Same random-field recipe as the benchmark (seeded, deterministic)."""
    g = torch.Generator().manual_seed(seed)
    r1 = rho1 * (1.0 + 0.1 * torch.rand((ny, nx), dtype=dtype, generator=g))
    r2 = rho2 * (1.0 + 0.1 * torch.rand((ny, nx), dtype=dtype, generator=g))
    ux1 = 0.05 * torch.rand((ny, nx), dtype=dtype, generator=g)
    uy1 = 0.3 * 0.05 * torch.rand((ny, nx), dtype=dtype, generator=g)
    ux2 = -0.03 * torch.rand((ny, nx), dtype=dtype, generator=g)
    uy2 = 0.3 * -0.03 * torch.rand((ny, nx), dtype=dtype, generator=g)
    return equilibrium(r1, ux1, uy1), equilibrium(r2, ux2, uy2)


def probe(f1, f2, tau1, tau2, tau_mixing):
    """Black-box probe: recover the common velocity the collision imposed."""
    rho1, ux1, uy1 = macroscopic(f1)
    rho2, ux2, uy2 = macroscopic(f2)
    post1, post2 = collide_sc_two_component(
        f1,
        f2,
        G_12=0.0,
        tau1=tau1,
        tau2=tau2,
        u_eq="viscous" if tau_mixing == "viscosity_weighted" else "mixture",
        force_scheme="shift",
    )
    _, px1, py1 = macroscopic(post1)
    _, px2, py2 = macroscopic(post2)
    jx1, jy1 = rho1 * ux1, rho1 * uy1
    jx2, jy2 = rho2 * ux2, rho2 * uy2
    # ΔJ_k = J_post − J = −(J − ρ u_eq)/τ  ⇒  ρ u_eq = J + τ·ΔJ
    ux_rec1 = (jx1 + tau1 * (rho1 * px1 - jx1)) / rho1
    uy_rec1 = (jy1 + tau1 * (rho1 * py1 - jy1)) / rho1
    ux_rec2 = (jx2 + tau2 * (rho2 * px2 - jx2)) / rho2
    uy_rec2 = (jy2 + tau2 * (rho2 * py2 - jy2)) / rho2

    # independent reference (numpy transcription)
    ref_ux, ref_uy = ref_vel_mix_np(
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
    # total-momentum drift (mass-flux conservation)
    j0 = float((jx1 + jx2).sum())
    j1 = float((rho1 * px1 + rho2 * px2).sum())
    drift = abs(j1 - j0) / (abs(j0) + 1e-300)
    return dev, drift


def main():
    results = {}
    worst_dev = 0.0
    worst_drift = 0.0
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
                "independent_worst_rel_dev": worst_dev,
                "independent_worst_mass_drift": worst_drift,
                "n_cases": len(results),
                "cases": results,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
