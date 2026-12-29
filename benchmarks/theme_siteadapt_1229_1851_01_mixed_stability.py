"""One-click reproduction: bf16 mixed-precision GEMM collision.

Measures, on a periodic shear-wave decay problem with a known analytic
solution, four collision routes:

  * ``direct``                      -- non-GEMM BGK (baseline)
  * ``gemm_fp32``                   -- FP32 two-GEMM BGK
  * ``mixed_bf16``                  -- FP32 state, BF16 equilibrium GEMM
  * ``mixed_bf16_conservative``     -- BF16 GEMM + mass/momentum restore

Two quantities are reported per route:

  1. ``single_step_op_rel_err`` -- max over sampled steps of
     ``max|route(f) - fp64_ref(f)| / max|fp64_ref(f)|`` for the *same* input
     ``f``.  This isolates the GEMM operand precision from trajectory
     divergence.
  * ``relative_amplitude_error`` / ``relative_mass_drift`` /
     ``effective_viscosity`` -- long-term behaviour after ``steps`` steps.

The bounds below are declared from first principles *before* looking at the
measured values: BF16 has an 8-bit mantissa, unit roundoff ``u = 2**-9 =
1.95e-3``.  The equilibrium GEMM sums ``q`` products (10 for D2Q9, 19 for
D3Q19); worst-case operand-rounding accumulation is of order ``u*q`` and the
``/tau`` relaxation propagates it at the same order, hence the single-step
bound ``10*u ~ 2e-2``.  The stability bounds are gates, not tight fits.

No production accuracy claim is made; this is a numerical-stability
characterisation of the experimental mixed-precision route.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from tensorlbm.gemm_collision import (
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
    collide_bgk_gemm_mixed_conservative,
)

# --- pre-declared bounds (first principles, see module docstring) ----------
BF16_UNIT_ROUNDOFF = 2.0 ** -9  # 1.95e-3
SINGLE_STEP_BOUND = 2.0e-2  # ~10 x BF16 unit roundoff
STABILITY_AMP_BOUND = 1.0e-2  # long-term amplitude vs the FP32 GEMM reference route
STABILITY_MASS_BOUND = 1.0e-6  # conservative-route mass drift
STABILITY_NU_TOL = 0.10  # effective viscosity within 10% of target

_U0 = 0.02  # initial shear amplitude


def _kernels(lattice: str):
    if lattice == "D2Q9":
        from tensorlbm.d2q9 import equilibrium, macroscopic
        from tensorlbm.solver import collide_bgk, stream

        return equilibrium, macroscopic, collide_bgk, stream, 2
    if lattice == "D3Q19":
        from tensorlbm.d3q19 import equilibrium3d as equilibrium
        from tensorlbm.d3q19 import macroscopic3d as macroscopic
        from tensorlbm.solver3d import collide_bgk3d as collide_bgk
        from tensorlbm.solver3d import stream3d as stream

        return equilibrium, macroscopic, collide_bgk, stream, 3
    raise ValueError("unsupported lattice: %s" % lattice)


def _initial(lattice: str, n: int, u0: float = _U0):
    equilibrium, _, _, _, d = _kernels(lattice)
    y = torch.arange(n)
    wave = torch.sin(2.0 * math.pi * y / n)[:, None].expand(n, n)
    if d == 3:
        wave = wave.unsqueeze(0).expand(n, n, n)
    rho = torch.ones_like(wave)
    f0 = equilibrium(rho, u0 * wave, *[torch.zeros_like(wave) for _ in range(d - 1)])
    return f0, wave


def measure(
    lattice: str,
    n: int,
    steps: int,
    tau: float,
    u0: float = _U0,
) -> dict:
    """Run all four routes and return a measurement dict (no assertions)."""
    if n < 8 or steps < 1 or not 0.5 < tau < 2.0:
        raise ValueError("invalid grid, steps or tau")
    _, macroscopic, collide_bgk, stream, d = _kernels(lattice)
    f0, wave = _initial(lattice, n, u0)
    routes = {
        "direct": lambda f: collide_bgk(f, tau),
        "gemm_fp32": lambda f: collide_bgk_gemm(f, tau, lattice=lattice),
        "mixed_bf16": lambda f: collide_bgk_gemm_mixed(f, tau, lattice=lattice),
        "mixed_bf16_conservative": lambda f: collide_bgk_gemm_mixed_conservative(
            f, tau, lattice=lattice
        ),
    }
    nu = (tau - 0.5) / 3.0
    k = 2.0 * math.pi / n
    expected_final = u0 * math.exp(-nu * k * k * steps)
    rows = {}
    for name, col in routes.items():
        f = f0.clone()
        mass0 = float(f.double().sum())
        t0 = time.perf_counter()
        worst_op = 0.0
        for s in range(steps):
            out = col(f)
            # same-input operator error vs the FP64 reference, every step
            fr = collide_bgk_gemm(f.double(), tau, lattice=lattice)
            worst_op = max(
                worst_op, float((out.double() - fr).abs().max() / fr.abs().max())
            )
            f = stream(out)
        elapsed = time.perf_counter() - t0
        _, ux, *_ = macroscopic(f)
        amp = float((ux.double() * wave.double()).sum() / wave.double().square().sum())
        mass = float(f.double().sum())
        row = {
            "finite": bool(torch.isfinite(f).all()),
            "elapsed_s": round(elapsed, 3),
            "single_step_op_rel_err": worst_op,
            "amplitude": amp,
            "analytic_amplitude": expected_final,
            "relative_amplitude_error": abs(amp - expected_final) / expected_final,
            "relative_mass_drift": abs(mass - mass0) / mass0,
        }
        if amp > 0.0:
            row["effective_viscosity"] = -math.log(amp / u0) / (k * k * steps)
        rows[name] = row
    return {
        "lattice": lattice,
        "n": n,
        "steps": steps,
        "tau": tau,
        "viscosity": nu,
        "u0": u0,
        "bounds": {
            "bf16_unit_roundoff": BF16_UNIT_ROUNDOFF,
            "single_step": SINGLE_STEP_BOUND,
            "stability_amp": STABILITY_AMP_BOUND,
            "stability_mass": STABILITY_MASS_BOUND,
            "stability_nu_tol": STABILITY_NU_TOL,
        },
        "rows": rows,
    }


def single_step_ok(result: dict, route: str) -> bool:
    return result["rows"][route]["single_step_op_rel_err"] <= result["bounds"]["single_step"]


def stability_gate(result: dict, route: str = "mixed_bf16_conservative",
                   ref_route: str = "gemm_fp32"):
    """Return ``(passed, violations)`` for the long-term stability gate.

    The amplitude is compared against the FP32 GEMM reference route (not the
    analytic solution) so that the gate isolates the BF16 effect from the
    LBM dispersion error that both routes share at coarse resolution.
    """
    row = result["rows"][route]
    ref = result["rows"][ref_route]
    b = result["bounds"]
    violations = []
    if not row["finite"]:
        violations.append("final state not finite")
    amp_rel = abs(row["amplitude"] - ref["amplitude"]) / ref["amplitude"]
    if amp_rel > b["stability_amp"]:
        violations.append(
            "amplitude vs FP32 ref %.3e > %.3e" % (amp_rel, b["stability_amp"])
        )
    if row["relative_mass_drift"] > b["stability_mass"]:
        violations.append(
            "mass drift %.3e > %.3e" % (row["relative_mass_drift"], b["stability_mass"])
        )
    nu_eff = row.get("effective_viscosity")
    if nu_eff is not None:
        if abs(nu_eff - result["viscosity"]) / result["viscosity"] > b["stability_nu_tol"]:
            violations.append(
                "nu_eff %.5f off target %.5f by > %.0f%%"
                % (nu_eff, result["viscosity"], 100.0 * b["stability_nu_tol"])
            )
    return len(violations) == 0, violations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cases = [
        ("D2Q9", 32, 500, 0.8),
        ("D3Q19", 16, 300, 0.8),
    ]
    payload = {
        "cases": [measure(lat, n, steps, tau) for (lat, n, steps, tau) in cases]
    }
    with open(args.out, "w") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
