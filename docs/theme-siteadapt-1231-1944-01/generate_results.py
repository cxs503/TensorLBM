"""Re-runnable evidence generator for task theme-siteadapt-1231-1944-01.

Runs the D3Q19 MRT mixed-precision (bf16 reconstruction GEMM / fp32 state)
collision against the FP64 reference ``collide_mrt_gemm`` and writes
``results.json`` (zero hand-copy).  Pre-registered bounds are first-principles
(bf16 8-bit mantissa; 19-term reconstruction GEMM) and are NOT tuned to the
measured values.

Usage (container CPU):
    PYTHONPATH=$PWD/src python3 docs/theme-siteadapt-1231-1944-01/generate_results.py
"""

from __future__ import annotations

import json
import os

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_collision import collide_mrt_gemm
from tensorlbm.theme_siteadapt_1231_1944_01_mrt_mixed import collide_mrt_gemm_mixed

L = 16
TAU = 0.8
SEED = 0
N_STEPS = 200
BF16_RECON_BOUND = 19 * 2 ** -8  # 0.07421875, first-principles
STAB_ENERGY_TOL = 1.05
STAB_MOMENTUM_TOL = 1.05


def _initial_state() -> torch.Tensor:
    torch.manual_seed(SEED)
    f0 = equilibrium3d(
        torch.full((L, L, L), 1.0),
        torch.full((L, L, L), 0.02),
        torch.zeros((L, L, L)),
        torch.zeros((L, L, L)),
    )
    f0 = f0 + 0.01 * torch.randn_like(f0)
    return f0.clamp_min(1e-6)


def main() -> None:
    f0 = _initial_state()

    # --- single-step operator equivalence (mixed bf16 vs fp64 reference) ---
    ref = collide_mrt_gemm(f0.double(), TAU)
    mix = collide_mrt_gemm_mixed(f0.float(), TAU)
    diff = (mix.double() - ref).abs()
    rel_linf = diff.max().item() / ref.abs().max().item()
    per_elem = (diff / (ref.abs() + 1e-6)).max().item()

    # --- 200-step collision-only stability (mixed arm) ---
    f = f0.float().clone()
    e0 = (f.double() ** 2).sum().item()
    r, ux, _, _ = macroscopic3d(f.double())
    m0 = (r * ux).sum().item()
    e_max, e_min = e0, e0
    m_max = abs(m0)
    all_finite = True
    for _ in range(N_STEPS):
        f = collide_mrt_gemm_mixed(f, TAU)
        if not torch.isfinite(f).all():
            all_finite = False
            break
        e = (f.double() ** 2).sum().item()
        r, ux, _, _ = macroscopic3d(f.double())
        m = (r * ux).sum().item()
        e_max, e_min = max(e_max, e), min(e_min, e)
        m_max = max(m_max, abs(m))

    # --- 200-step trajectory divergence (mixed vs fp64 reference), diagnostic ---
    fm = f0.float().clone()
    fr = f0.double().clone()
    div_max = 0.0
    for _ in range(N_STEPS):
        fm = collide_mrt_gemm_mixed(fm, TAU)
        fr = collide_mrt_gemm(fr, TAU)
        div = (fm.double() - fr).abs().max().item() / fr.abs().max().item()
        div_max = max(div_max, div)

    gates = {
        "single_step_rel_linf": {
            "value": rel_linf,
            "bound": BF16_RECON_BOUND,
            "pass": rel_linf <= BF16_RECON_BOUND,
        },
        "single_step_per_elem": {
            "value": per_elem,
            "bound": BF16_RECON_BOUND,
            "pass": per_elem <= BF16_RECON_BOUND,
        },
        "stability_all_finite": {"value": all_finite, "pass": all_finite},
        "stability_energy_max_ratio": {
            "value": e_max / e0,
            "bound": STAB_ENERGY_TOL,
            "pass": (e_max / e0) <= STAB_ENERGY_TOL,
        },
        "stability_momentum_max_ratio": {
            "value": m_max / abs(m0),
            "bound": STAB_MOMENTUM_TOL,
            "pass": (m_max / abs(m0)) <= STAB_MOMENTUM_TOL,
        },
    }

    out = {
        "task_key": "theme-siteadapt-1231-1944-01",
        "scenario": "infra-for:suboff",
        "serves": (
            "pending-card - SUBOFF main-anchor C_T vs experiment deviation: "
            "D3Q19 MRT mixed-precision numerical-safety error bound for the "
            "T16 production fast path (accuracy pre-condition)"
        ),
        "config": {
            "lattice": "D3Q19",
            "grid": f"{L}x{L}x{L}",
            "tau": TAU,
            "seed": SEED,
            "n_steps": N_STEPS,
            "gemm_dtype": "bfloat16",
            "state_dtype": "float32",
            "reference": "collide_mrt_gemm (float64)",
        },
        "pre_registered_bounds": {
            "bf16_recon_bound": BF16_RECON_BOUND,
            "stability_energy_tol": STAB_ENERGY_TOL,
            "stability_momentum_tol": STAB_MOMENTUM_TOL,
            "note": (
                "first-principles bf16 (8-bit mantissa, eps=2**-8) bound for the "
                "19-term reconstruction GEMM; stability tolerances are a 5% "
                "mixed-precision noise margin. Not tuned to measured values."
            ),
        },
        "measured": {
            "single_step_rel_linf": rel_linf,
            "single_step_per_elem": per_elem,
            "stability_energy_max_ratio": e_max / e0,
            "stability_energy_min_ratio": e_min / e0,
            "stability_momentum_max_ratio": m_max / abs(m0),
            "trajectory_divergence_max_rel_linf": div_max,
        },
        "gates": gates,
        "all_gates_pass": all(g["pass"] for g in gates.values()),
        "diagnostic_note": (
            "The 200-step run is a collision-only fixed-point iteration (no "
            "streaming), a near-neutral spectral probe. The trajectory "
            "divergence from the FP64 reference is a diagnostic, not a gate: "
            "the mixed arm stays finite and energy/momentum-bounded, but "
            "accumulates bf16 noise in this regime. A production (streaming) "
            "accuracy validation is still required before enabling the mixed "
            "MRT fast path."
        ),
    }

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out["measured"], indent=2))
    print("all_gates_pass:", out["all_gates_pass"])


if __name__ == "__main__":
    main()
