#!/usr/bin/env python3
"""Independent zero-shared re-verification of the merged m38078 T03 bf16
equilibrium-GEMM BGK collision error bound (BOUND = 2.0e-2) on current main.

Zero-shared: this script does NOT import or reuse the m38078 test module, its
population generator, its seed (20270101), its grid (8), or its trial count
(40).  It only calls the two *production* functions under test
(``collide_bgk_gemm`` fp64 reference and ``collide_bgk_gemm_mixed`` bf16 path),
which are the subject of verification, not the test harness.

It re-measures the same scientific quantity with independent inputs:

    rel_err = max|f_mixed - f_ref| / max|f_ref|

over three independent seed families, each with its own grid size, trial count,
and perturbation convention (Gaussian and uniform), and checks:

  1. bound:        every (seed, tau) worst case <= BOUND  (fail-closed)
  2. tightness:    the overall worst case > 0.5 * BOUND   (bound not vacuous)
  3. magnitude:    the overall worst case is O(1e-2), consistent with the
                   bf16 8-bit-mantissa (~4e-3 per-element) argument and with
                   the m38078 declared worst case 1.28e-2.

Emits a machine-readable verdict.json (PASS / FAIL / INCONCLUSIVE) with all raw
numbers.  Container CPU only; no remote, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from tensorlbm.gemm_collision import (
    _matrices,
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
)

LATTICE = "D3Q19"
Q, D = 19, 3
TAUS = (0.6, 0.8, 1.0, 1.5)
BOUND = 2.0e-2  # the m38078 fixed scientific bound under verification
M38078_DECLARED_WORST = 1.28e-2  # the m38078 headline number

# Independent seed families (deliberately different from m38078's 20270101),
# each with its own grid, trial count and perturbation convention.
ARMS = (
    {"name": "A_gauss_g6", "seed": 7, "grid": 6, "n": 25, "kind": "gauss", "std": 0.02},
    {"name": "B_gauss_g12", "seed": 12345, "grid": 12, "n": 30, "kind": "gauss", "std": 0.05},
    {"name": "C_uniform_g10", "seed": 999, "grid": 10, "n": 35, "kind": "uniform", "half": 0.03},
)


def _rel_max(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def _populations(arm: dict) -> list[torch.Tensor]:
    """Independent near-equilibrium D3Q19 populations (fp32 state)."""
    _, a = _matrices(LATTICE, "cpu", torch.float32)
    w = a[:, 0].reshape(Q, *([1] * D))
    g = torch.Generator().manual_seed(arm["seed"])
    pops = []
    for _ in range(arm["n"]):
        if arm["kind"] == "gauss":
            noise = torch.randn(Q, *([arm["grid"]] * D), generator=g, dtype=torch.float32)
            f = w * (1.0 + arm["std"] * noise)
        else:  # uniform in [-half, +half]
            u = torch.rand(Q, *([arm["grid"]] * D), generator=g, dtype=torch.float32)
            f = w * (1.0 + (2.0 * u - 1.0) * arm["half"])
        pops.append(f.clamp_min(1e-4))
    return pops


def _run_arm(arm: dict) -> dict:
    pops = _populations(arm)
    per_tau: dict[str, float] = {}
    worst = 0.0
    for tau in TAUS:
        w_tau = 0.0
        for f in pops:
            ref = collide_bgk_gemm(f.double(), tau, lattice=LATTICE)
            got = collide_bgk_gemm_mixed(f, tau, lattice=LATTICE, gemm_dtype=torch.bfloat16)
            assert got.dtype == torch.float32
            assert torch.isfinite(got).all()
            w_tau = max(w_tau, _rel_max(got.double(), ref))
        per_tau[str(tau)] = w_tau
        worst = max(worst, w_tau)
    return {
        "arm": arm["name"],
        "seed": arm["seed"],
        "grid": arm["grid"],
        "n_trials": arm["n"],
        "perturb": arm["kind"],
        "per_tau_worst_rel_err": per_tau,
        "arm_worst_rel_err": worst,
        "within_bound": worst <= BOUND,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/suboff_ad/m38130_bf16_verdict.json"),
        help="destination for the fresh verdict",
    )
    args = parser.parse_args()
    arms = [_run_arm(a) for a in ARMS]
    overall = max(a["arm_worst_rel_err"] for a in arms)
    all_within = all(a["within_bound"] for a in arms)
    tight = overall > 0.5 * BOUND
    # magnitude consistency: same order as the declared 1.28e-2 (within 3x)
    magnitude_ok = (overall / M38078_DECLARED_WORST) < 3.0 and (
        M38078_DECLARED_WORST / overall
    ) < 3.0

    if all_within and tight and magnitude_ok:
        verdict = "PASS"
    elif not all_within:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"

    out = {
        "task_key": "theme-siteadapt-0102-0311-84",
        "subject": "m38078 T03 bf16 equilibrium-GEMM BGK collision bound (PR#4791, 74c3fe22b)",
        "lattice": LATTICE,
        "taus": list(TAUS),
        "bound": BOUND,
        "m38078_declared_worst": M38078_DECLARED_WORST,
        "arms": arms,
        "overall_worst_rel_err": overall,
        "all_within_bound": all_within,
        "tightness_gt_half_bound": tight,
        "magnitude_consistent_3x": magnitude_ok,
        "verdict": verdict,
        "note": (
            "zero-shared: independent seeds/grids/trials/perturbations; "
            "only production collide_bgk_gemm / collide_bgk_gemm_mixed called"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
