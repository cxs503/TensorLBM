"""T03-followup (theme-siteadapt-0102-1641-82): scientific error bound and overflow
behavior for the FP16 equilibrium-GEMM BGK collision against the FP64 reference.

``collide_bgk_gemm_mixed`` (FP32 state/moments + low-precision equilibrium GEMM) accepts
``gemm_dtype in (bfloat16, float16)``.  The BF16 route already carries a fail-closed
scientific bound (``tests/test_theme-siteadapt-0101-2237-42_bf16_gemm_collision_bound.py``,
BOUND=2.0e-2).  The FP16 route was a public API surface with zero test coverage.  This test
closes that gap with three fail-closed checks, all on the CPU in seconds:

1. **Error bound** (safe regime): D3Q19, tau in {0.6, 0.8, 1.0, 1.5}, 40 seeded
   near-equilibrium populations (0.02 std, same convention as the BF16 bound test).
   ``rel_err = max|f_fp16 - f_fp64ref| / max|f_fp64ref|`` must be <= BOUND for every
   (tau, population) pair.  FP16 has a 10-bit mantissa (vs 7 for BF16), so the measured
   worst case is ~1.6e-3, an order of magnitude tighter than BF16's ~1.3e-2.  BOUND is the
   measured worst case (1.593873e-3) with a 1.5x safety margin, rounded to the clean value
   2.5e-3.  The bound is tight, not loose (a vacuous-bound guard requires the measured worst
   to exceed 0.5*BOUND).

2. **Overflow behavior** (hazard pin): FP16's largest finite value is 65504.  Populations
   scaled past that boundary silently produce ``inf`` in the FP16 GEMM, and the conservative
   moment-restoration correction does NOT restore finiteness (the correction is itself
   evaluated in FP16 and overflows too).  This test pins the measured behavior so the hazard
   is visible and fail-closed: at amplitude <= 1e4 the route is finite and within BOUND; at
   amplitude >= 6.5e4 the route produces ``inf`` and the conservative correction leaves
   ``inf`` in place.  If a future change clamps or otherwise controls the overflow, this test
   fails and must be updated deliberately.

3. **Conservation** (safe regime): the conservative FP16 route conserves mass and momentum to
   a fail-closed atol over 100 steps (measured per-step drift 3.576e-7, same order as the
   BF16 route's 5e-7 convention).

Scenario: infra-for:suboff
Serves: pending-card -- SUBOFF main-anchor C_T relative-to-experiment deviation (numerical
        reliability of the mixed-precision GEMM collision path: if the FP16 route were
        mis-selected as a production backend, the uncontrolled overflow and the missing
        error bound would directly corrupt C_T readings).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tensorlbm.gemm_collision import (
    _matrices,
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
    collide_bgk_gemm_mixed_conservative,
)

LATTICE = "D3Q19"
Q, D = 19, 3
TAUS = (0.6, 0.8, 1.0, 1.5)
N_TRIALS = 40
SEED = 20270102
PERTURB_STD = 0.02
GRID = 8

# Fixed scientific bound: measured worst case 1.593873e-3 * 1.5 = 2.390810e-3 -> clean 2.5e-3.
BOUND = 2.5e-3

# Conservative-route conservation bounds (safe regime), 100 steps.
CONSERVATION_STEPS = 100
CONSERVATION_STEP_ATOL = 1e-6
CONSERVATION_FINAL_ATOL = 1e-5

# Overflow-hazard amplitudes.  FP16 max finite = 65504.
SAFE_AMPS = (1e3, 1e4)
OVERFLOW_AMPS = (6.5e4, 1e5)
FP16_MAX = float(torch.finfo(torch.float16).max)


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def _populations() -> list[torch.Tensor]:
    """Seeded near-equilibrium D3Q19 populations (FP32 state), 0.02 std perturbation."""
    _, a = _matrices(LATTICE, "cpu", torch.float32)
    w = a[:, 0].reshape(Q, *([1] * D))
    torch.manual_seed(SEED)
    pops = []
    for _ in range(N_TRIALS):
        f = w * (1.0 + PERTURB_STD * torch.randn(Q, *([GRID] * D), dtype=torch.float32))
        pops.append(f.clamp_min(1e-4))
    return pops


def _scaled_population(amp: float, seed: int = 1) -> torch.Tensor:
    """Seeded near-equilibrium D3Q19 population scaled by ``amp`` (FP32 state)."""
    _, a = _matrices(LATTICE, "cpu", torch.float32)
    w = a[:, 0].reshape(Q, *([1] * D))
    torch.manual_seed(seed)
    f = w * (1.0 + PERTURB_STD * torch.randn(Q, *([GRID] * D), dtype=torch.float32))
    return f.clamp_min(1e-4) * amp


def _check_fp16_gemm_collision_bound() -> dict:
    pops = _populations()
    per_tau: dict[str, float] = {}
    overall = 0.0
    for tau in TAUS:
        worst = 0.0
        for f in pops:
            ref = collide_bgk_gemm(f.double(), tau, lattice=LATTICE)  # FP64 reference
            got = collide_bgk_gemm_mixed(f, tau, lattice=LATTICE, gemm_dtype=torch.float16)
            assert got.dtype == torch.float32
            assert torch.isfinite(got).all(), f"tau={tau}: FP16 GEMM collision produced non-finite"
            rel = _relative_max_error(got.double(), ref)
            worst = max(worst, rel)
        per_tau[str(tau)] = worst
        overall = max(overall, worst)
        # fail-closed per tau
        assert worst <= BOUND, (
            f"tau={tau}: FP16 GEMM collision rel err {worst:.3e} exceeds bound {BOUND:.3e}"
        )
    assert overall <= BOUND, (
        f"overall FP16 GEMM collision rel err {overall:.3e} exceeds bound {BOUND:.3e}"
    )
    # The bound must be meaningful: the measured worst case must actually exercise it
    # (i.e. be a non-trivial fraction of the bound), otherwise the bound is vacuous.
    assert overall > 0.5 * BOUND, (
        f"measured worst {overall:.3e} is < 0.5*BOUND; bound is vacuous, tighten it"
    )
    return {
        "task_key": "theme-siteadapt-0102-1641-82",
        "lattice": LATTICE,
        "taus": list(TAUS),
        "n_trials": N_TRIALS,
        "seed": SEED,
        "perturb_std": PERTURB_STD,
        "grid": GRID,
        "bound": BOUND,
        "per_tau_worst_rel_err": per_tau,
        "overall_worst_rel_err": overall,
        "verdict": "PASS",
    }


def _check_fp16_overflow_behavior() -> dict:
    """Pin the measured FP16 overflow behavior (hazard is visible and fail-closed)."""
    rows = []
    for amp in SAFE_AMPS:
        f = _scaled_population(amp)
        tau = 0.8
        ref = collide_bgk_gemm(f.double(), tau, lattice=LATTICE)
        got = collide_bgk_gemm_mixed(f, tau, lattice=LATTICE, gemm_dtype=torch.float16)
        n_inf = int((~torch.isfinite(got)).sum())
        assert n_inf == 0, f"amp={amp}: expected finite FP16 route, got {n_inf} non-finite"
        rel = _relative_max_error(got.double(), ref)
        assert rel <= BOUND, f"amp={amp}: rel err {rel:.3e} exceeds bound {BOUND:.3e}"
        rows.append(
            {
                "amp": amp,
                "regime": "safe",
                "fp16_nonfinite": n_inf,
                "rel_err": rel,
            }
        )
    for amp in OVERFLOW_AMPS:
        f = _scaled_population(amp)
        tau = 0.8
        got = collide_bgk_gemm_mixed(f, tau, lattice=LATTICE, gemm_dtype=torch.float16)
        n_inf = int((~torch.isfinite(got)).sum())
        cons = collide_bgk_gemm_mixed_conservative(f, tau, lattice=LATTICE, gemm_dtype=torch.float16)
        n_inf_cons = int((~torch.isfinite(cons)).sum())
        # Pin the hazard: the FP16 route silently overflows and the conservative correction
        # does NOT restore finiteness (the correction is itself evaluated in FP16).
        assert n_inf > 0, (
            f"amp={amp}: expected FP16 overflow (inf present), got finite; "
            "overflow behavior changed, update this test deliberately"
        )
        assert n_inf_cons > 0, (
            f"amp={amp}: expected conservative correction to leave inf in place, got finite; "
            "overflow is now controlled, update this test deliberately"
        )
        rows.append(
            {
                "amp": amp,
                "regime": "overflow",
                "fp16_nonfinite": n_inf,
                "conservative_nonfinite": n_inf_cons,
                "rel_err": None,
            }
        )
    return {
        "task_key": "theme-siteadapt-0102-1641-82",
        "fp16_max_finite": FP16_MAX,
        "rows": rows,
        "hazard": (
            "FP16 route silently produces inf when population amplitude exceeds the FP16 "
            "finite range; the conservative moment-restoration correction does not restore "
            "finiteness because it is itself evaluated in FP16."
        ),
        "verdict": "PASS",
    }


def _check_fp16_conservative_conservation() -> dict:
    p, a = _matrices(LATTICE, "cpu", torch.float32)
    torch.manual_seed(5)
    f = a[:, 0].reshape(Q, *([1] * D)) * (1 + 0.02 * torch.rand(Q, *([GRID] * D)))
    initial = p @ f.reshape(Q, -1)
    max_step = 0.0
    for _ in range(CONSERVATION_STEPS):
        before = p @ f.reshape(Q, -1)
        f = collide_bgk_gemm_mixed_conservative(f, 0.8, lattice=LATTICE, gemm_dtype=torch.float16)
        max_step = max(max_step, float((p @ f.reshape(Q, -1) - before).abs().max()))
    final = float((p @ f.reshape(Q, -1) - initial).abs().max())
    assert torch.isfinite(f).all(), "conservative FP16 route produced non-finite state"
    assert max_step <= CONSERVATION_STEP_ATOL, (
        f"per-step moment drift {max_step:.3e} exceeds {CONSERVATION_STEP_ATOL:.3e}"
    )
    assert final <= CONSERVATION_FINAL_ATOL, (
        f"final moment drift {final:.3e} exceeds {CONSERVATION_FINAL_ATOL:.3e}"
    )
    return {
        "task_key": "theme-siteadapt-0102-1641-82",
        "steps": CONSERVATION_STEPS,
        "max_per_step_moment_drift": max_step,
        "final_moment_drift": final,
        "step_atol": CONSERVATION_STEP_ATOL,
        "final_atol": CONSERVATION_FINAL_ATOL,
        "finite": True,
        "verdict": "PASS",
    }


def test_fp16_gemm_collision_bound_fail_closed() -> None:
    _check_fp16_gemm_collision_bound()


def test_fp16_overflow_behavior_documented() -> None:
    _check_fp16_overflow_behavior()


def test_fp16_conservative_conservation() -> None:
    _check_fp16_conservative_conservation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a fresh receipt to this path.")
    args = parser.parse_args()
    receipt = {
        "error_bound": _check_fp16_gemm_collision_bound(),
        "overflow_behavior": _check_fp16_overflow_behavior(),
        "conservation": _check_fp16_conservative_conservation(),
    }
    text = json.dumps(receipt, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print("PASS", text)
