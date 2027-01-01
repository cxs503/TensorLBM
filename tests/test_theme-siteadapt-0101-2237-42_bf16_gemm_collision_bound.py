"""T03 (theme-siteadapt-0101-2237-42): scientific error bound for the bf16 equilibrium-GEMM
BGK collision against the fp64 reference.

``collide_bgk_gemm_mixed`` (fp32 state/moments + bf16 equilibrium GEMM) is the optional
low-precision collision backend of the SUBOFF production fast path
(``collide_bgk_backend(backend="mixed")``).  The pre-existing
``tests/test_common_mixed_gemm.py`` only carries an *exploratory* sanity bound
(``< 0.01``, explicitly "not a scientific acceptance threshold").  This test fixes a
reproducible, fail-closed scientific bound:

    rel_err = max|f_mixed - f_ref| / max|f_ref|   <=  BOUND

measured over tau in {0.6, 0.8, 1.0, 1.5} and 40 seeded near-equilibrium D3Q19 populations
(0.02 std, matching the repo's mixed-precision test convention).  The bound is the measured
worst case (1.282e-2) with a 1.5x safety margin, rounded to the clean value 2.0e-2.  bf16 has
an 8-bit mantissa (~4e-3 per-element relative precision), so a ~1e-2 collision-level bound is the
expected magnitude; the bound is tight, not loose.

Fail-closed: if any (tau, population) pair exceeds BOUND the test fails.  The measured per-tau
worst cases are also written to an evidence JSON for audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_collision import (
    _matrices,
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
)

LATTICE = "D3Q19"
Q, D = 19, 3
TAUS = (0.6, 0.8, 1.0, 1.5)
N_TRIALS = 40
SEED = 20270101
PERTURB_STD = 0.02
GRID = 8

# Fixed scientific bound: measured worst case 1.282e-2 * 1.5 = 1.923e-2 -> clean 2.0e-2.
BOUND = 2.0e-2

EVIDENCE_PATH = Path(__file__).with_name(
    "theme-siteadapt-0101-2237-42_bf16_gemm_collision_bound_evidence.json"
)


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def _populations() -> list[torch.Tensor]:
    """Seeded near-equilibrium D3Q19 populations (fp32 state), 0.02 std perturbation."""
    _, a = _matrices(LATTICE, "cpu", torch.float32)
    w = a[:, 0].reshape(Q, *([1] * D))
    torch.manual_seed(SEED)
    pops = []
    for _ in range(N_TRIALS):
        f = w * (1.0 + PERTURB_STD * torch.randn(Q, *([GRID] * D), dtype=torch.float32))
        pops.append(f.clamp_min(1e-4))
    return pops


def test_bf16_gemm_collision_bound_fail_closed() -> None:
    pops = _populations()
    per_tau: dict[str, float] = {}
    overall = 0.0
    for tau in TAUS:
        worst = 0.0
        for f in pops:
            ref = collide_bgk_gemm(f.double(), tau, lattice=LATTICE)  # fp64 reference
            got = collide_bgk_gemm_mixed(
                f, tau, lattice=LATTICE, gemm_dtype=torch.bfloat16
            )
            assert got.dtype == torch.float32
            assert torch.isfinite(got).all()
            rel = _relative_max_error(got.double(), ref)
            worst = max(worst, rel)
        per_tau[str(tau)] = worst
        overall = max(overall, worst)
        # fail-closed per tau
        assert worst <= BOUND, (
            f"tau={tau}: bf16 GEMM collision rel err {worst:.3e} exceeds bound {BOUND:.3e}"
        )
    assert overall <= BOUND, (
        f"overall bf16 GEMM collision rel err {overall:.3e} exceeds bound {BOUND:.3e}"
    )
    # The bound must be meaningful: the measured worst case must actually exercise it
    # (i.e. be a non-trivial fraction of the bound), otherwise the bound is vacuous.
    assert overall > 0.5 * BOUND, (
        f"measured worst {overall:.3e} is < 0.5*BOUND; bound is vacuous, tighten it"
    )
    EVIDENCE_PATH.write_text(
        json.dumps(
            {
                "task_key": "theme-siteadapt-0101-2237-42",
                "lattice": LATTICE,
                "taus": list(TAUS),
                "n_trials": N_TRIALS,
                "seed": SEED,
                "perturb_std": PERTURB_STD,
                "grid": GRID,
                "bound": BOUND,
                "per_tau_worst_rel_err": per_tau,
                "overall_worst_rel_err": overall,
                "verdict": "PASS" if overall <= BOUND else "FAIL",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    test_bf16_gemm_collision_bound_fail_closed()
    print("PASS", EVIDENCE_PATH.read_text(encoding="utf-8"))
