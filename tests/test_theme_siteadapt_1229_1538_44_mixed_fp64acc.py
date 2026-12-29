"""theme_siteadapt_1229_1538_44: bf16-forward / fp64-accumulate BGK collision
error-bound and long-term stability tests (container-runnable).

Asserts the predeclared bounds from the companion benchmark:

  * single-step max relative error of every bf16-forward collision variant
    against the fp64 reference is <= 1e-2 on small D3Q19 / D3Q27 grids;
  * the fp64-accumulate variant is never worse than the fp32-accumulate one
    (the accumulation precision is not the error bottleneck);
  * the conservation-corrected bf16-forward variant is stable over 200
    periodic TGV steps: mass drift <= 1e-6, error vs the fp64 reference
    <= 1e-2, all populations finite, kinetic energy decays;
  * the plain (uncorrected) bf16-forward variant is *not* within the 1e-2
    accuracy bound over 200 steps (its mass grows), which is the documented
    reason the conservation correction is required for long runs.
"""

from __future__ import annotations

import pytest
import torch

from benchmarks.theme_siteadapt_1229_1538_44_mixed_fp64acc import (
    collide_bgk_gemm_mixed_conservative_fp64acc,
    collide_bgk_gemm_mixed_fp32acc,
    collide_bgk_gemm_mixed_fp64acc,
    run_long_term_tgv,
    single_step_error_scan,
)

_SINGLE_STEP_BOUND = 1e-2
_CONSERVATIVE_MASS_DRIFT_BOUND = 1e-6
_CONSERVATIVE_ERR_VS_REF_BOUND = 1e-2
_PLAIN_MASS_DRIFT_EXCEEDS = 1e-2


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_single_step_error_bound(lattice: str) -> None:
    """Every bf16-forward variant is within 1e-2 of the fp64 reference."""
    errs = single_step_error_scan(lattice, (4, 4, 4), 0.8, seed=7)
    for name, err in errs.items():
        assert err <= _SINGLE_STEP_BOUND, f"{lattice} {name}: {err} > {_SINGLE_STEP_BOUND}"


def test_fp64_accumulate_not_worse_than_fp32() -> None:
    """fp64 accumulation is never worse than fp32 accumulation."""
    for lattice in ("D3Q19", "D3Q27"):
        errs = single_step_error_scan(lattice, (4, 4, 4), 0.8, seed=7)
        assert errs["fp64acc"] <= errs["fp32acc"] * (1 + 1e-12)


def test_conservative_variant_is_stable_over_200_steps() -> None:
    """Conservation-corrected bf16-forward collision stays stable and accurate."""
    lt = run_long_term_tgv("D3Q19", (8, 8, 8), 0.8, 0.05, 200, seed=7)
    cons = lt["conservative_fp64acc"]
    assert cons["finite"]
    assert cons["mass_drift"] <= _CONSERVATIVE_MASS_DRIFT_BOUND
    assert cons["err_vs_ref"] <= _CONSERVATIVE_ERR_VS_REF_BOUND
    assert cons["energy_decayed"]


def test_plain_variant_mass_drift_exceeds_accuracy_bound() -> None:
    """The uncorrected bf16-forward collision is not accurate over 200 steps.

    This is the documented instability: the bf16-quantised equilibrium does
    not conserve mass, so the plain variant's mass grows ~0.25%/step and
    exceeds the 1e-2 accuracy bound by step 200.  The conservation correction
    (tested above) is therefore required for long runs.
    """
    lt = run_long_term_tgv("D3Q19", (8, 8, 8), 0.8, 0.05, 200, seed=7)
    plain = lt["plain_fp64acc"]
    assert plain["finite"]  # no blow-up to infinity
    assert plain["mass_drift"] > _PLAIN_MASS_DRIFT_EXCEEDS


def test_input_validation_rejects_bad_dtype() -> None:
    """The new variants reject non-FP32 state and non-BF16/FP16 operands."""
    f = torch.randn(19, 4, 4, 4, dtype=torch.float64)
    with pytest.raises(ValueError):
        collide_bgk_gemm_mixed_fp64acc(f, 0.8, lattice="D3Q19")
    with pytest.raises(ValueError):
        collide_bgk_gemm_mixed_fp32acc(f, 0.8, lattice="D3Q19")
    with pytest.raises(ValueError):
        collide_bgk_gemm_mixed_conservative_fp64acc(f, 0.8, lattice="D3Q19")
