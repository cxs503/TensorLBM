"""T03 BF16 GEMM operator equivalence test (D3Q19 collision shape).

Hardcoded error bounds (principled, not fitted to a desired outcome):

* bf16 has an 8-bit significanda (7 stored + 1 implicit), so one rounding
  costs at most 2**-9 relative.  Arm A (bf16 operands, fp64 accumulation)
  carries only the two operand roundings: worst case ~2*2**-9 ~ 3.9e-3,
  typically less by cancellation.  Bound B1 = 1e-2.
* Arm B (bf16 operands, bf16 accumulation) adds up to K=19 accumulation
  roundings on top: worst case ~(2+19)*2**-9 ~ 4.3e-2.  Bound B2 = 5e-2.
* B1 < B2 by construction (fp64 accumulation is strictly less lossy).

All checks run on the container CPU; no remote dependency.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

_BENCH = Path(__file__).resolve().parent.parent / "benchmarks" / (
    "theme_siteadapt_1230_0141_74_bf16_gemm_equiv.py"
)

# Hardcoded bounds (see module docstring for the derivation).
B1_BF16_FP64ACC = 1.0e-2
B2_BF16_BF16ACC = 5.0e-2


def _load_bench():
    spec = importlib.util.spec_from_file_location(
        "t03_bf16_gemm_equiv_bench", _BENCH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bench():
    return _load_bench()


def test_bounds_are_ordered() -> None:
    assert B1_BF16_FP64ACC < B2_BF16_BF16ACC


@pytest.mark.parametrize("n", [1024, 4096])
def test_bf16_fp64acc_within_bound(bench, n: int) -> None:
    rep = bench.equivalence_report(n=n)
    assert rep["rel_inf_bf16_fp64acc"] <= B1_BF16_FP64ACC, rep


@pytest.mark.parametrize("n", [1024, 4096])
def test_bf16_bf16acc_within_bound(bench, n: int) -> None:
    rep = bench.equivalence_report(n=n)
    assert rep["rel_inf_bf16_bf16acc"] <= B2_BF16_BF16ACC, rep


def test_fp64_reference_is_exact_self_consistent(bench) -> None:
    """The fp64 reference must reproduce itself to machine precision."""
    m = bench.build_collision_matrix()
    f = bench.build_population(512)
    r1 = bench.gemm_fp64(m, f)
    r2 = bench.gemm_fp64(m, f)
    assert torch.equal(r1, r2)
    assert bench.rel_inf_error(r1, r2) == 0.0


def test_arm_a_strictly_better_regime_than_b(bench) -> None:
    """Arm A must sit in the input-rounding regime, well below B2.

    If arm A ever approached B2, the fp64-accumulation assumption would be
    broken (e.g. a silent bf16 accumulation path), so gate it at B2/2.
    """
    rep = bench.equivalence_report(n=2048)
    assert rep["rel_inf_bf16_fp64acc"] <= B2_BF16_BF16ACC / 2.0, rep


def test_micro_timing_table_shape_and_finiteness(bench) -> None:
    rows = bench.micro_timing()
    ns = {r["n"] for r in rows}
    precs = {r["precision"] for r in rows}
    assert len(ns) >= 3
    assert len(precs) >= 2
    for r in rows:
        assert r["mean_s"] > 0.0
        assert r["gflops"] == r["gflops"]  # not NaN
        assert r["gflops"] > 0.0


def test_bf16_rounding_is_the_dominant_effect(bench) -> None:
    """Sanity: rounding an fp64 tensor to bf16 and back must cost ~2**-9.

    Guards the bound derivation: if the runner's bf16 conversion were
    something else (e.g. fp16), the measured equivalence errors would not
    match the hardcoded bounds and the tests above would catch it.
    """
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(1000, generator=g, dtype=torch.float64)
    xb = x.to(torch.bfloat16).to(torch.float64)
    err = bench.rel_inf_error(xb, x)
    assert 2.0**-10 < err < 2.0**-7
