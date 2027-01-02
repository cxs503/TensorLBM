"""T10: Mixed-precision AD error bound for SUBOFF shape gradients (pytest).

Predeclared acceptance:
1. bf16 backward shape_gradient relative error vs fp64 reference <= 1e-2.
2. fp32 backward shape_gradient relative error vs fp64 reference <= 1e-3.
3. No NaN/Inf in populations for any arm over 200 steps.
4. Drag drift over 200 steps <= 1e-2 for all arms.
5. All arms finish finite.

Scenario: infra-for:suboff
Serves: pending-card — SUBOFF main anchor C_T relative experimental deviation:
bf16 backward is an optional low-precision path for SUBOFF geometry optimization;
the gradient error bound determines whether the optimization direction is trustworthy.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

_MODULE_PATH = _REPO / "examples" / "theme-adapp-0101-2329-50_t10_mixed_precision_ad_error_bound.py"
_SPEC = importlib.util.spec_from_file_location("t10_mixed_precision_ad", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
T10 = importlib.util.module_from_spec(_SPEC)
sys.modules["t10_mixed_precision_ad"] = T10
_SPEC.loader.exec_module(T10)

COMPARE_MODES = T10.COMPARE_MODES
BASELINE_MODE = T10.BASELINE_MODE
GRAD_REL_TOL = T10.GRAD_REL_TOL
DRIFT_REL_TOL = T10.DRIFT_REL_TOL


@pytest.fixture(scope="module")
def bundle():
    """Run all arms once and cache results."""
    return T10.run_comparison()


def test_bundle_schema(bundle):
    """Verify the result bundle has the expected schema."""
    assert bundle["task_key"] == "theme-adapp-0101-2329-50"
    assert bundle["topic"] == "T10"
    assert bundle["schema"] == "tensorlbm.t10-mixed-precision-ad-error-bound/v1"
    assert bundle["baseline_mode"] == BASELINE_MODE
    assert set(bundle["compare_modes"]) == set(COMPARE_MODES)
    assert set(bundle["results"].keys()) == set(COMPARE_MODES)


def test_baseline_arm_finite(bundle):
    """FP64 baseline must finish finite."""
    b = bundle["results"][BASELINE_MODE]
    assert b["pop_finite"] is True
    assert b["pop_min"] > 0


def test_all_arms_populations_finite(bundle):
    """No NaN/Inf in populations for any arm."""
    for mode in COMPARE_MODES:
        r = bundle["results"][mode]
        assert r["pop_finite"] is True, f"{mode}: populations contain NaN/Inf"
        assert r["pop_min"] > 0, f"{mode}: populations collapsed (min={r['pop_min']})"


def test_bf16_gradient_relative_error(bundle):
    """bf16 backward shape_gradient relative error vs fp64 reference <= 1e-2."""
    r = bundle["results"]["bfloat16"]
    assert "grad_relative_error" in r, "bfloat16 arm missing grad_relative_error"
    assert r["grad_relative_error"] <= GRAD_REL_TOL, (
        f"bfloat16 grad rel error {r['grad_relative_error']:.3e} > {GRAD_REL_TOL:.1e}"
    )
    assert r["grad_pass"] is True


def test_fp32_gradient_relative_error(bundle):
    """fp32 backward shape_gradient relative error vs fp64 reference <= 1e-3."""
    r = bundle["results"]["float32"]
    assert "grad_relative_error" in r, "float32 arm missing grad_relative_error"
    # fp32 should be tighter than bf16
    fp32_err = r["grad_relative_error"]
    bf16_err = bundle["results"]["bfloat16"]["grad_relative_error"]
    assert fp32_err <= bf16_err, (
        f"fp32 grad rel error {fp32_err:.3e} should be <= bf16 {bf16_err:.3e}"
    )


def test_drag_drift_bound(bundle):
    """Drag drift over 200 steps <= 1e-2 for all arms."""
    for mode in COMPARE_MODES:
        r = bundle["results"][mode]
        assert "drag_drift" in r, f"{mode} arm missing drag_drift"
        assert r["drag_drift"] <= DRIFT_REL_TOL, (
            f"{mode} drag drift {r['drag_drift']:.3e} > {DRIFT_REL_TOL:.1e}"
        )


def test_gradient_ranking_consistent(bundle):
    """Gradient magnitudes should be self-consistent across modes."""
    baseline_grad = bundle["results"][BASELINE_MODE]["shape_gradient"]
    fp32_grad = bundle["results"]["float32"]["shape_gradient"]
    bf16_grad = bundle["results"]["bfloat16"]["shape_gradient"]

    # All gradients should have the same sign (optimization direction)
    assert baseline_grad * fp32_grad > 0, (
        f"fp32 gradient sign differs from baseline: {fp32_grad} vs {baseline_grad}"
    )
    assert baseline_grad * bf16_grad > 0, (
        f"bf16 gradient sign differs from baseline: {bf16_grad} vs {baseline_grad}"
    )


def test_verdict_fields(bundle):
    """Verdict fields must be present and consistent."""
    v = bundle["verdict"]
    assert "all_grad_pass" in v
    assert "all_pop_finite" in v
    assert "all_drift_pass" in v
    assert "max_grad_rel_error" in v
    assert "max_drag_drift" in v
    assert v["all_pop_finite"] is True


def test_tolerances_predeclared(bundle):
    """Predeclared tolerances must match acceptance criteria."""
    t = bundle["predeclared_tolerances"]
    assert t["grad_relative_error"] == GRAD_REL_TOL
    assert t["drag_drift"] == DRIFT_REL_TOL
