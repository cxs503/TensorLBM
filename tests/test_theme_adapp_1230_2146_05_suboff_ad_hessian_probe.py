"""Tests for the SUBOFF differentiable drag Hessian probe (AD_APP theme task).

Covered:

* the derived-quantity helpers (spectrum, tangent spectrum, quadratic vertex, Richardson
  combination, descent direction) on matrices with known eigenvalues;
* the reverse-over-reverse (HVP) Hessian against a central difference of the same AD gradient
  in FP64 on a micro rollout (``L = 6``, ``n_steps = 4``) with the predeclared tolerances of the
  probe (relative ``<= 1e-3`` for ``|H_ij| >= 1e-2``, absolute ``<= 1e-5`` below);
* the gate logic of ``evaluate`` (symmetric/asymmetric Hessian, quadratic-model residual).

The micro test is a derivative check of the discrete objective, not a drag prediction.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

_TOOL = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py"
)
_spec = importlib.util.spec_from_file_location("suboff_ad_hessian_probe", _TOOL)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


# --------------------------------------------------------------------------- #
# helper tests (no rollout)
# --------------------------------------------------------------------------- #
def test_spectrum_known_matrix():
    hess = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    spec = H.spectrum(hess)
    expected = sorted(
        [float(v) for v in torch.linalg.eigvalsh(hess)], reverse=True
    )
    assert spec["eigenvalues"] == pytest.approx(expected, rel=1e-12)
    assert spec["lambda_max"] == pytest.approx(expected[0], rel=1e-12)
    assert spec["lambda_min"] == pytest.approx(expected[1], rel=1e-12)
    assert spec["reconstruction_rel_fro"] <= 1e-12
    assert spec["symmetry_rel"] <= 1e-12
    # eigenvectors are orthonormal
    vec = torch.tensor(spec["eigenvectors"], dtype=torch.float64)
    assert float((vec @ vec.T - torch.eye(2, dtype=torch.float64)).abs().max()) <= 1e-12


def test_spectrum_detects_asymmetry():
    hess = torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=torch.float64)
    spec = H.spectrum(hess)
    # max |H - H^T| = 2, max |H| = 2
    assert spec["symmetry_rel"] == pytest.approx(1.0, rel=1e-12)


def test_spectrum_condition_number():
    hess = torch.diag(torch.tensor([100.0, 1.0], dtype=torch.float64))
    spec = H.spectrum(hess)
    assert spec["condition_number"] == pytest.approx(100.0, rel=1e-12)


def test_tangent_spectrum_projects_out_the_normal():
    hess = torch.tensor(
        [[10.0, 0.0, 0.0], [0.0, 4.0, 1.0], [0.0, 1.0, 2.0]], dtype=torch.float64
    )
    vol_grad = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    tan = H.tangent_spectrum(hess, vol_grad)
    # the null direction is the volume normal, the tangent block is the 2x2 lower block
    assert tan["null_direction"][0] == pytest.approx(1.0, abs=1e-12)
    assert tan["tangent_eigenvalues"] == pytest.approx(
        sorted([float(v) for v in torch.linalg.eigvalsh(hess[1:, 1:])], reverse=True),
        rel=1e-10,
    )
    assert tan["diagonal_curvature_ratio"] == pytest.approx(5.0, rel=1e-12)
    assert tan["projector_trace"] == pytest.approx(2.0, rel=1e-12)
    assert len(tan["largest_tangent_eigenvector"]) == 3


def test_tangent_spectrum_rejects_zero_normal():
    hess = torch.eye(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        H.tangent_spectrum(hess, torch.zeros(3, dtype=torch.float64))


def test_quadratic_model_and_vertex():
    grad = torch.tensor([-4.0, 0.0], dtype=torch.float64)
    hess = torch.tensor([[2.0, 0.0], [0.0, 8.0]], dtype=torch.float64)
    direction = H.descent_direction([-4.0, 0.0])
    assert direction.tolist() == pytest.approx([1.0, 0.0])
    alpha = H.quadratic_vertex(grad, hess, direction)
    # J(t) = J0 - 4 t + 0.5 * 2 * t^2 -> vertex at t = 2
    assert alpha == pytest.approx(2.0, rel=1e-12)
    model = H.model_values(10.0, grad, hess, direction, alpha)
    assert model["linear"] == pytest.approx(10.0 - 8.0, rel=1e-12)
    assert model["quadratic"] == pytest.approx(10.0 - 8.0 + 4.0, rel=1e-12)


def test_descent_direction_rejects_zero_gradient():
    with pytest.raises(ValueError):
        H.descent_direction([0.0, 0.0])


def test_richardson_combines_two_central_differences():
    # For a quadratic the second derivative is exact at any step, so the combination keeps it.
    coarse = torch.tensor([[2.0]], dtype=torch.float64)
    fine = torch.tensor([[2.0]], dtype=torch.float64)
    assert H.richardson(fine, coarse).item() == pytest.approx(2.0, rel=1e-12)
    # A pure O(h^2) error term cancels: fine = exact + e, coarse = exact + 4e
    assert H.richardson(torch.tensor([[1.1]]), torch.tensor([[1.4]])).item() == pytest.approx(
        1.0, rel=1e-12
    )


def test_rel_or_abs_threshold():
    value, ok = H._rel_or_abs(1.0, 1.0 + 5e-4)
    assert ok and value == pytest.approx(5e-4, rel=1e-3)
    value, ok = H._rel_or_abs(1.0, 1.0 + 5e-3)
    assert not ok
    value, ok = H._rel_or_abs(1e-6, 0.0)
    assert ok and value == pytest.approx(1e-6)
    value, ok = H._rel_or_abs(1e-3, 0.0)
    assert not ok


# --------------------------------------------------------------------------- #
# micro derivative check (real rollout, FP64 state)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def micro_hessian():
    cfg = H.case_config(6, 4, "float64")
    j0, grad, hess = H.grad_and_hessian(cfg, 4)
    fd = H.fd_hessian(cfg, 4, 1e-4)
    return j0, grad, hess, fd


def test_micro_hvp_is_symmetric(micro_hessian):
    _, _, hess, _ = micro_hessian
    scale = float(hess.abs().max())
    assert float((hess - hess.T).abs().max()) <= 1e-6 * scale


def test_micro_hvp_matches_gradient_finite_difference(micro_hessian):
    _, _, hess, fd = micro_hessian
    for i in range(4):
        for j in range(4):
            reference = float(fd[i, j])
            value, ok = H._rel_or_abs(float(hess[i, j]), reference)
            assert ok, f"entry ({i},{j}): hvp={float(hess[i, j])} fd={reference} err={value}"


def test_micro_hvp_has_expected_structure(micro_hessian):
    j0, grad, hess, _ = micro_hessian
    assert math.isfinite(j0) and j0 != 0.0
    assert float(torch.linalg.norm(grad)) > 0.0
    # the radius-type parameters carry curvature, the bow-length parameter is nearly flat
    assert abs(float(hess[0, 0])) > 10.0 * abs(float(hess[2, 2]))
    spec = H.spectrum(hess)
    assert spec["reconstruction_rel_fro"] <= 1e-12
    assert spec["condition_number"] > 10.0


def test_micro_hvp_is_dtype_stable(micro_hessian):
    _, _, hess, _ = micro_hessian
    cfg32 = H.case_config(6, 4, "float32")
    _, _, hess32 = H.grad_and_hessian(cfg32, 4)
    scale = max(float(hess.abs().max()), 1.0)
    assert float((hess32 - hess).abs().max()) <= 1e-3 * scale


# --------------------------------------------------------------------------- #
# gate logic
# --------------------------------------------------------------------------- #
def _payload(hessian: list[list[float]], j0: float = 10.0) -> dict:
    return {
        "cases": {
            "toy": {
                "L": 6,
                "n_steps": 2,
                "J0": j0,
                "grad": [-1.0, -1.0],
                "hessian_hvp": hessian,
            }
        }
    }


def test_evaluate_rejects_asymmetric_hessian():
    verdict = H.evaluate(_payload([[1.0, 2.0], [0.0, 1.0]]))
    by_id = {c["id"]: c for c in verdict["checks"]}
    assert by_id["toy:symmetry"]["passed"] is False
    assert by_id["toy:symmetry"]["kind"] == "predeclared"
    assert verdict["summary"]["predeclared_failed"] == ["toy:symmetry"]


def test_evaluate_accepts_symmetric_hessian():
    verdict = H.evaluate(_payload([[4.0, 1.0], [1.0, 4.0]]))
    by_id = {c["id"]: c for c in verdict["checks"]}
    assert by_id["toy:symmetry"]["passed"] is True
    assert by_id["toy:eig_reconstruction"]["passed"] is True
    out = verdict["cases"]["toy"]
    assert out["spectrum"]["eigenvalues"] == pytest.approx([5.0, 3.0], rel=1e-10)


def test_evaluate_flags_quadratic_residual_at_vertex():
    hessian = [[4.0, 0.0], [0.0, 4.0]]
    payload = _payload(hessian)
    case = payload["cases"]["toy"]
    case["grad"] = [-4.0, 0.0]
    # g = (-4, 0), d = (1, 0), d^T H d = 4 -> alpha* = 1, quadratic J = 10 - 2 = 8
    direction = [1.0, 0.0]
    good = {
        "direction": direction,
        "alpha_star": 1.0,
        "rows": [
            {
                "multiple": 1.0,
                "alpha": 1.0,
                "J_measured": 8.0,
                "J_linear_model": 6.0,
                "J_quadratic_model": 8.0,
                "measured_drop": -2.0,
                "linear_drop": -4.0,
                "quadratic_drop": -2.0,
            }
        ],
    }
    case["descent"] = good
    verdict = H.evaluate(payload)
    by_id = {c["id"]: c for c in verdict["checks"]}
    assert by_id["toy:quadratic_residual_at_vertex"]["passed"] is True

    bad = dict(good)
    bad["rows"] = [dict(good["rows"][0], J_measured=6.0, measured_drop=-4.0)]
    payload["cases"]["toy"]["descent"] = bad
    verdict = H.evaluate(payload)
    by_id = {c["id"]: c for c in verdict["checks"]}
    assert by_id["toy:quadratic_residual_at_vertex"]["passed"] is False


def test_markdown_report_smoke():
    verdict = H.evaluate(_payload([[4.0, 1.0], [1.0, 4.0]]))
    text = H.markdown_report(verdict, _payload([[4.0, 1.0], [1.0, 4.0]]))
    assert "# SUBOFF differentiable drag objective" in text
    assert "toy:symmetry" in text
    assert "Scope and limitations" in text
