"""Tests for the implicit WMLES wall-parameter AD probe."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.theme_adapp_1229_1732_31_implicit_wall_ad import (  # noqa: E402
    differentiable_solve_u_tau,
)
from tensorlbm.wall_model_les.laws import (  # noqa: E402
    law_u_plus,
    solve_u_tau,
    solve_u_tau_scalar,
)

LAWS = ("log", "spalding", "reichardt")
DTYPES = (torch.float64, torch.float32)
U = torch.tensor([0.03, 0.08, 0.15], dtype=torch.float64)
WEIGHTS = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
BASELINES = {
    "inactive_floor": {
        "y": 1.5,
        "nu": 1.0e-3,
        "nu_floor": 1.0e-4,
        "kappa": 0.41,
        "b": 5.2,
    },
    "active_floor": {
        "y": 1.5,
        "nu": 1.0e-4,
        "nu_floor": 2.0e-4,
        "kappa": 0.41,
        "b": 5.2,
    },
}
PARAMETERS = ("kappa", "b", "nu", "nu_floor")


def _legacy_solve_u_tau(u, y, nu, *, law, kappa, b, iterations=80):
    """Faithful copy of the pre-fix bracket used to reproduce the defect."""
    u = torch.as_tensor(u, dtype=torch.float64).abs()
    low = torch.sqrt(torch.clamp(u * nu / y, min=1.0e-24))
    high = 8.0 * low + 1.0e-12

    def residual(x):
        return x * law_u_plus(y * x / nu, law=law, kappa=kappa, b=b) - u

    for _ in range(40):
        need = residual(high) < 0.0
        if not bool(need.any()):
            break
        high = torch.where(need, high * 4.0, high)
    lo = low
    hi = high
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _forward(u, baseline, law):
    return differentiable_solve_u_tau(
        u,
        baseline["y"],
        baseline["nu"],
        nu_floor=baseline["nu_floor"],
        law=law,
        kappa=baseline["kappa"],
        b=baseline["b"],
    )


def _objective(u, baseline, law):
    return (_forward(u, baseline, law).square() * WEIGHTS).sum()


def _fd_reference(law, baseline, parameter):
    value = float(baseline[parameter])
    step = abs(value) * 1.0e-5

    def evaluate(candidate):
        changed = dict(baseline)
        changed[parameter] = candidate
        return float(_objective(U, changed, law))

    return (evaluate(value + step) - evaluate(value - step)) / (2.0 * step)


def _ad_gradient(law, baseline, parameter, dtype):
    tensors = {
        name: torch.tensor(value, dtype=dtype, requires_grad=True)
        for name, value in baseline.items()
    }
    u = U.to(dtype=dtype)
    out = differentiable_solve_u_tau(
        u,
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law=law,
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    loss = (out.square() * WEIGHTS.to(dtype=dtype)).sum()
    return float(torch.autograd.grad(loss, tensors[parameter])[0])


def _relative_error(actual, reference):
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("baseline_name", tuple(BASELINES))
def test_forward_is_bitwise_identical_to_production_solver(law, dtype, baseline_name):
    baseline = BASELINES[baseline_name]
    u = U.to(dtype=dtype)
    actual = _forward(u, baseline, law)
    nu_eff = max(baseline["nu"], baseline["nu_floor"])
    expected = solve_u_tau(
        u.to(dtype=torch.float64),
        baseline["y"],
        nu_eff,
        law=law,
        kappa=baseline["kappa"],
        b=baseline["b"],
    ).to(dtype=dtype)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "u_value,y,nu",
    [
        (0.03, 1.5, 1.0e-3),
        (0.08, 1.5, 1.0e-3),
        (0.15, 1.5, 1.0e-3),
        (1.0e-4, 0.5, 1.0e-4),
        (0.2, 2.0, 1.0e-5),
    ],
)
def test_fixed_log_solver_matches_independent_scalar_path(u_value, y, nu):
    vectorized = float(
        solve_u_tau(
            torch.tensor([u_value], dtype=torch.float64),
            y,
            nu,
            law="log",
            kappa=0.41,
            b=5.2,
        )[0]
    )
    scalar = solve_u_tau_scalar(u_value, y, nu, law="log", kappa=0.41, b=5.2)
    assert _relative_error(vectorized, scalar) <= 1.0e-12


def test_log_law_low_y_plus_bracket_regression():
    baseline = BASELINES["inactive_floor"]
    legacy = _legacy_solve_u_tau(
        U,
        baseline["y"],
        baseline["nu"],
        law="log",
        kappa=baseline["kappa"],
        b=baseline["b"],
    )
    fixed = solve_u_tau(
        U,
        baseline["y"],
        baseline["nu"],
        law="log",
        kappa=baseline["kappa"],
        b=baseline["b"],
    )
    viscous = torch.sqrt(U * baseline["nu"] / baseline["y"])

    # The old lower bracket was the viscous estimate.  In the first two cases
    # it is already above the root, so bisection collapsed onto that endpoint.
    assert torch.equal(legacy[:2], viscous[:2])
    legacy_residual = (
        legacy
        * law_u_plus(
            baseline["y"] * legacy / baseline["nu"],
            law="log",
            kappa=baseline["kappa"],
            b=baseline["b"],
        )
        - U
    )
    assert bool((legacy_residual[:2] > 0.0).all())
    assert float(legacy_residual[:2].max()) > 1.0e-3
    assert bool((fixed[:2] < viscous[:2]).all())

    fixed_residual = (
        fixed
        * law_u_plus(
            baseline["y"] * fixed / baseline["nu"],
            law="log",
            kappa=baseline["kappa"],
            b=baseline["b"],
        )
        - U
    )
    torch.testing.assert_close(fixed_residual, torch.zeros_like(U), rtol=0.0, atol=1.0e-13)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("baseline_name", tuple(BASELINES))
@pytest.mark.parametrize("parameter", PARAMETERS)
def test_fp64_implicit_gradient_matches_central_difference(law, baseline_name, parameter):
    baseline = BASELINES[baseline_name]
    actual = _ad_gradient(law, baseline, parameter, torch.float64)
    reference = _fd_reference(law, baseline, parameter)
    assert _relative_error(actual, reference) <= 1.0e-6


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("baseline_name", tuple(BASELINES))
@pytest.mark.parametrize("parameter", PARAMETERS)
def test_fp32_implicit_gradient_matches_fp64_reference(law, baseline_name, parameter):
    baseline = BASELINES[baseline_name]
    actual = _ad_gradient(law, baseline, parameter, torch.float32)
    reference = _fd_reference(law, baseline, parameter)
    assert _relative_error(actual, reference) <= 1.0e-3


@pytest.mark.parametrize("law", LAWS)
def test_active_floor_has_only_floor_gradient(law):
    baseline = BASELINES["active_floor"]
    nu_gradient = _ad_gradient(law, baseline, "nu", torch.float64)
    floor_gradient = _ad_gradient(law, baseline, "nu_floor", torch.float64)
    assert nu_gradient == 0.0
    assert floor_gradient != 0.0
    assert math.isfinite(floor_gradient)


@pytest.mark.parametrize("law", LAWS)
def test_inactive_floor_gradient_is_exactly_zero(law):
    baseline = BASELINES["inactive_floor"]
    assert _ad_gradient(law, baseline, "nu_floor", torch.float64) == 0.0
    assert _ad_gradient(law, baseline, "nu_floor", torch.float32) == 0.0


def test_reichardt_b_gradient_is_exactly_zero():
    baseline = BASELINES["inactive_floor"]
    assert _ad_gradient("reichardt", baseline, "b", torch.float64) == 0.0
    assert _ad_gradient("reichardt", baseline, "b", torch.float32) == 0.0


@pytest.mark.parametrize("law", LAWS)
def test_zero_velocity_is_finite_with_zero_gradients(law):
    baseline = BASELINES["inactive_floor"]
    u = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    params = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in baseline.items()
    }
    out = differentiable_solve_u_tau(
        u,
        params["y"],
        params["nu"],
        nu_floor=params["nu_floor"],
        law=law,
        kappa=params["kappa"],
        b=params["b"],
    )
    assert torch.equal(out, torch.zeros_like(out))
    gradients = torch.autograd.grad(out.square().sum(), (u, *params.values()))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert all(float(gradient.abs().sum()) == 0.0 for gradient in gradients)


@pytest.mark.parametrize("law", LAWS)
def test_velocity_and_distance_gradients_match_central_difference(law):
    baseline = BASELINES["inactive_floor"]
    u = U.clone().requires_grad_(True)
    y = torch.tensor(baseline["y"], dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau(
        u,
        y,
        baseline["nu"],
        nu_floor=baseline["nu_floor"],
        law=law,
        kappa=baseline["kappa"],
        b=baseline["b"],
    )
    loss = (out.square() * WEIGHTS).sum()
    grad_u, grad_y = torch.autograd.grad(loss, (u, y))

    def evaluate(candidate_u, candidate_y):
        changed = dict(baseline)
        changed["y"] = float(candidate_y)
        return float(_objective(candidate_u, changed, law))

    y_step = baseline["y"] * 1.0e-5
    fd_y = (evaluate(U, y.detach() + y_step) - evaluate(U, y.detach() - y_step)) / (2.0 * y_step)
    assert _relative_error(float(grad_y), fd_y) <= 1.0e-6
    for index, value in enumerate(U):
        step = float(value) * 1.0e-5
        plus = U.clone()
        minus = U.clone()
        plus[index] += step
        minus[index] -= step
        fd_u = (evaluate(plus, y.detach()) - evaluate(minus, y.detach())) / (2.0 * step)
        assert _relative_error(float(grad_u[index]), fd_u) <= 1.0e-6


@pytest.mark.parametrize(
    "override",
    [
        {"y": 0.0},
        {"nu": 0.0},
        {"nu_floor": -1.0e-4},
        {"kappa": 0.0},
        {"law": "unknown"},
        {"iterations": 0},
    ],
)
def test_invalid_inputs_fail_closed(override):
    baseline = dict(BASELINES["inactive_floor"])
    baseline.update(override)
    with pytest.raises((TypeError, ValueError)):
        differentiable_solve_u_tau(U, **baseline)


def test_nonfinite_and_negative_velocity_fail_closed():
    baseline = BASELINES["inactive_floor"]
    with pytest.raises(ValueError, match="finite"):
        differentiable_solve_u_tau(torch.tensor([float("nan")]), **baseline)
    with pytest.raises(ValueError, match="non-negative"):
        differentiable_solve_u_tau(torch.tensor([-0.1]), **baseline)


def test_integer_velocity_fails_closed():
    with pytest.raises(TypeError, match="float32 or float64"):
        differentiable_solve_u_tau(torch.tensor([1, 2]), **BASELINES["inactive_floor"])


def test_viscosity_floor_kink_fails_closed():
    baseline = dict(BASELINES["inactive_floor"])
    baseline["nu_floor"] = baseline["nu"]
    with pytest.raises(ValueError, match="kink"):
        differentiable_solve_u_tau(U, **baseline)
