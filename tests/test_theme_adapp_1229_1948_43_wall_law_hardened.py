"""Contract tests for the fail-closed wall-law inversion companion."""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened import (
    differentiable_solve_u_tau_hardened,
    solve_u_tau_hardened,
)
from tensorlbm.wall_model_les.laws import law_u_plus, solve_u_tau

LAWS = ("log", "spalding", "reichardt")
DTYPES = (torch.float64, torch.float32)
BASELINE = {
    "u": 0.08,
    "y": 1.5,
    "nu": 1.0e-3,
    "nu_floor": 2.0e-3,
    "kappa": 0.41,
    "b": 5.2,
}
PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")


def _relative_error(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def _reichardt_u_plus(y_plus: float, kappa: float = 0.41) -> float:
    return math.log1p(kappa * y_plus) / kappa + 7.8 * (
        1.0
        - math.exp(-y_plus / 11.0)
        - (y_plus / 11.0) * math.exp(-y_plus / 3.0)
    )


def _independent_reichardt_root(u: float, y: float, nu: float, kappa: float = 0.41) -> float:
    """Scalar wide-bracket reference, independent of the torch bisection."""
    if u == 0.0:
        return 0.0

    def residual(root: float) -> float:
        return root * _reichardt_u_plus(y * root / nu, kappa) - u

    low = 0.0
    high = max(8.0 * math.sqrt(u * nu / y), 1.0e-12)
    for _ in range(80):
        if residual(high) >= 0.0:
            break
        high *= 4.0
    else:  # pragma: no cover - defensive
        raise AssertionError("reference bracket failed")
    for _ in range(200):
        mid = 0.5 * (low + high)
        if residual(mid) < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _forward64(values: dict[str, float], law: str) -> torch.Tensor:
    return solve_u_tau_hardened(
        torch.tensor([values["u"]], dtype=torch.float64),
        values["y"],
        max(values["nu"], values["nu_floor"]),
        law=law,
        kappa=values["kappa"],
        b=values["b"],
    )


def _fd_gradient(law: str, parameter: str) -> float:
    value = BASELINE[parameter]
    step = abs(value) * 1.0e-5

    def objective(candidate: float) -> float:
        values = dict(BASELINE)
        values[parameter] = candidate
        return float(_forward64(values, law).square().sum())

    return (objective(value + step) - objective(value - step)) / (2.0 * step)


def _ad_gradient(law: str, parameter: str, dtype: torch.dtype) -> float:
    values = dict(BASELINE)
    target = torch.tensor(values[parameter], dtype=dtype, requires_grad=True)
    values[parameter] = target
    u = values["u"] if parameter == "u" else torch.tensor(values["u"], dtype=dtype)
    out = differentiable_solve_u_tau_hardened(
        u,
        values["y"],
        values["nu"],
        nu_floor=values["nu_floor"],
        law=law,
        kappa=values["kappa"],
        b=values["b"],
    )
    return float(torch.autograd.grad(out.square().sum(), target)[0])


@pytest.mark.parametrize(
    "u_value,y,nu,kwargs,error",
    [
        (-0.03, 1.5, 1.0e-3, {}, ValueError),
        (float("nan"), 1.5, 1.0e-3, {}, ValueError),
        (float("inf"), 1.5, 1.0e-3, {}, ValueError),
        (0.03, 0.0, 1.0e-3, {}, ValueError),
        (0.03, -1.5, 1.0e-3, {}, ValueError),
        (0.03, float("nan"), 1.0e-3, {}, ValueError),
        (0.03, 1.5, 0.0, {}, ValueError),
        (0.03, 1.5, -1.0e-3, {}, ValueError),
        (0.03, 1.5, float("inf"), {}, ValueError),
        (0.03, 1.5, 1.0e-3, {"kappa": 0.0}, ValueError),
        (0.03, 1.5, 1.0e-3, {"kappa": -0.41}, ValueError),
        (0.03, 1.5, 1.0e-3, {"kappa": float("nan")}, ValueError),
        (0.03, 1.5, 1.0e-3, {"b": float("nan")}, ValueError),
        (0.03, 1.5, 1.0e-3, {"b": float("inf")}, ValueError),
        (0.03, 1.5, 1.0e-3, {"b": -1.0e300}, ValueError),
        (0.03, 1.5, 1.0e-3, {"b": 1.0e300}, ValueError),
        (0.03, 1.5, 1.0e-3, {"law": "unknown"}, ValueError),
        (0.03, 1.5, 1.0e-3, {"iterations": 0}, ValueError),
        (0.03, 1.5, 1.0e-3, {"iterations": True}, TypeError),
        (0.03, 1.5, 1.0e-3, {"iterations": 10001}, ValueError),
        (0.03, 1.5, 1.0e-3, {"rtol": 0.0}, ValueError),
        (0.03, 1.5, 1.0e-3, {"atol": float("nan")}, ValueError),
    ],
    ids=[
        "negative-u",
        "nan-u",
        "inf-u",
        "zero-y",
        "negative-y",
        "nan-y",
        "zero-nu",
        "negative-nu",
        "inf-nu",
        "zero-kappa",
        "negative-kappa",
        "nan-kappa",
        "nan-b",
        "inf-b",
        "spalding-overflow",
        "spalding-underflow",
        "unknown-law",
        "zero-iterations",
        "bool-iterations",
        "excess-iterations",
        "zero-rtol",
        "nan-atol",
    ],
)
def test_invalid_inputs_fail_closed(u_value, y, nu, kwargs, error):
    with pytest.raises(error):
        solve_u_tau_hardened(torch.tensor([u_value], dtype=torch.float64), y, nu, **kwargs)


@pytest.mark.parametrize(
    "value,dtype,error",
    [
        ([0.03], torch.float64, TypeError),
        (torch.tensor([0.03], dtype=torch.float16), torch.float16, TypeError),
        (torch.tensor([0.03], dtype=torch.int64), torch.int64, TypeError),
    ],
    ids=["list", "float16", "integer"],
)
def test_invalid_velocity_container_or_dtype_fails_closed(value, dtype, error):
    with pytest.raises(error):
        solve_u_tau_hardened(value, 1.5, 1.0e-3)


def test_reichardt_grid_matches_independent_wide_bracket_reference():
    u_values = torch.logspace(-6.0, 0.0, 16, dtype=torch.float64)
    y_values = (0.01, 0.05, 0.2, 1.5, 10.0)
    nu_values = (1.0e-5, 1.0e-4, 1.0e-3)
    rows = [
        (float(u), y, nu)
        for y in y_values
        for nu in nu_values
        for u in u_values
    ]
    assert len(rows) >= 200
    u = torch.tensor([row[0] for row in rows], dtype=torch.float64)
    actual_values = []
    for y in y_values:
        for nu in nu_values:
            group = solve_u_tau_hardened(u_values, y, nu, law="reichardt")
            actual_values.extend(float(value) for value in group)
    actual = torch.tensor(actual_values, dtype=torch.float64)
    reference = torch.tensor(
        [_independent_reichardt_root(*row) for row in rows], dtype=torch.float64
    )
    relative = ((actual - reference).abs() / reference.abs()).max().item()
    residual = (
        actual * torch.tensor([_reichardt_u_plus(y * x / nu) for x, (_, y, nu) in zip(actual, rows)])
        - u
    ).abs().max().item()
    assert relative <= 1.0e-9
    assert residual <= 1.0e-12


def test_tiny_log_root_uses_unclamped_law_and_matches_analytic_limit():
    y = 1.5
    nu = 1.0e-3
    kappa = 0.41
    b = 5.2
    root = solve_u_tau_hardened(
        torch.tensor([1.0e-300], dtype=torch.float64), y, nu, law="log", kappa=kappa, b=b
    )
    expected = math.exp(-kappa * b) * nu / y
    assert _relative_error(float(root[0]), expected) <= 1.0e-12

    u = torch.tensor(1.0e-12, dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau_hardened(u, y, nu, law="log", kappa=kappa, b=b)
    grad_u = torch.autograd.grad(out, u)[0]
    assert _relative_error(float(grad_u), kappa) <= 1.0e-6


def test_reichardt_known_audit_point_is_fixed_and_old_solver_remains_negative_control():
    u = torch.tensor([1.0e-2], dtype=torch.float64)
    old = solve_u_tau(u, 0.05, 1.0e-4, law="reichardt")
    new = solve_u_tau_hardened(u, 0.05, 1.0e-4, law="reichardt")
    reference = _independent_reichardt_root(0.01, 0.05, 1.0e-4)
    assert abs(float(old[0]) - reference) / reference > 1.0e-3
    assert abs(float(new[0]) - reference) / reference <= 1.0e-12


@pytest.mark.parametrize("iterations", [1, 10])
def test_nonconverged_iteration_budget_raises(iterations):
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_u_tau_hardened(
            torch.tensor([0.03], dtype=torch.float64),
            1.5,
            1.0e-3,
            law="spalding",
            iterations=iterations,
        )


def test_default_iteration_budget_has_small_model_residual():
    u = torch.tensor([0.03, 0.08, 0.15], dtype=torch.float64)
    for law in LAWS:
        root = solve_u_tau_hardened(u, 1.5, 1.0e-3, law=law)
        residual = root * law_u_plus(1.5 * root / 1.0e-3, law=law) - u
        assert float(residual.abs().max()) <= 1.0e-12


def test_spalding_extreme_y_plus_raises_instead_of_saturating():
    with pytest.raises(ValueError, match="invertible range"):
        solve_u_tau_hardened(
            torch.tensor([10.0], dtype=torch.float64),
            1000.0,
            1.0e-4,
            law="spalding",
        )


@pytest.mark.parametrize("law", LAWS)
def test_exact_zero_velocity_convention_is_preserved(law):
    root = solve_u_tau_hardened(
        torch.tensor([0.0], dtype=torch.float64), 1.5, 1.0e-3, law=law
    )
    assert float(root[0]) == 0.0


@pytest.mark.parametrize("law", LAWS)
def test_zero_velocity_gradients_are_zero_by_convention(law):
    u = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau_hardened(u, y, 1.0e-3, law=law)
    grad_u, grad_y = torch.autograd.grad(out, (u, y))
    assert float(grad_u) == 0.0
    assert float(grad_y) == 0.0


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("parameter", PARAMETERS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_implicit_gradient_matches_central_difference(law, parameter, dtype):
    actual = _ad_gradient(law, parameter, dtype)
    reference = _fd_gradient(law, parameter)
    tolerance = 1.0e-6 if dtype == torch.float64 else 1.0e-3
    assert _relative_error(actual, reference) <= tolerance


def test_inactive_viscosity_floor_has_zero_gradient():
    nu = torch.tensor(1.0e-3, dtype=torch.float64, requires_grad=True)
    floor = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau_hardened(
        torch.tensor(0.08, dtype=torch.float64),
        1.5,
        nu,
        nu_floor=floor,
        law="spalding",
    )
    grad_nu, grad_floor = torch.autograd.grad(out.square(), (nu, floor))
    assert float(grad_nu) != 0.0
    assert float(grad_floor) == 0.0


def test_output_is_fp64_with_input_shape_and_noncontiguous_input_is_supported():
    source = torch.tensor([[0.03, 0.08], [0.15, 0.2]], dtype=torch.float32)
    noncontiguous = source.t()
    assert not noncontiguous.is_contiguous()
    out = solve_u_tau_hardened(noncontiguous, 1.5, 1.0e-3, law="reichardt")
    assert out.dtype == torch.float64
    assert out.shape == noncontiguous.shape
    assert bool(torch.isfinite(out).all())


def test_input_tensor_is_not_mutated():
    u = torch.tensor([0.03, 0.08], dtype=torch.float64)
    before = u.clone()
    solve_u_tau_hardened(u, 1.5, 1.0e-3, law="spalding")
    assert torch.equal(u, before)


def test_law_name_is_case_insensitive_and_scalar_tensors_are_accepted():
    out = solve_u_tau_hardened(
        torch.tensor([0.08], dtype=torch.float64),
        torch.tensor(1.5, dtype=torch.float32),
        torch.tensor(1.0e-3, dtype=torch.float64),
        law="SPALDING",
        kappa=torch.tensor(0.41, dtype=torch.float32),
        b=torch.tensor(5.2, dtype=torch.float64),
    )
    assert out.shape == (1,)
    assert out.dtype == torch.float64
