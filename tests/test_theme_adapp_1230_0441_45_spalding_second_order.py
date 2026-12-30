"""Second-order regression tests for the differentiable wall-law field."""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    _SpaldingUPlus,
    differentiable_solve_u_tau_field,
)
from tensorlbm.wall_model_les.laws import spalding_u_plus

PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")
LAWS = ("log", "reichardt", "spalding")
HVP_LIMIT = 1.0e-6
FD_STEP = 1.0e-6


def _case(*, active_floor: bool = True) -> tuple[list[torch.Tensor], torch.Tensor]:
    values = [
        torch.tensor([0.03, 0.05, 0.08], dtype=torch.float64),
        torch.tensor(1.5, dtype=torch.float64),
        torch.tensor(1.0e-3 if active_floor else 2.0e-3, dtype=torch.float64),
        torch.tensor(2.0e-3 if active_floor else 1.0e-3, dtype=torch.float64),
        torch.tensor(0.41, dtype=torch.float64),
        torch.tensor(5.2, dtype=torch.float64),
    ]
    weights = torch.tensor([0.7, 1.1, 0.9], dtype=torch.float64)
    return values, weights


def _objective(law: str, weights: torch.Tensor):
    def objective(parameters: list[torch.Tensor]) -> torch.Tensor:
        u, y, nu, nu_floor, kappa, b = parameters
        root = differentiable_solve_u_tau_field(
            u,
            y,
            nu,
            nu_floor=nu_floor,
            law=law,
            kappa=kappa,
            b=b,
        )
        return (weights * root.square()).sum()

    return objective


def _direction(parameter: torch.Tensor) -> torch.Tensor:
    if parameter.ndim == 0:
        return torch.ones_like(parameter)
    direction = torch.arange(
        1, parameter.numel() + 1, dtype=parameter.dtype
    ).reshape(parameter.shape)
    return direction / direction.norm()


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(actual - reference)
    denominator = torch.linalg.vector_norm(reference)
    if float(denominator) == 0.0:
        return 0.0 if float(numerator) == 0.0 else math.inf
    return float(numerator / denominator)


def _hvp_and_gradient_fd(
    law: str,
    parameters: list[torch.Tensor],
    weights: torch.Tensor,
    index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    objective = _objective(law, weights)
    direction = _direction(parameters[index])
    leaves = [value.detach().clone().requires_grad_(True) for value in parameters]
    gradients = torch.autograd.grad(objective(leaves), leaves, create_graph=True)
    if gradients[index].requires_grad:
        (hvp,) = torch.autograd.grad(
            (gradients[index] * direction).sum(), leaves[index]
        )
    else:
        hvp = torch.zeros_like(leaves[index])

    plus = [value.detach().clone() for value in parameters]
    minus = [value.detach().clone() for value in parameters]
    plus[index] = (plus[index] + FD_STEP * direction).requires_grad_(True)
    minus[index] = (minus[index] - FD_STEP * direction).requires_grad_(True)
    grad_plus = torch.autograd.grad(objective(plus), plus[index])[0]
    grad_minus = torch.autograd.grad(objective(minus), minus[index])[0]
    gradient_fd = (grad_plus - grad_minus) / (2.0 * FD_STEP)
    return hvp.detach().reshape(-1), gradient_fd.detach().reshape(-1)


def _gradient_and_fd(
    law: str,
    parameters: list[torch.Tensor],
    weights: torch.Tensor,
    index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    objective = _objective(law, weights)
    leaf = parameters[index].detach().clone().requires_grad_(True)
    local = [value.detach().clone() for value in parameters]
    local[index] = leaf
    (gradient,) = torch.autograd.grad(objective(local), leaf)

    if parameters[index].ndim == 0:
        plus = [value.detach().clone() for value in parameters]
        minus = [value.detach().clone() for value in parameters]
        plus[index] = plus[index] + FD_STEP
        minus[index] = minus[index] - FD_STEP
        gradient_fd = (objective(plus) - objective(minus)) / (2.0 * FD_STEP)
        return gradient.detach().reshape(-1), gradient_fd.detach().reshape(1)

    columns = []
    for element in range(parameters[index].numel()):
        plus = [value.detach().clone() for value in parameters]
        minus = [value.detach().clone() for value in parameters]
        plus[index].reshape(-1)[element] += FD_STEP
        minus[index].reshape(-1)[element] -= FD_STEP
        columns.append((objective(plus) - objective(minus)) / (2.0 * FD_STEP))
    gradient_fd = torch.stack(columns)
    return gradient.detach().reshape(-1), gradient_fd.detach()


def test_spalding_inverse_first_and_second_gradcheck() -> None:
    y_plus = torch.tensor([20.0, 40.0], dtype=torch.float64, requires_grad=True)
    kappa = torch.tensor(0.41, dtype=torch.float64, requires_grad=True)
    a = torch.exp(-kappa * torch.tensor(5.2, dtype=torch.float64)).detach()
    a.requires_grad_(True)

    def inverse(target, k, damping):
        return _SpaldingUPlus.apply(target, k, damping)

    assert torch.autograd.gradcheck(
        inverse, (y_plus, kappa, a), eps=1.0e-6, atol=1.0e-5, rtol=1.0e-4
    )
    assert torch.autograd.gradgradcheck(
        inverse, (y_plus, kappa, a), eps=1.0e-6, atol=1.0e-4, rtol=1.0e-3
    )


def test_spalding_inverse_forward_is_bitwise_production_equivalent() -> None:
    y_plus = torch.tensor([0.0, 20.0, 40.0], dtype=torch.float64)
    kappa = torch.tensor(0.41, dtype=torch.float64)
    a = torch.exp(-kappa * torch.tensor(5.2, dtype=torch.float64))
    actual = _SpaldingUPlus.apply(y_plus, kappa, a)
    expected = spalding_u_plus(y_plus, kappa=kappa, a=a)
    assert torch.equal(actual, expected)


def test_spalding_inverse_zero_target_has_right_derivative_one() -> None:
    y_plus = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    kappa = torch.tensor(0.41, dtype=torch.float64)
    a = torch.exp(-kappa * torch.tensor(5.2, dtype=torch.float64))
    root = _SpaldingUPlus.apply(y_plus, kappa, a)
    (gradient,) = torch.autograd.grad(root, y_plus)
    assert abs(float(root)) < 1.0e-15
    assert float(gradient) == pytest.approx(1.0, rel=0.0, abs=1.0e-15)


@pytest.mark.parametrize("law", LAWS)
def test_wall_law_field_gradgradcheck(law: str) -> None:
    parameters, _ = _case()
    leaves = [value.detach().clone().requires_grad_(True) for value in parameters]

    def field(u, y, nu, nu_floor, kappa, b):
        return differentiable_solve_u_tau_field(
            u, y, nu, nu_floor=nu_floor, law=law, kappa=kappa, b=b
        )

    assert torch.autograd.gradgradcheck(
        field, tuple(leaves), eps=1.0e-6, atol=1.0e-4, rtol=1.0e-3
    )


@pytest.mark.parametrize("index", range(len(PARAMETERS)))
def test_spalding_hvp_matches_gradient_central_difference(index: int) -> None:
    parameters, weights = _case()
    hvp, gradient_fd = _hvp_and_gradient_fd("spalding", parameters, weights, index)
    assert _relative_l2(hvp, gradient_fd) <= HVP_LIMIT


@pytest.mark.parametrize("law", ("log", "reichardt"))
def test_control_law_hvp_matches_gradient_central_difference(law: str) -> None:
    parameters, weights = _case()
    hvp, gradient_fd = _hvp_and_gradient_fd(law, parameters, weights, 4)
    assert _relative_l2(hvp, gradient_fd) <= HVP_LIMIT


@pytest.mark.parametrize("index", range(len(PARAMETERS)))
def test_spalding_first_order_ad_matches_central_difference(index: int) -> None:
    parameters, weights = _case()
    gradient, gradient_fd = _gradient_and_fd("spalding", parameters, weights, index)
    assert _relative_l2(gradient, gradient_fd) <= HVP_LIMIT


def test_floor_activity_routes_hessian_to_exactly_one_parameter() -> None:
    for active_floor, nonzero_index, zero_index in ((True, 3, 2), (False, 2, 3)):
        parameters, weights = _case(active_floor=active_floor)
        nonzero_hvp, nonzero_fd = _hvp_and_gradient_fd(
            "spalding", parameters, weights, nonzero_index
        )
        zero_hvp, zero_fd = _hvp_and_gradient_fd(
            "spalding", parameters, weights, zero_index
        )
        assert torch.linalg.vector_norm(nonzero_fd) > 0.0
        assert _relative_l2(nonzero_hvp, nonzero_fd) <= HVP_LIMIT
        assert torch.count_nonzero(zero_hvp) == 0
        assert torch.count_nonzero(zero_fd) == 0


def test_zero_velocity_has_zero_first_and_second_derivative() -> None:
    u = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    nu_floor = torch.tensor(2.0e-3, dtype=torch.float64, requires_grad=True)
    root = differentiable_solve_u_tau_field(
        u, 1.5, 1.0e-3, nu_floor=nu_floor, law="spalding"
    )
    gradient = torch.autograd.grad(
        root.square().sum(), (u, nu_floor), create_graph=True
    )
    assert torch.count_nonzero(gradient[0]) == 0
    assert float(gradient[1]) == 0.0
    second = torch.autograd.grad(gradient[0].sum(), u)[0]
    assert torch.count_nonzero(second) == 0


def test_reichardt_b_hessian_is_exactly_zero() -> None:
    parameters, weights = _case()
    hvp, gradient_fd = _hvp_and_gradient_fd("reichardt", parameters, weights, 5)
    assert torch.count_nonzero(hvp) == 0
    assert torch.count_nonzero(gradient_fd) == 0
