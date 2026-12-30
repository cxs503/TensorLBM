"""Regression tests for production Spalding implicit AD."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.spalding_wall_model import (
    solve_spalding_friction_velocity,
    spalding_u_plus_from_y_plus,
)
from tools.theme_adapp_1230_1044_20_spalding_probe import (
    RTOL,
    direct_loss,
    legacy_spalding_friction_velocity,
    legacy_spalding_u_plus,
    make_state,
    measure_ad_fd,
    run_probe,
    wrapper_loss,
)


def test_root_forward_is_bitwise_unchanged() -> None:
    speed = torch.tensor([0.0, 0.002, 0.02, 0.06, 0.12], dtype=torch.float64)
    distance = torch.tensor([2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float64)
    nu = torch.tensor(1.0e-4, dtype=torch.float64)
    actual = solve_spalding_friction_velocity(speed, distance, nu)
    expected = legacy_spalding_friction_velocity(speed, distance, nu)
    assert torch.equal(actual, expected)


def test_inverse_forward_is_bitwise_unchanged() -> None:
    y_plus = torch.tensor([0.0, 0.5, 5.0, 30.0, 100.0], dtype=torch.float64)
    actual = spalding_u_plus_from_y_plus(y_plus)
    expected = legacy_spalding_u_plus(y_plus)
    assert torch.equal(actual, expected)


def test_root_gradcheck_against_finite_differences() -> None:
    speed = torch.tensor([0.002, 0.02, 0.06], dtype=torch.float64, requires_grad=True)
    distance = torch.tensor([2.0, 2.5, 3.0], dtype=torch.float64, requires_grad=True)
    nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        solve_spalding_friction_velocity,
        (speed, distance, nu),
        eps=1.0e-8,
        atol=1.0e-6,
        rtol=1.0e-5,
    )


def test_inverse_gradcheck_against_finite_differences() -> None:
    y_plus = torch.tensor([0.5, 5.0, 30.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        spalding_u_plus_from_y_plus,
        (y_plus,),
        eps=1.0e-6,
        atol=1.0e-6,
        rtol=1.0e-4,
    )


def test_implicit_backwards_support_double_backward() -> None:
    y_plus = torch.tensor([0.5, 5.0, 30.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        spalding_u_plus_from_y_plus,
        (y_plus,),
        eps=1.0e-5,
        atol=1.0e-5,
        rtol=1.0e-3,
    )
    speed = torch.tensor([0.02, 0.06], dtype=torch.float64, requires_grad=True)
    distance = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        solve_spalding_friction_velocity,
        (speed, distance, nu),
        eps=1.0e-6,
        atol=1.0e-5,
        rtol=1.0e-3,
    )


def test_zero_flow_has_exactly_zero_viscosity_gradient() -> None:
    speed = torch.zeros(3, dtype=torch.float64)
    distance = torch.full_like(speed, 2.0)
    nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    root = solve_spalding_friction_velocity(speed, distance, nu)
    gradient = torch.autograd.grad(root.sum(), nu)[0]
    assert torch.equal(root, torch.zeros_like(root))
    assert gradient.item() == 0.0


def test_legacy_bisection_ad_reproduces_zero_nu_gradient_defect() -> None:
    def legacy_loss(nu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        del scale
        return legacy_spalding_friction_velocity(
            torch.tensor([0.02, 0.06], dtype=torch.float64),
            torch.tensor([2.0, 3.0], dtype=torch.float64),
            nu,
        ).sum()

    result = measure_ad_fd(legacy_loss, "nu")
    assert result["ad"] == 0.0
    assert abs(result["fd_central"]) > 1.0e-14


@pytest.mark.parametrize("q_count", (19, 27))
@pytest.mark.parametrize("parameter", ("nu", "nonequilibrium_scale"))
def test_direct_wall_model_ad_matches_fd(q_count: int, parameter: str) -> None:
    state = make_state(q_count)
    result = measure_ad_fd(lambda n, s: direct_loss(state, n, s), parameter)
    assert result["finite"]
    assert result["nonzero_reference"]
    assert result["relative_error"] <= RTOL


@pytest.mark.parametrize("parameter", ("nu", "nonequilibrium_scale"))
def test_bfl_wrapper_ad_matches_fd(parameter: str) -> None:
    state = make_state(19)
    result = measure_ad_fd(lambda n, s: wrapper_loss(state, n, s), parameter)
    assert result["finite"]
    assert result["nonzero_reference"]
    assert result["relative_error"] <= RTOL


def test_complete_probe_meets_predeclared_gate() -> None:
    result = run_probe()
    assert result["summary"]["all_acceptance_checks"]
    assert result["summary"]["within_rtol_count"] == 6
    assert result["forward"]["root_bitwise_equal"]
    assert result["forward"]["inverse_bitwise_equal"]
    assert len(result["source_sha256"]) == 64
