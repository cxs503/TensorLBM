"""Contract and gradient tests for broadcastable wall-law parameter fields."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (  # noqa: E402
    differentiable_solve_u_tau_field,
)
from tools import theme_adapp_1229_2117_11_wall_field_probe as probe  # noqa: E402


@pytest.fixture(scope="module")
def result() -> dict:
    return probe.run_probe()


def test_schema_thresholds_and_overall_pass(result: dict) -> None:
    assert result["schema"] == probe.SCHEMA
    assert result["thresholds"] == probe.THRESHOLDS
    assert result["summary"]["pass"] is True
    assert result["summary"]["forward_cases"] == 6
    assert result["summary"]["invalid_rejected"] == 24
    assert result["summary"]["invalid_total"] == 24


def test_complete_law_floor_cross_product(result: dict) -> None:
    assert [(row["law"], row["floor_case"]) for row in result["rows"]] == [
        (law, floor_case)
        for law in probe.LAWS
        for floor_case in probe.FLOOR_CASES
    ]


def test_forward_matches_independent_scalar_reference(result: dict) -> None:
    assert result["summary"]["max_forward_rel_error"] <= 1.0e-9
    assert all(row["forward_max_rel_error"] <= 1.0e-9 for row in result["rows"])


def test_fp64_implicit_gradients_match_central_difference(result: dict) -> None:
    assert result["summary"]["max_fp64_ad_fd_rel_error"] <= 1.0e-6
    assert all(row["fp64_ad_fd_max_rel_error"] <= 1.0e-6 for row in result["rows"])


def test_fp32_gradients_match_fp64_difference_reference(result: dict) -> None:
    assert result["summary"]["max_fp32_ad_fp64_fd_rel_error"] <= 1.0e-3
    assert all(row["fp32_ad_fp64_fd_max_rel_error"] <= 1.0e-3 for row in result["rows"])


@pytest.mark.parametrize("law", probe.LAWS)
def test_active_floor_has_only_floor_gradient(law: str) -> None:
    gradients = probe.ad_gradients(probe.make_case("active_floor"), law, torch.float64)
    assert torch.count_nonzero(gradients["nu"]) == 0
    assert torch.count_nonzero(gradients["nu_floor"]) > 0
    assert bool(torch.isfinite(gradients["nu_floor"]).all())


@pytest.mark.parametrize("law", probe.LAWS)
def test_inactive_floor_has_exactly_zero_gradient(law: str) -> None:
    gradients = probe.ad_gradients(probe.make_case("inactive_floor"), law, torch.float64)
    assert torch.count_nonzero(gradients["nu_floor"]) == 0
    assert torch.count_nonzero(gradients["nu"]) > 0


def test_reichardt_intercept_gradient_is_exactly_zero(result: dict) -> None:
    rows = [row for row in result["rows"] if row["law"] == "reichardt"]
    assert len(rows) == 2
    assert all(row["fp64_errors_by_parameter"]["b"] == 0.0 for row in rows)
    assert all(row["gradient_abs_sums"]["b"] == 0.0 for row in rows)


def test_broadcast_reduction_matches_explicit_field_sum(result: dict) -> None:
    assert result["summary"]["max_broadcast_rel_error"] <= 1.0e-12
    for item in result["broadcast_reduction"].values():
        assert item["field_gradient_sum"] == pytest.approx(
            item["scalar_gradient"], rel=1.0e-12, abs=0.0
        )


def test_zero_velocity_output_and_gradients_are_exact_zero(result: dict) -> None:
    assert result["summary"]["zero_velocity_exact"] is True
    for item in result["zero_velocity"].values():
        assert item["output_max_abs"] == 0.0
        assert item["gradient_max_abs"] == 0.0


def test_invalid_input_battery_is_fail_closed(result: dict) -> None:
    invalid = result["invalid_inputs"]
    assert invalid["accepted"] == []
    assert len(invalid["rejected"]) == 24
    assert {item["name"] for item in invalid["rejected"]} >= {
        "u_nan",
        "u_negative",
        "y_zero",
        "nu_zero",
        "floor_negative",
        "floor_kink",
        "kappa_zero",
        "b_nonfinite",
        "bad_broadcast",
        "iterations_zero",
        "iterations_bool",
        "unknown_law",
        "spalding_out_of_range",
        "iterations_one",
    }


def test_serialization_is_deterministic(result: dict) -> None:
    payload = probe.serialize(result)
    assert payload == probe.serialize(json.loads(payload))
    assert payload.endswith("\n")


def test_markdown_contains_key_numbers(result: dict) -> None:
    text = probe.render_markdown(result)
    assert "Overall: PASS" in text
    assert "Invalid inputs rejected: 24/24" in text
    assert f"{result['summary']['max_fp64_ad_fd_rel_error']:.3e}" in text


def test_cli_check_accepts_fresh_serialized_evidence(result: dict, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(probe, "run_probe", lambda: result)
    path = tmp_path / "results.json"
    path.write_text(probe.serialize(result), encoding="utf-8")
    assert probe.main(["--output", str(path), "--check"]) == 0


def test_cli_check_rejects_mutated_evidence(result: dict, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(probe, "run_probe", lambda: result)
    payload = json.loads(probe.serialize(result))
    payload["summary"]["max_fp64_ad_fd_rel_error"] = 1.0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert probe.main(["--output", str(path), "--check"]) == 1


def test_output_dtype_follows_velocity_and_parameter_gradient_stays_fp64() -> None:
    u = torch.tensor([0.03, 0.08], dtype=torch.float32, requires_grad=True)
    kappa = torch.tensor(0.41, dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau_field(
        u, 1.5, 1.0e-3, nu_floor=1.0e-4, law="log", kappa=kappa, b=5.2
    )
    assert out.dtype == torch.float32
    assert out.shape == u.shape
    gradient = torch.autograd.grad(out.square().sum(), kappa)[0]
    assert gradient.dtype == torch.float64
    assert torch.isfinite(gradient)


def test_scalar_broadcast_gradient_equals_explicit_field_gradient_sum() -> None:
    case = probe.make_case("active_floor")
    scalar = torch.tensor(0.41, dtype=torch.float64, requires_grad=True)
    field = torch.full((2, 3), 0.41, dtype=torch.float64, requires_grad=True)

    def loss(kappa):
        out = differentiable_solve_u_tau_field(
            case["u"],
            case["y"],
            case["nu"],
            nu_floor=case["nu_floor"],
            law="spalding",
            kappa=kappa,
            b=case["b"],
        )
        return (out.square() * probe.WEIGHTS).sum()

    scalar_gradient = torch.autograd.grad(loss(scalar), scalar)[0]
    field_gradient = torch.autograd.grad(loss(field), field)[0]
    assert float(scalar_gradient) == pytest.approx(
        float(field_gradient.sum()), rel=1.0e-12, abs=0.0
    )


def test_mixed_floor_activity_is_elementwise() -> None:
    case = probe.make_case("active_floor")
    case["nu_floor"][0, 0] = 0.5 * case["nu"][0, 0]
    gradients = probe.ad_gradients(case, "log", torch.float64)
    assert gradients["nu_floor"][0, 0] == 0.0
    assert gradients["nu"][0, 0] != 0.0
    assert torch.count_nonzero(gradients["nu"][0, 1:]) == 0
    assert torch.count_nonzero(gradients["nu_floor"][0, 1:]) > 0


def test_empty_field_is_supported() -> None:
    u = torch.empty((0, 3), dtype=torch.float64, requires_grad=True)
    y = torch.empty((0, 1), dtype=torch.float64)
    kappa = torch.tensor(0.41, dtype=torch.float64, requires_grad=True)
    out = differentiable_solve_u_tau_field(
        u, y, 1.0e-3, nu_floor=1.0e-4, law="log", kappa=kappa, b=5.2
    )
    assert out.shape == (0, 3)
    gradients = torch.autograd.grad(out.sum(), (u, kappa))
    assert gradients[0].shape == (0, 3)
    assert float(gradients[1]) == 0.0


def test_noncontiguous_velocity_matches_contiguous() -> None:
    base = torch.tensor(
        [[0.03, 0.05], [0.08, 0.10], [0.15, 0.20]], dtype=torch.float64
    )
    noncontiguous = base.t()
    assert not noncontiguous.is_contiguous()
    kwargs = dict(nu_floor=1.0e-4, law="reichardt", kappa=0.41, b=5.2)
    actual = differentiable_solve_u_tau_field(noncontiguous, 1.5, 1.0e-3, **kwargs)
    expected = differentiable_solve_u_tau_field(
        noncontiguous.contiguous(), 1.5, 1.0e-3, **kwargs
    )
    assert torch.equal(actual, expected)


def test_inputs_are_not_mutated() -> None:
    case = probe.make_case("active_floor")
    before = {name: value.clone() for name, value in case.items()}
    probe._forward(case, "spalding")
    for name in case:
        assert torch.equal(case[name], before[name])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kappa": torch.tensor([1, 2], dtype=torch.int64)},
        {"y": torch.tensor([True, False])},
        {"b": True},
    ],
)
def test_invalid_parameter_dtypes_are_rejected(kwargs: dict) -> None:
    u = torch.tensor([0.03, 0.08], dtype=torch.float64)
    valid = dict(y=1.5, nu=1.0e-3, nu_floor=1.0e-4, law="log", kappa=0.41, b=5.2)
    valid.update(kwargs)
    with pytest.raises(TypeError):
        differentiable_solve_u_tau_field(u, **valid)


def test_single_element_floor_kink_rejects_whole_field() -> None:
    u = torch.tensor([0.03, 0.08], dtype=torch.float64)
    nu = torch.tensor([1.0e-3, 2.0e-3], dtype=torch.float64)
    floor = torch.tensor([1.0e-3, 1.0e-4], dtype=torch.float64)
    with pytest.raises(ValueError, match="kink"):
        differentiable_solve_u_tau_field(u, 1.5, nu, nu_floor=floor, law="log")


def test_one_iteration_fails_convergence_gate() -> None:
    u = torch.tensor([0.03, 0.08], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="did not converge"):
        differentiable_solve_u_tau_field(
            u, 1.5, 1.0e-3, nu_floor=1.0e-4, law="log", iterations=1
        )


def test_spalding_out_of_range_fails_closed() -> None:
    u = torch.tensor([1.0e6], dtype=torch.float64)
    with pytest.raises(ValueError, match="invertible range"):
        differentiable_solve_u_tau_field(
            u, 1.0, 1.0e-8, nu_floor=0.0, law="spalding"
        )
