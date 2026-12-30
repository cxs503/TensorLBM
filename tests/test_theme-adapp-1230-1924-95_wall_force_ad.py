"""Tests for the differentiable D3Q19 wall-force coefficient probe."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.theme_adapp_1230_1924_95_wall_force_ad import (
    differentiable_wall_force_d3q19,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-1924-95_wall_force_probe.py"
SPEC = importlib.util.spec_from_file_location("wall_force_probe", PROBE_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the wall-force probe")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture(scope="module")
def result() -> dict:
    return probe.run_probe()


def test_schema_thresholds_and_predeclared_grid(result: dict) -> None:
    assert result["schema"] == probe.SCHEMA
    assert result["thresholds"] == probe.THRESHOLDS
    assert result["config"]["laws"] == list(probe.LAWS)
    assert result["config"]["floor_cases"] == list(probe.FLOOR_CASES)
    assert [(row["law"], row["floor_case"]) for row in result["rows"]] == [
        (law, floor) for law in probe.LAWS for floor in probe.FLOOR_CASES
    ]


def test_summary_is_derived_and_passes(result: dict) -> None:
    summary = result["summary"]
    assert summary["case_count"] == 6
    assert summary["nonzero_gradient_count"] == 16
    assert summary["zero_gradient_count"] == 8
    assert summary["pass"] is True
    probe.validate_result(result)


def test_all_cases_are_finite_with_positive_wall_force_objective(result: dict) -> None:
    assert result["summary"]["all_finite"] is True
    assert result["summary"]["all_objectives_positive"] is True
    assert result["summary"]["min_objective"] > probe.THRESHOLDS["minimum_objective"]


def test_all_nonzero_gradients_match_central_difference(result: dict) -> None:
    assert result["summary"]["max_nonzero_relative_error"] <= probe.THRESHOLDS[
        "nonzero_ad_fd_relative_error"
    ]
    for row in result["rows"]:
        for item in row["gradients"].values():
            if not item["expected_zero"]:
                assert item["ad"] != 0.0
                assert item["fd"] != 0.0
                assert item["relative_error"] <= probe.THRESHOLDS[
                    "nonzero_ad_fd_relative_error"
                ]


def test_zero_gradient_semantics_are_exact(result: dict) -> None:
    assert result["summary"]["max_zero_absolute_error"] == 0.0
    for row in result["rows"]:
        for name, item in row["gradients"].items():
            if item["expected_zero"]:
                assert item["ad"] == 0.0
                assert item["fd"] == 0.0
                assert item["absolute_error"] == 0.0


def test_floor_activity_routes_gradient_to_exactly_one_viscosity(result: dict) -> None:
    for row in result["rows"]:
        gradients = row["gradients"]
        if row["floor_case"] == "active_floor":
            assert gradients["nu"]["ad"] == 0.0
            assert gradients["nu_floor"]["ad"] != 0.0
        else:
            assert gradients["nu_floor"]["ad"] == 0.0
            assert gradients["nu"]["ad"] != 0.0


def test_law_coefficient_semantics(result: dict) -> None:
    for row in result["rows"]:
        assert row["gradients"]["kappa"]["ad"] != 0.0
        if row["law"] == "reichardt":
            assert row["gradients"]["b"]["ad"] == 0.0
        else:
            assert row["gradients"]["b"]["ad"] != 0.0


def test_gradient_ranking_is_derived_from_raw_ad_values(result: dict) -> None:
    for row in result["rows"]:
        expected = sorted(
            probe.PARAMETERS,
            key=lambda name: abs(row["gradients"][name]["ad"]),
            reverse=True,
        )
        assert row["gradient_ranking"] == expected


def test_zero_velocity_has_zero_force_and_zero_parameter_gradients() -> None:
    case = probe.make_case("active_floor")
    shape = case["near_mask"].shape
    case["ut_x"] = torch.zeros(shape, dtype=torch.float64)
    case["ut_y"] = torch.zeros(shape, dtype=torch.float64)
    case["ut_z"] = torch.zeros(shape, dtype=torch.float64)
    case["f"] = equilibrium3d(
        torch.ones(shape, dtype=torch.float64),
        case["ut_x"],
        case["ut_y"],
        case["ut_z"],
    )
    leaves = {
        name: case[name].detach().clone().requires_grad_(True) for name in probe.PARAMETERS
    }
    objective, diagnostics = probe._forward(case, "spalding", leaves)
    gradients = torch.autograd.grad(objective, tuple(leaves[name] for name in probe.PARAMETERS))
    assert float(objective.detach()) == 0.0
    assert torch.count_nonzero(diagnostics["u_tau"]) == 0
    assert torch.count_nonzero(diagnostics["fx"]) == 0
    assert all(torch.count_nonzero(gradient) == 0 for gradient in gradients)


def test_zero_velocity_has_finite_zero_velocity_gradient() -> None:
    case = probe.make_case("active_floor")
    shape = case["near_mask"].shape
    ut_x = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    ut_y = torch.zeros(shape, dtype=torch.float64)
    ut_z = torch.zeros(shape, dtype=torch.float64)
    case["f"] = equilibrium3d(
        torch.ones(shape, dtype=torch.float64), ut_x, ut_y, ut_z
    )
    values = {name: case[name] for name in probe.PARAMETERS}
    forced, _ = differentiable_wall_force_d3q19(
        case["f"],
        ut_x,
        ut_y,
        ut_z,
        case["near_mask"],
        y=case["y"],
        nu=values["nu"],
        nu_floor=values["nu_floor"],
        law="spalding",
        kappa=values["kappa"],
        b=values["b"],
    )
    gradient = torch.autograd.grad(forced.square().sum(), ut_x)[0]
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) == 0


def test_invalid_near_mask_contract_is_rejected() -> None:
    case = probe.make_case("active_floor")
    values = {name: case[name] for name in probe.PARAMETERS}
    with pytest.raises(TypeError, match="boolean"):
        differentiable_wall_force_d3q19(
            case["f"],
            case["ut_x"],
            case["ut_y"],
            case["ut_z"],
            case["near_mask"].to(torch.float64),
            y=case["y"],
            nu=values["nu"],
            nu_floor=values["nu_floor"],
            law="log",
            kappa=values["kappa"],
            b=values["b"],
        )
    with pytest.raises(ValueError, match="shape"):
        differentiable_wall_force_d3q19(
            case["f"],
            case["ut_x"],
            case["ut_y"],
            case["ut_z"],
            case["near_mask"][:, :1],
            y=case["y"],
            nu=values["nu"],
            nu_floor=values["nu_floor"],
            law="log",
            kappa=values["kappa"],
            b=values["b"],
        )


def test_inputs_are_not_mutated() -> None:
    case = probe.make_case("inactive_floor")
    before = {name: value.clone() for name, value in case.items() if isinstance(value, torch.Tensor)}
    values = {name: case[name] for name in probe.PARAMETERS}
    probe._forward(case, "reichardt", values)
    for name, value in before.items():
        assert torch.equal(case[name], value)


def test_float32_path_is_finite_and_preserves_dtype() -> None:
    case = probe.make_case("active_floor")
    f = case["f"].to(torch.float32)
    ut_x = case["ut_x"].to(torch.float32)
    ut_y = case["ut_y"].to(torch.float32)
    ut_z = case["ut_z"].to(torch.float32)
    kappa = case["kappa"].to(torch.float32).requires_grad_(True)
    forced, diagnostics = differentiable_wall_force_d3q19(
        f,
        ut_x,
        ut_y,
        ut_z,
        case["near_mask"],
        y=case["y"],
        nu=case["nu"].to(torch.float32),
        nu_floor=case["nu_floor"].to(torch.float32),
        law="spalding",
        kappa=kappa,
        b=case["b"].to(torch.float32),
    )
    assert forced.dtype == torch.float32
    assert diagnostics["u_tau"].dtype == torch.float32
    assert torch.isfinite(forced).all()
    gradient = torch.autograd.grad(forced.square().sum(), kappa)[0]
    assert torch.isfinite(gradient)


def test_cli_check_accepts_fresh_serialized_evidence(result: dict, tmp_path) -> None:
    path = tmp_path / "results.json"
    path.write_text(probe.serialize(result), encoding="utf-8")
    assert probe.main(["--check", str(path)]) == 0


def test_cli_check_rejects_mutated_summary(result: dict, tmp_path) -> None:
    payload = json.loads(probe.serialize(result))
    payload["summary"]["max_nonzero_relative_error"] = 1.0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="summary"):
        probe.main(["--check", str(path)])


def test_cli_check_rejects_tampered_raw_gradient(result: dict, tmp_path) -> None:
    payload = json.loads(probe.serialize(result))
    payload["rows"][0]["gradients"]["kappa"]["ad"] = 0.0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="derived"):
        probe.main(["--check", str(path)])
