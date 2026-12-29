"""Invariant and regression tests for the wall-parameter AD probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.wall_model import bfl_wall_function_3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.theme_adapp_1229_1554_59_wall_param_probe import (
    BASELINE,
    CASES,
    LAWS,
    PARAMETERS,
    ad_gradient,
    build_case,
    central_difference,
    evaluate,
    main,
    run_probe,
    serialize,
)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_probe()


def _rows(
    result: dict, *, dtype: str | None = None, case: str | None = None, law: str | None = None
):
    return [
        row
        for row in result["rows"]
        if (dtype is None or row["dtype"] == dtype)
        and (case is None or row["case"] == case)
        and (law is None or row["wall_law"] == law)
    ]


def test_complete_cross_product_is_finite_nonzero_and_passes(result: dict) -> None:
    assert len(result["rows"]) == len(CASES) * len(LAWS) * len(PARAMETERS) * 2
    assert result["summary"]["rows"] == 32
    assert result["summary"]["passed"] == 32
    assert result["summary"]["failed"] == 0
    for row in result["rows"]:
        assert row["all_finite"]
        assert row["gradient_nonzero"]
        assert row["passed"]
        assert row["rel_err_ad_vs_fp64_fd"] <= row["tolerance"]


def test_fp64_ad_matches_closed_form_gradient_law(result: dict) -> None:
    rows = _rows(result, dtype="float64", case="flat_wall_stress", law="gradient")
    assert {row["parameter"] for row in rows} == set(PARAMETERS)
    for row in rows:
        assert row["rel_err_ad_vs_analytic"] <= 1.0e-12
        assert row["rel_err_ad_vs_fp64_fd"] <= 1.0e-6


def test_fp64_ad_matches_central_difference_for_every_case_and_law(result: dict) -> None:
    rows = _rows(result, dtype="float64")
    assert len(rows) == 16
    assert max(row["rel_err_ad_vs_fp64_fd"] for row in rows) <= 1.0e-6


def test_fp32_ad_uses_fp64_difference_reference(result: dict) -> None:
    rows = _rows(result, dtype="float32")
    assert len(rows) == 16
    assert max(row["rel_err_ad_vs_fp64_fd"] for row in rows) <= 1.0e-3
    assert max(row["rel_err_ad_vs_fp64_fd"] for row in rows) < 1.0e-6


def test_same_dtype_fp32_difference_is_resolution_limited(result: dict) -> None:
    rows = _rows(result, dtype="float32")
    errors = [
        abs(row["grad_ad"] - row["fd_same_dtype"]) / max(abs(row["grad_ad"]), 1.0e-300)
        for row in rows
    ]
    # This is intentionally not the acceptance reference: subtracting two
    # single-precision objectives loses digits for the weak wall parameters.
    assert max(errors) > 1.0e-3
    assert result["summary"]["max_same_dtype_fp32_fd_rel_err"] > 1.0e-3


@pytest.mark.parametrize("case_name", CASES)
def test_detached_parameter_tensors_preserve_production_forward_values(case_name: str) -> None:
    case = build_case(case_name, torch.float64)
    output, _, _ = evaluate(
        case,
        "gradient",
        "nu",
        BASELINE["nu"],
        dtype=torch.float64,
        requires_grad=False,
    )
    expected, _, _ = bfl_wall_function_3d(
        case["f"],
        case["f"],
        case["solid"],
        nu=BASELINE["nu"],
        fluid_boundary_mask=case["fluid_boundary_mask"],
        q_field=case["q_field"],
        y_val=BASELINE["y_val"],
        wall_law="gradient",
        near_mask=case["near"],
        apply_bfl=case["apply_bfl"],
        bfl_wall_mode=case["bfl_wall_mode"],
        wall_activation=1.0,
        wall_shear_activation=BASELINE["wall_shear_activation"],
        area_weight=torch.full(case["shape"], BASELINE["area_weight"], dtype=torch.float64),
        wall_normals=case["wall_normals"],
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize("case_name", CASES)
def test_area_weight_gradient_is_localized_to_near_wall_cells(case_name: str) -> None:
    case = build_case(case_name, torch.float64)
    area = torch.ones(case["shape"], dtype=torch.float64, requires_grad=True)
    output, _, _ = bfl_wall_function_3d(
        case["f"],
        case["f"],
        case["solid"],
        nu=BASELINE["nu"],
        fluid_boundary_mask=case["fluid_boundary_mask"],
        q_field=case["q_field"],
        y_val=BASELINE["y_val"],
        wall_law="gradient",
        near_mask=case["near"],
        apply_bfl=case["apply_bfl"],
        bfl_wall_mode=case["bfl_wall_mode"],
        wall_activation=1.0,
        wall_shear_activation=BASELINE["wall_shear_activation"],
        area_weight=area,
        wall_normals=case["wall_normals"],
    )
    from tensorlbm.d3q19 import C as C19

    c_x = C19[:, 0].to(dtype=torch.float64).view(19, 1, 1, 1)
    objective = ((output.to(torch.float64) - case["f"].to(torch.float64)) * c_x).sum()
    gradient = torch.autograd.grad(objective, area)[0]
    assert torch.count_nonzero(gradient[~case["near"]]) == 0
    active = gradient != 0.0
    assert int(active.sum()) > 0
    assert not bool(active[~case["near"]].any())
    assert torch.all(gradient[active] < 0.0)


def test_expected_parameter_signs(result: dict) -> None:
    expected = {
        "nu": -1,
        "y_val": 1,
        "wall_shear_activation": -1,
        "area_weight": -1,
    }
    for row in result["rows"]:
        assert row["grad_ad"] * expected[row["parameter"]] > 0.0


def test_invalid_wall_distance_and_activation_are_rejected() -> None:
    case = build_case("flat_wall_stress", torch.float64)
    common = dict(
        f=case["f"],
        f_prev=case["f"],
        solid=case["solid"],
        nu=BASELINE["nu"],
        fluid_boundary_mask=None,
        q_field=None,
        wall_law="gradient",
        near_mask=case["near"],
        apply_bfl=False,
    )
    with pytest.raises(ValueError, match="wall distance"):
        bfl_wall_function_3d(**common, y_val=0.0)
    with pytest.raises(ValueError, match="wall_shear_activation"):
        bfl_wall_function_3d(
            **common,
            y_val=BASELINE["y_val"],
            wall_shear_activation=1.1,
        )


def test_serialization_and_check_mode_are_deterministic(result: dict, tmp_path) -> None:
    payload = serialize(result)
    assert payload == serialize(json.loads(payload))
    path = tmp_path / "results.json"
    assert main(["--out", str(path)]) == 0
    assert path.read_text(encoding="utf-8") == payload
    assert main(["--out", str(path), "--check"]) == 0


def test_analytic_flat_gradient_gradients_equal_independent_quotient(result: dict) -> None:
    case = build_case("flat_wall_stress", torch.float64)
    for parameter in PARAMETERS:
        objective, gradient = ad_gradient(case, "gradient", parameter, dtype=torch.float64)
        plus, minus, fd = central_difference(
            case,
            "gradient",
            parameter,
            dtype=torch.float64,
            rel_step=1.0e-4,
        )
        assert objective == pytest.approx(
            -24.0 * BASELINE["nu"] * 0.05 / BASELINE["y_val"] * BASELINE["wall_shear_activation"],
            abs=1.0e-15,
        )
        assert plus != minus
        assert gradient == pytest.approx(fd, rel=1.0e-6)
