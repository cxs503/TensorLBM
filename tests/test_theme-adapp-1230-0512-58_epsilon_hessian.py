"""Regression tests for the SUBOFF full-chain epsilon Hessian probe."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-0512-58_epsilon_hessian_probe.py"
SPEC = importlib.util.spec_from_file_location("epsilon_hessian_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture(scope="module")
def probe_data():
    return probe.run_probe()


def test_predeclared_matrix_is_exact(probe_data) -> None:
    expected = list(itertools.product(probe.L_VALUES, probe.SOLVERS, probe.EPSILONS))
    actual = [(row["L"], row["solver"], row["epsilon"]) for row in probe_data["matrix"]]
    assert actual == expected
    assert probe_data["predeclared"]["dtype"] == "float64"
    assert probe_data["predeclared"]["steps"] == 2
    assert probe_data["predeclared"]["fd_h"] == probe.FD_H
    assert probe_data["predeclared"]["relative_tolerance"] == probe.REL_TOL


@pytest.mark.parametrize(
    "L,solver,epsilon",
    list(itertools.product(probe.L_VALUES, probe.SOLVERS, probe.EPSILONS)),
)
def test_hvp_matches_gradient_central_difference(probe_data, L, solver, epsilon) -> None:
    row = next(
        row
        for row in probe_data["matrix"]
        if (row["L"], row["solver"], row["epsilon"]) == (L, solver, epsilon)
    )
    assert row["fd_reference"] == "central_difference_of_first_order_ad_gradient"
    assert row["fd_h"] == probe.FD_H
    assert row["fd_hvp"] == pytest.approx(
        (row["gradient_plus"] - row["gradient_minus"]) / (2.0 * probe.FD_H), rel=1.0e-14
    )
    assert row["finite"] is True
    assert row["nonzero"] is True
    assert abs(row["hvp"]) > probe.MIN_ABS_HVP
    assert row["relative_error"] <= probe.REL_TOL
    assert row["passed"] is True


def test_gemm_and_eager_derivatives_are_parity_controls(probe_data) -> None:
    expected = list(itertools.product(probe.L_VALUES, probe.EPSILONS))
    actual = [(row["L"], row["epsilon"]) for row in probe_data["solver_parity"]]
    assert actual == expected
    for row in probe_data["solver_parity"]:
        assert set(row["relative_errors"]) == {"loss", "gradient", "hvp"}
        assert row["max_relative_error"] <= probe.SOLVER_REL_TOL
        assert row["passed"] is True


def test_summary_is_complete_and_nonvacuous(probe_data) -> None:
    summary = probe_data["summary"]
    assert summary["matrix_total"] == 12
    assert summary["matrix_passed"] == 12
    assert summary["solver_parity_total"] == 6
    assert summary["solver_parity_passed"] == 6
    assert summary["max_relative_error"] <= probe.REL_TOL
    assert summary["min_abs_hvp"] > probe.MIN_ABS_HVP
    assert summary["positive_hvp_count"] + summary["negative_hvp_count"] == 12
    assert summary["zero_hvp_count"] == 0
    assert summary["all_passed"] is True
    assert summary["evidence_complete"] is True
    assert probe_data["scope"]["engineering_acceptance"] is False
    assert probe_data["scope"]["independent_review"] == "pending"


def test_outputs_round_trip_and_preserve_scope(probe_data, tmp_path) -> None:
    json_path = tmp_path / "results.json"
    markdown_path = tmp_path / "report.md"
    probe.write_outputs(probe_data, json_path, markdown_path)
    assert json.loads(json_path.read_text(encoding="utf-8")) == probe_data
    text = markdown_path.read_text(encoding="utf-8")
    assert "12/12" in text
    assert "6/6" in text
    assert "Independent review is pending" in text
    assert "do not grant engineering acceptance" in text
