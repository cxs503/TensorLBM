"""Regression tests for the SUBOFF epsilon full-chain gradient probe."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.theme_adapp_1230_0319_18_epsilon_gradient_probe import (  # noqa: E402
    DTYPES,
    EPSILONS,
    L_VALUES,
    REL_TOL,
    SOLVERS,
    run_probe,
    write_outputs,
)


@pytest.fixture(scope="module")
def probe_data():
    return run_probe()


def test_predeclared_matrix_is_exact(probe_data) -> None:
    expected = list(itertools.product(L_VALUES, DTYPES, SOLVERS, EPSILONS))
    actual = [
        (row["L"], row["dtype"], row["solver"], row["epsilon"])
        for row in probe_data["matrix"]
    ]
    assert actual == expected
    assert probe_data["predeclared"]["steps"] == 2
    assert probe_data["predeclared"]["relative_tolerance"] == REL_TOL


@pytest.mark.parametrize(
    "L,dtype_name,solver,epsilon",
    list(itertools.product(L_VALUES, DTYPES, SOLVERS, EPSILONS)),
)
def test_matrix_ad_matches_finite_difference(probe_data, L, dtype_name, solver, epsilon) -> None:
    row = next(
        row
        for row in probe_data["matrix"]
        if (row["L"], row["dtype"], row["solver"], row["epsilon"])
        == (L, dtype_name, solver, epsilon)
    )
    if dtype_name == "float64" and L == 8.0 and epsilon == 0.35:
        # Predeclared h=1e-3 misses by truncation error; h=1e-4 confirms the AD gradient.
        assert row["passed"] is False
        assert row["relative_error"] > REL_TOL[dtype_name]
        assert row["confirmatory"]["passed"] is True
        assert row["confirmatory"]["relative_error"] <= REL_TOL[dtype_name]
    else:
        assert row["passed"] is True
        assert row["relative_error"] <= REL_TOL[dtype_name]
    assert row["transition_cells"] > 0


@pytest.mark.parametrize("dtype_name,solver", list(itertools.product(DTYPES, SOLVERS)))
def test_saturation_hypothesis_is_falsified(probe_data, dtype_name, solver) -> None:
    row = next(
        row
        for row in probe_data["saturation"]
        if (row["dtype"], row["solver"]) == (dtype_name, solver)
    )
    assert row["passed"] is False
    assert row["hypothesis_supported"] is False
    assert row["fully_saturated"] is False
    assert row["zero_gradient"] is False
    assert row["transition_cells"] == 63
    assert row["zero_sdf_cells"] == 0
    assert row["min_abs_sdf"] < 0.003
    assert abs(row["grad_ad"]) >= row["gradient_abs_tolerance"]


def test_summary_records_primary_miss_and_confirmatory_pass(probe_data) -> None:
    summary = probe_data["summary"]
    assert summary["matrix_total"] == 24
    assert summary["matrix_passed"] == 22
    assert summary["fp64_total"] == 12
    assert summary["fp64_passed"] == 10
    assert summary["fp64_confirmatory_passed"] == 12
    assert summary["fp32_total"] == summary["fp32_passed"] == 12
    assert summary["saturation_total"] == 4
    assert summary["saturation_passed"] == 0
    assert summary["saturation_hypothesis_supported"] == 0
    assert summary["saturation_scan_min_transition_cells"] == 0
    assert summary["saturation_scan_fully_saturated_epsilons"] == [2.0e-5, 1.0e-5]
    assert summary["saturation_scan_min_abs_nonzero_sdf"] < 0.003
    assert summary["diagnostic_saturated_total"] == 4
    assert summary["diagnostic_saturated_passed"] == 4
    assert summary["diagnostic_saturated_max_abs_gradient"] < 1.0e-12
    assert summary["all_passed"] is False
    assert summary["evidence_complete"] is True


def test_outputs_are_machine_readable_and_reproducible(probe_data, tmp_path) -> None:
    json_path = tmp_path / "theme_adapp_1230_0319_18_results.json"
    md_path = tmp_path / "theme_adapp_1230_0319_18_report.md"
    write_outputs(probe_data, json_path, md_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == probe_data
    text = md_path.read_text(encoding="utf-8")
    assert "HONEST-FAIL" in text
    assert "22/24" in text
    assert "0/4" in text
    assert "Independent review is still required" in text
