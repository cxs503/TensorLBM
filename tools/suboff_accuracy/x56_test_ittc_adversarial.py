"""Tests for the X56 ITTC-1957 adversarial conversion audit."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x11_ittc_conversion as legacy
from tools.suboff_accuracy import x56_ittc_adversarial as x56

REPO = Path(__file__).resolve().parents[2]
TOOL = Path(__file__).with_name("x56_ittc_adversarial.py")


def test_main_anchor_matches_frozen_values() -> None:
    report = x56.build_report(REPO)
    anchor = report["anchor"]
    assert anchor["Re_frozen"] == 11647000.0
    assert anchor["one_plus_k"] == 1.075
    assert anchor["C_F"] == pytest.approx(0.0029220940438586395, rel=0.0, abs=1e-18)
    assert anchor["C_T"] == pytest.approx(0.0031412510971480373, rel=0.0, abs=1e-18)


def test_main_anchor_decimal_cf_error() -> None:
    report = x56.build_report(REPO)
    assert report["anchor"]["C_F_relative_error"] <= 1e-14


def test_main_anchor_decimal_ct_error() -> None:
    report = x56.build_report(REPO)
    assert report["anchor"]["C_T_relative_error"] <= 1e-14


def test_main_anchor_decimal_derivative_error() -> None:
    report = x56.build_report(REPO)
    assert report["anchor"]["dC_F_dRe_relative_error"] <= 1e-14


def test_main_anchor_reference_error_is_below_strict_gate() -> None:
    report = x56.build_report(REPO)
    assert report["anchor"]["absolute_error_pct"] < 0.03
    assert report["anchor"]["within_3pct"] is True
    assert report["anchor"]["within_5pct"] is True


@pytest.mark.parametrize("reynolds", x56.RE_GRID)
def test_grid_cf_matches_decimal(reynolds: float) -> None:
    reference = x56.decimal_reference(reynolds)["C_F"]
    error = x56._relative_error(x56.ittc1957_cf(reynolds), reference)
    assert error <= 1e-14


@pytest.mark.parametrize("reynolds", x56.RE_GRID)
def test_grid_derivative_matches_decimal(reynolds: float) -> None:
    reference = x56.decimal_reference(reynolds)["dC_F_dRe"]
    error = x56._relative_error(x56.ittc1957_cf_derivative(reynolds), reference)
    assert error <= 1e-14


@pytest.mark.parametrize("reynolds", x56.RE_GRID)
def test_grid_derivative_matches_richardson(reynolds: float) -> None:
    analytic = x56.ittc1957_cf_derivative(reynolds)
    numeric = x56.richardson_derivative(x56.ittc1957_cf, reynolds)
    assert abs(analytic - numeric) / abs(analytic) <= 1e-10


@pytest.mark.parametrize("name,reynolds,factor", x56.INVALID_CASES)
def test_strict_gate_rejects_invalid_inputs(name: str, reynolds: float, factor: float) -> None:
    with pytest.raises(ValueError):
        x56.total_coefficient(reynolds, factor)


def test_strict_gate_rejects_all_eight_cases() -> None:
    audit = x56.audit_strict_invalid_inputs()
    assert audit["case_count"] == 8
    assert audit["rejected_count"] == 8
    assert audit["pass"] is True


def test_legacy_audit_reproduces_at_least_six_escapes() -> None:
    audit = x56.audit_legacy_invalid_inputs()
    assert audit["case_count"] == 8
    assert audit["escape_count"] >= 6
    assert audit["pass"] is True


def test_legacy_nan_reynolds_escapes() -> None:
    value = legacy.compute_ct(legacy.ittcf1957_cf(float("nan")), 1.075)
    assert math.isnan(value)


def test_legacy_positive_inf_reynolds_escapes() -> None:
    value = legacy.compute_ct(legacy.ittcf1957_cf(float("inf")), 1.075)
    assert value == 0.0


def test_legacy_reynolds_below_domain_escapes() -> None:
    value = legacy.compute_ct(legacy.ittcf1957_cf(1.0), 1.075)
    assert math.isfinite(value)
    assert value > 0.0


def test_legacy_singularity_raises_non_value_error() -> None:
    with pytest.raises(ZeroDivisionError):
        legacy.ittcf1957_cf(100.0)


def test_legacy_zero_form_factor_escapes() -> None:
    assert legacy.compute_ct(0.0029220940438586395, 0.0) == 0.0


def test_legacy_negative_form_factor_escapes() -> None:
    assert legacy.compute_ct(0.0029220940438586395, -1.0) < 0.0


def test_legacy_nan_form_factor_escapes() -> None:
    assert math.isnan(legacy.compute_ct(0.0029220940438586395, float("nan")))


def test_legacy_inf_form_factor_escapes() -> None:
    assert math.isinf(legacy.compute_ct(0.0029220940438586395, float("inf")))


@pytest.mark.parametrize("correlation", [-1.0, 0.0, 1.0])
def test_covariance_propagation_matches_decimal(correlation: float) -> None:
    audit = x56._covariance_audit(11647000.0, 1.075)
    row = next(item for item in audit["rows"] if item["correlation"] == correlation)
    assert row["relative_error"] <= 1e-14
    assert row["pass"] is True


def test_covariance_audit_passes_all_three_cases() -> None:
    assert x56._covariance_audit(11647000.0, 1.075)["pass"] is True


def test_negative_correlation_increases_uncertainty_for_opposite_derivative_signs() -> None:
    negative = x56.propagate_total_uncertainty(
        11647000.0, 1.075, re_std=116470.0, one_plus_k_std=0.01075, correlation=-1.0
    )
    independent = x56.propagate_total_uncertainty(
        11647000.0, 1.075, re_std=116470.0, one_plus_k_std=0.01075, correlation=0.0
    )
    assert negative["C_T_std"] > independent["C_T_std"]


def test_positive_correlation_reduces_uncertainty_for_opposite_derivative_signs() -> None:
    positive = x56.propagate_total_uncertainty(
        11647000.0, 1.075, re_std=116470.0, one_plus_k_std=0.01075, correlation=1.0
    )
    independent = x56.propagate_total_uncertainty(
        11647000.0, 1.075, re_std=116470.0, one_plus_k_std=0.01075, correlation=0.0
    )
    assert positive["C_T_std"] < independent["C_T_std"]


@pytest.mark.parametrize("correlation", [-1.0001, 1.0001, float("nan"), float("inf"), -float("inf")])
def test_invalid_correlation_is_rejected(correlation: float) -> None:
    with pytest.raises(ValueError):
        x56.propagate_total_uncertainty(1e7, correlation=correlation)


@pytest.mark.parametrize("keyword", ["re_std", "one_plus_k_std"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_standard_uncertainty_is_rejected(keyword: str, value: float) -> None:
    with pytest.raises(ValueError):
        x56.propagate_total_uncertainty(1e7, **{keyword: value})


def test_zero_uncertainty_is_zero() -> None:
    result = x56.propagate_total_uncertainty(11647000.0)
    assert result["C_T_std"] == 0.0
    assert result["C_T_ci95_half_width"] == 0.0


def test_uncertainty_scales_linearly() -> None:
    one = x56.propagate_total_uncertainty(11647000.0, re_std=116470.0)
    two = x56.propagate_total_uncertainty(11647000.0, re_std=232940.0)
    assert two["C_T_std"] == pytest.approx(2.0 * one["C_T_std"], rel=1e-15)


def test_total_coefficient_is_linear_in_form_factor() -> None:
    cf = x56.ittc1957_cf(11647000.0)
    assert x56.total_coefficient(11647000.0, 1.0) == cf
    assert x56.total_coefficient(11647000.0, 2.0) == 2.0 * cf


def test_implied_form_factor_round_trip() -> None:
    ct = x56.total_coefficient(11647000.0, 1.075)
    assert x56.implied_one_plus_k(11647000.0, ct) == pytest.approx(1.075, rel=1e-15)


def test_reynolds_domain_boundary_is_exclusive() -> None:
    with pytest.raises(ValueError):
        x56.ittc1957_cf(100.0)
    assert x56.ittc1957_cf(100.0000001) > 0.0


def test_decimal_precision_guard() -> None:
    with pytest.raises(ValueError):
        x56.decimal_reference(1e7, precision=49)


def test_richardson_rejects_zero_step() -> None:
    with pytest.raises(ValueError):
        x56.richardson_derivative(x56.ittc1957_cf, 1e7, relative_step=0.0)


def test_report_has_no_physical_validation_claim() -> None:
    report = x56.build_report(REPO)
    assert report["physical_validation"] is False
    assert report["cfd_validation"] is False
    assert report["stationarity"] == "not_applicable_no_solver_run"


def test_report_all_checks_pass() -> None:
    report = x56.build_report(REPO)
    assert report["overall_pass"] is True
    assert all(report["checks"].values())


def test_report_is_strict_json_serializable() -> None:
    report = x56.build_report(REPO)
    payload = json.dumps(report, allow_nan=False)
    assert "NaN" in payload
    assert "Infinity" in payload


def test_anchor_sources_exist() -> None:
    report = x56.build_report(REPO)
    for source in report["anchor"]["sources"]:
        assert (REPO / source).is_file()


def test_markdown_contains_key_numbers_and_limitations() -> None:
    report = x56.build_report(REPO)
    markdown = x56.render_markdown(report)
    assert "0.0031412510971480373" in markdown
    assert "7/8" in markdown
    assert "8/8" in markdown
    assert "not CFD or physical validation" in markdown


def test_cli_build_and_check_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    base = [sys.executable, str(TOOL), "--output", str(output), "--markdown", str(markdown)]
    built = subprocess.run(base, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    checked = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["overall_pass"] is True


def test_cli_check_detects_json_tampering(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    base = [sys.executable, str(TOOL), "--output", str(output), "--markdown", str(markdown)]
    assert subprocess.run(base, capture_output=True, text=True, check=False).returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload["anchor"]["C_T"] = 0.0
    output.write_text(json.dumps(payload), encoding="utf-8")
    checked = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked.returncode == 1


def test_cli_check_detects_markdown_tampering(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    base = [sys.executable, str(TOOL), "--output", str(output), "--markdown", str(markdown)]
    assert subprocess.run(base, capture_output=True, text=True, check=False).returncode == 0
    markdown.write_text("tampered\n", encoding="utf-8")
    checked = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked.returncode == 1
