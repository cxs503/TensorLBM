"""Tests for the X88 inverse ITTC form-factor uncertainty audit."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x88_inverse_form_factor as x88  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TOOL = TOOLS / "x88_inverse_form_factor.py"


@pytest.fixture(scope="module")
def anchor() -> dict:
    return x88.load_anchor(REPO)


@pytest.fixture(scope="module")
def report() -> dict:
    return x88.build_report(REPO)


def test_anchor_is_loaded_from_frozen_repository_evidence(anchor: dict) -> None:
    assert anchor["Re_frozen"] == 11647000.0
    assert anchor["C_T_ref"] == 0.003142
    assert len(anchor["sources"]) == 2
    assert all(len(source["sha256"]) == 64 for source in anchor["sources"])
    assert all((REPO / source["path"]).is_file() for source in anchor["sources"])


def test_inverse_form_factor_matches_frozen_anchor(anchor: dict) -> None:
    value = x88.inverse_form_factor(anchor["Re_frozen"], anchor["C_T_ref"])
    assert value == pytest.approx(1.075256289784217, rel=1.0e-15)


def test_forward_inverse_roundtrip(anchor: dict) -> None:
    factor = x88.inverse_form_factor(anchor["Re_frozen"], anchor["C_T_ref"])
    ct_back = factor * x88.ittc1957_cf(anchor["Re_frozen"])
    assert abs(ct_back - anchor["C_T_ref"]) / anchor["C_T_ref"] <= 1.0e-12


def test_inverse_gradient_has_expected_positive_signs(anchor: dict) -> None:
    df_dre, df_dct = x88.inverse_gradient(anchor["Re_frozen"], anchor["C_T_ref"])
    assert df_dre > 0.0
    assert df_dct > 0.0


def test_gradient_matches_decimal_reference(anchor: dict) -> None:
    audit = x88._gradient_audit(anchor["Re_frozen"], anchor["C_T_ref"])
    assert audit["relative_errors"]["form_factor_decimal"] <= 1.0e-14
    assert audit["relative_errors"]["dform_dRe_decimal"] <= 1.0e-14
    assert audit["relative_errors"]["dform_dCT_decimal"] <= 1.0e-14


def test_gradient_matches_richardson_reference(anchor: dict) -> None:
    audit = x88._gradient_audit(anchor["Re_frozen"], anchor["C_T_ref"])
    assert audit["relative_errors"]["dform_dRe_richardson"] <= 1.0e-10
    assert audit["relative_errors"]["dform_dCT_richardson"] <= 1.0e-10
    assert audit["pass"] is True


def test_decimal_reference_rejects_low_precision(anchor: dict) -> None:
    with pytest.raises(ValueError):
        x88.decimal_reference(anchor["Re_frozen"], anchor["C_T_ref"], precision=49)


def test_richardson_rejects_zero_step() -> None:
    with pytest.raises(ValueError):
        x88.richardson_derivative(x88.ittc1957_cf, 1.0e7, relative_step=0.0)


@pytest.mark.parametrize("value", [True, "1e7", None, float("nan"), float("inf"), 0.0, -1.0, 100.0])
def test_invalid_reynolds_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        x88.ittc1957_cf(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, "0.003142", None, float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_ct_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        x88.inverse_form_factor(1.0e7, value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-0.1, 1.0, float("nan"), float("inf"), True, "0.1"])
def test_invalid_cv_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        x88.delta_method(1.0e7, 0.003142, cv=value, correlation=0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1.1, 1.1, float("nan"), float("inf"), True, "0.0"])
def test_invalid_correlation_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        x88.delta_method(1.0e7, 0.003142, cv=0.01, correlation=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, 9999, 10000.0, "10000"])
def test_invalid_sample_count_is_rejected(value: object) -> None:
    with pytest.raises(ValueError):
        x88._sample_count(value)  # type: ignore[arg-type]


def test_zero_uncertainty_is_zero(anchor: dict) -> None:
    result = x88.delta_method(anchor["Re_frozen"], anchor["C_T_ref"], cv=0.0, correlation=0.5)
    assert result["std"] == 0.0
    assert result["ci95_low"] == result["form_factor"]
    assert result["ci95_high"] == result["form_factor"]


def test_delta_std_matches_independent_one_percent_scenario(anchor: dict) -> None:
    result = x88.delta_method(anchor["Re_frozen"], anchor["C_T_ref"], cv=0.01, correlation=0.0)
    assert result["std_relative_pct"] == pytest.approx(1.0145906528629092, rel=1.0e-14)


def test_positive_correlation_increases_inverse_uncertainty(anchor: dict) -> None:
    negative = x88.delta_method(anchor["Re_frozen"], anchor["C_T_ref"], cv=0.01, correlation=-0.5)
    zero = x88.delta_method(anchor["Re_frozen"], anchor["C_T_ref"], cv=0.01, correlation=0.0)
    positive = x88.delta_method(anchor["Re_frozen"], anchor["C_T_ref"], cv=0.01, correlation=0.5)
    assert negative["std"] < zero["std"] < positive["std"]


def test_monte_carlo_is_deterministic(anchor: dict) -> None:
    normals = x88._standard_normals(10000, x88.DEFAULT_SEED)
    kwargs = {
        "cv": 0.01,
        "correlation": 0.0,
        "normals": normals,
    }
    first = x88.monte_carlo_case(anchor["Re_frozen"], anchor["C_T_ref"], **kwargs)
    second = x88.monte_carlo_case(anchor["Re_frozen"], anchor["C_T_ref"], **kwargs)
    assert first["mean"] == second["mean"]
    assert first["std"] == second["std"]
    assert first["samples"] == second["samples"]


def test_monte_carlo_roundtrip_is_machine_precision(anchor: dict) -> None:
    normals = x88._standard_normals(10000, x88.DEFAULT_SEED)
    result = x88.monte_carlo_case(
        anchor["Re_frozen"], anchor["C_T_ref"], cv=0.10, correlation=0.5, normals=normals
    )
    assert result["max_roundtrip_relative_error"] <= 1.0e-12


def test_report_pins_tool_and_baseline_sources(report: dict) -> None:
    provenance = report["provenance"]
    assert provenance["tool"]["path"] == "tools/suboff_accuracy/x88_inverse_form_factor.py"
    assert provenance["x56_baseline"]["path"] == "tools/suboff_accuracy/x56_ittc_adversarial.py"
    assert len(provenance["tool"]["sha256"]) == 64
    assert len(provenance["x56_baseline"]["sha256"]) == 64


def test_report_has_nine_predeclared_cases(report: dict) -> None:
    assert report["design"]["cv_grid"] == [0.01, 0.05, 0.1]
    assert report["design"]["correlation_grid"] == [-0.5, 0.0, 0.5]
    assert len(report["cases"]) == 9
    assert report["summary"]["case_count"] == 9
    assert report["summary"]["passed_cases"] == 9
    assert report["summary"]["overall_pass"] is True


def test_report_respects_all_frozen_thresholds(report: dict) -> None:
    summary = report["summary"]
    assert summary["max_gradient_relative_error"] <= 1.0e-10
    assert summary["max_monte_carlo_std_relative_difference"] <= 0.02
    assert 94.5 <= summary["coverage_min_pct"] <= summary["coverage_max_pct"] <= 95.5
    assert summary["max_sample_roundtrip_relative_error"] <= 1.0e-12
    assert summary["correlation_monotonic"] is True


def test_report_correlation_sign_is_monotonic(report: dict) -> None:
    for cv in x88.CV_GRID:
        rows = [row for row in report["cases"] if row["cv"] == cv]
        stds = [row["monte_carlo"]["std"] for row in rows]
        assert stds[0] < stds[1] < stds[2]


def test_report_has_no_physical_validation_claim(report: dict) -> None:
    assert report["physical_validation"] is False
    assert report["cfd_validation"] is False
    assert report["stationarity"] == "not_applicable_no_solver_run"
    assert "no force or area normalization" in report["ct_normalization"]


def test_x56_baseline_agrees(report: dict) -> None:
    baseline = report["anchor"]["x56_baseline"]
    assert baseline["pass"] is True
    assert baseline["form_factor_relative_difference"] <= 1.0e-12
    assert baseline["roundtrip_relative_error"] <= 1.0e-12


def test_report_is_strict_json_serializable(report: dict) -> None:
    payload = json.dumps(report, allow_nan=False)
    assert "NaN" not in payload
    assert "Infinity" not in payload


def test_markdown_contains_key_numbers_and_limitations(report: dict) -> None:
    markdown = x88.render_markdown(report)
    assert "1.075256289784217" in markdown
    assert "9" in markdown
    assert "not evaluated" in markdown
    assert "No field cloud" in markdown


def test_cli_build_and_check_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    base = [
        sys.executable,
        str(TOOL),
        "--repo-root",
        str(REPO),
        "--samples",
        str(x88.DEFAULT_SAMPLES),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
    ]
    built = subprocess.run(base, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    checked = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["overall_pass"] is True


def test_cli_check_detects_json_and_markdown_tampering(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    base = [
        sys.executable,
        str(TOOL),
        "--repo-root",
        str(REPO),
        "--samples",
        str(x88.DEFAULT_SAMPLES),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
    ]
    built = subprocess.run(base, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    payload["anchor"]["form_factor"] = 0.0
    output.write_text(json.dumps(payload), encoding="utf-8")
    checked_json = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked_json.returncode == 1
    markdown.write_text("tampered\n", encoding="utf-8")
    checked_markdown = subprocess.run(base + ["--check"], capture_output=True, text=True, check=False)
    assert checked_markdown.returncode == 1


def test_math_module_import_has_no_side_effects() -> None:
    assert math.isfinite(x88.ittc1957_cf(1.0e7))
