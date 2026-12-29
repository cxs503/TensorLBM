"""Tests for the X83 X48 normalization-contract adversarial audit."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x83_x48_normalization_audit as x83  # noqa: E402


@pytest.fixture(scope="module")
def contract() -> dict:
    return x83.load_contract()


@pytest.fixture(scope="module")
def report() -> dict:
    return x83.build_report()


def test_pinned_sources_and_four_real_baselines(report: dict) -> None:
    assert all(row["pass"] for row in report["pinned_files"])
    assert report["baseline"]["n_cases"] == 4
    assert report["baseline"]["all_pass"] is True
    assert report["baseline"]["max_ct_decimal_rel_err"] <= 1.0e-12
    assert report["baseline"]["max_cd_decimal_rel_err"] <= 1.0e-12
    assert report["baseline"]["max_area_ratio_decimal_rel_err"] <= 1.0e-12
    assert report["baseline"]["max_rerun_ct_rel_err"] == 0.0


@pytest.mark.parametrize("mutation_id", [item.mutation_id for item in x83.MUTATIONS])
def test_every_predeclared_mutation_is_false_pass_for_x48_and_rejected_by_x83(report: dict, mutation_id: str) -> None:
    row = next(item for item in report["mutations"] if item["mutation_id"] == mutation_id)
    assert row["n_cases"] == 4
    assert row["x48_false_pass_cases"] == 4
    assert row["x83_reject_cases"] == 4
    assert row["x83_crash_cases"] == 0
    assert all(case["x48_error"] is None for case in row["cases"])
    assert all(case["x83_error"] is None for case in row["cases"])
    assert all(case["x83_failed_checks"] for case in row["cases"])


def test_summary_exceeds_predeclared_thresholds(report: dict) -> None:
    summary = report["summary"]
    assert summary["n_mutations"] == 14
    assert summary["x48_false_pass_mutations"] == 14
    assert summary["coefficient_drift_mutations"] == 9
    assert summary["x83_reject_mutations"] == 14
    assert summary["x83_crash_cases"] == 0
    assert summary["expectations_met"] is True


def test_key_predicted_drifts_are_reproduced(report: dict) -> None:
    by_id = {row["mutation_id"]: row for row in report["mutations"]}
    assert by_id["u_in_x2"]["cases"][0]["ct_tail_rel_drift_pct"] == pytest.approx(-75.0, abs=1.0e-12)
    assert by_id["rho0_x2"]["cases"][0]["ct_tail_rel_drift_pct"] == pytest.approx(-50.0, abs=1.0e-12)
    assert by_id["r_over_l_x2"]["cases"][0]["cd_tail_rel_drift_pct"] == pytest.approx(-50.0, abs=1.0e-12)
    assert by_id["r_over_l_x2"]["cases"][0]["area_ratio_pi_dl_over_wsa_rel_drift_pct"] == pytest.approx(100.0, abs=1.0e-12)
    assert by_id["wsa_plus_1pct"]["cases"][0]["ct_tail_rel_drift_pct"] == pytest.approx(-0.9900990099010132, abs=1.0e-12)
    assert by_id["reference_length_plus_1pct"]["cases"][0]["ct_tail_rel_drift_pct"] == pytest.approx(2.01, abs=1.0e-12)
    assert by_id["L_plus_0p01"]["cases"][0]["ct_tail_rel_drift_pct"] == pytest.approx(-0.1664585645739458, abs=1.0e-12)


@pytest.mark.parametrize("value", [True, "0.06", None, float("nan"), float("inf")])
def test_non_strict_u_in_values_are_rejected(contract: dict, value: object) -> None:
    case = copy.deepcopy(contract["evidence"]["cases"][0])
    case["inputs"]["sres"]["u_in"] = value
    result = x83.validate_contract(case, contract["reference"], 1.0, contract)
    assert result["pass"] is False
    assert "u_in_is_strict_finite_number" in result["failed_checks"]


@pytest.mark.parametrize("value", [True, "1.0", None, float("nan"), float("inf")])
def test_non_strict_rho0_values_are_rejected(contract: dict, value: object) -> None:
    case = copy.deepcopy(contract["evidence"]["cases"][0])
    result = x83.validate_contract(case, contract["reference"], value, contract)
    assert result["pass"] is False
    assert "rho0_is_strict_finite_number" in result["failed_checks"]


def test_reference_source_identity_is_fail_closed(contract: dict) -> None:
    case = copy.deepcopy(contract["evidence"]["cases"][0])
    sources = copy.deepcopy(contract["reference"].sources)
    sources["wsa_m2"]["sha256"] = "0" * 64
    reference = x83._mutate_reference(contract["reference"], sources=sources)
    result = x83.validate_contract(case, reference, 1.0, contract)
    assert result["pass"] is False
    assert "reference_sources_match_pinned_identity" in result["failed_checks"]


def test_report_is_deterministic(report: dict) -> None:
    assert x83.build_report() == report
    json.dumps(report, allow_nan=False)


def test_cli_writes_and_checks_deterministic_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "evidence.md"
    args = ["--output", str(output), "--markdown", str(markdown)]
    assert x83.main(args) == 0
    capsys.readouterr()
    assert x83.main(args + ["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["check_pass"] is True
    assert summary["summary"]["expectations_met"] is True
    assert output.is_file() and markdown.is_file()


def test_markdown_contains_no_absolute_workspace_paths(report: dict) -> None:
    markdown = x83.build_markdown(report)
    assert str(x83.REPO_ROOT) not in markdown
    assert "/root/" not in markdown
    assert "14/14" in markdown
    assert "0.990099010" in markdown
