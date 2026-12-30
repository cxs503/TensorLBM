"""Regression tests for the X158 adversarial audit of X156."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x158_x156_repair_audit as x158  # noqa: E402


@pytest.fixture(scope="module")
def original():
    return x158.load_json(x158.REPO_ROOT / x158.ARTIFACT_REL)


@pytest.fixture(scope="module")
def repaired(original):
    return x158.reference_qualified_control(original)


@pytest.fixture(scope="module")
def evidence():
    return x158.build_evidence()


def test_defect_is_reproduced(evidence):
    assert evidence["summary"]["defect_reproduced"] is True
    assert evidence["summary"]["x156_false_accepts"] == 18
    assert evidence["summary"]["x158_strict_rejections"] == 18
    assert evidence["summary"]["controls_accepted"] is True


def test_x156_repaired_artifact_is_target_accepted_but_not_reference_qualified(evidence):
    row = evidence["x156_repaired_artifact"]
    assert row["x156_errors"] == []
    assert any("ct_reference" in error for error in row["x158_errors"])
    assert any("reference_error_pct" in error for error in row["x158_errors"])


def test_reference_values_are_exact(evidence):
    reference = evidence["reference"]
    assert reference["x156_repaired_ct_cv"] == pytest.approx(0.09648005418363108, rel=1.0e-15)
    assert reference["x156_repaired_ct_reference"] == pytest.approx(0.003667, rel=0.0, abs=0.0)
    assert reference["qualified_ct_reference"] == pytest.approx(0.002839277854784622, rel=0.0, abs=0.0)
    assert reference["x156_repaired_reference_error_pct"] == pytest.approx(2531.0350200063012, rel=1.0e-15)
    assert reference["qualified_reference_error_pct"] == pytest.approx(3298.049050431865, rel=1.0e-15)
    assert reference["error_delta_percentage_points"] == pytest.approx(767.0140304255638, rel=1.0e-15)


def test_independent_mean_matches_within_declared_tolerance(evidence):
    reference = evidence["reference"]
    assert reference["ct_relative_difference"] <= 1.0e-12
    assert reference["independent_full_series_ct_cv"] == pytest.approx(
        reference["x156_repaired_ct_cv"], rel=1.0e-12
    )
    assert reference["post_warmup_ct_cv"] == pytest.approx(0.06571920015332022, rel=1.0e-15)


def test_target_checks_only_two_of_eighteen_stationarity_fields(evidence):
    schema = evidence["stationarity_schema"]
    assert schema["expected_field_count"] == 18
    assert schema["x156_checked_field_count"] == 2
    assert schema["x156_checked_fields"] == ["mean", "sample_count"]
    assert len(schema["x156_unchecked_fields"]) == 16


@pytest.mark.parametrize("name", x158.MUTATIONS)
def test_predeclared_mutation_is_false_accepted_by_x156_and_rejected_by_x158(
    repaired, evidence, name
):
    mutated = x158.mutate_control(repaired, name)
    row = next(row for row in evidence["mutations"] if row["name"] == name)
    assert row["x156_accepted"] is True
    assert row["x158_rejected"] is True
    assert x158.validate_artifact(mutated)


def test_reference_qualified_control_is_accepted(repaired):
    assert x158.validate_artifact(repaired) == []


def test_harmless_top_level_metadata_is_accepted(repaired):
    control = copy.deepcopy(repaired)
    control["audit_note"] = "harmless metadata"
    assert x158.validate_artifact(control) == []


@pytest.mark.parametrize(
    "field",
    [
        "autocorrelation_standard_error_pct",
        "autocorrelation_zero_crossing_lag",
        "block_count",
        "block_means",
        "block_size",
        "confidence95_half_width_pct",
        "dominant_period_power_fraction",
        "dominant_period_steps",
        "effective_sample_count",
        "finite",
        "half_mean_drift_pct",
        "integrated_autocorrelation_time_steps",
        "linear_trend_pct",
        "mean",
        "relative_range_pct",
        "sample_count",
        "standard_error_pct",
        "sufficiently_sampled",
    ],
)
def test_every_stationarity_field_is_bound(repaired, field):
    mutated = copy.deepcopy(repaired)
    stationarity = mutated["result"]["drag_stationarity"]
    value = stationarity[field]
    if field in x158.BOOL_STATIONARITY_FIELDS:
        stationarity[field] = not value
    elif field == "block_means":
        stationarity[field] = [0.0] * len(value)
    elif value is None:
        stationarity[field] = 1
    elif type(value) is int:
        stationarity[field] = value + 1
    else:
        stationarity[field] = value + 1.0
    assert any(field in error for error in x158.validate_artifact(mutated))


@pytest.mark.parametrize("kind", ["duplicate_step", "step_gap", "bool_step", "nonfinite_force"])
def test_strict_series_validation_rejects_invalid_rows(original, kind):
    mutated = copy.deepcopy(original)
    if kind == "duplicate_step":
        mutated["ct_time_series"][1]["step"] = 1
    elif kind == "step_gap":
        mutated["ct_time_series"][1]["step"] = 3
    elif kind == "bool_step":
        mutated["ct_time_series"][0]["step"] = True
    else:
        mutated["ct_time_series"][0]["ct_cv"] = math.inf
    assert x158.validate_artifact(mutated)


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x158.load_json(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "1e999"])
def test_strict_json_rejects_nonfinite_numbers(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        x158.load_json(path)


def test_expected_identity_is_bound_to_case():
    assert x158.expected_identity() == {
        "run_id": "S0-A5",
        "anchor": "A5",
        "hull_type": "BARE_HULL",
        "hull_configuration": "S0",
        "mesh_source": "suboff",
    }


def test_cli_check_returns_expected_failure_code():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x158_x156_repair_audit.py", "--check"],
        cwd=x158.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["defect_reproduced"] is True


def test_cli_check_evidence_returns_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x158_x156_repair_audit.py", "--check-evidence"],
        cwd=x158.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["evidence_reproduces"] is True


def test_evidence_files_exist_and_are_bounded():
    for rel in (x158.EVIDENCE_REL, x158.MARKDOWN_REL):
        path = x158.REPO_ROOT / rel
        assert path.is_file()
        assert path.stat().st_size < 5_000_000


def test_evidence_binds_source_commits(evidence):
    assert evidence["input"]["artifact_source_commit"]
    assert evidence["input"]["target_source_commit"]
    assert len(evidence["input"]["artifact_sha256"]) == 64
    assert len(evidence["input"]["target_sha256"]) == 64
