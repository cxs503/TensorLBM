"""Contract tests for the independent mixed-VJP evidence audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO / "tools/theme_adapp_1230_0227_00_vjp_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_0227_00_vjp_audit", AUDIT_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)

ARCHIVED = REPO / "docs/theme-adapp-1229-1651-08_mixed_vjp/results.json"
SMOKE = REPO / "docs/theme-adapp-1229-1651-08_mixed_vjp/suboff_smoke.json"
TESTS = REPO / "docs/theme-adapp-1229-1651-08_mixed_vjp/test_evidence.json"
RESULTS = REPO / "docs/theme_adapp_1230_0227_00/results.json"
FRESH = REPO / "docs/theme_adapp_1230_0227_00/fresh_results.json"

MUTATIONS = [
    "M01_observed_reduction_drift",
    "M02_performance_flag_false",
    "M03_parity_flag_false",
    "M04_sample_count_drift",
    "M05_median_drift",
    "M06_total_identity_drift",
    "M07_nonfinite_sample",
    "M08_negative_sample",
    "M09_min_max_inversion",
    "M10_smoke_gradient_above_claim",
    "M11_gate_pass_false",
]


@pytest.fixture(scope="module")
def archived():
    return AUDIT.load_json_strict(ARCHIVED)


@pytest.fixture(scope="module")
def smoke():
    return AUDIT.load_json_strict(SMOKE)


def test_archived_bundle_recomputes_within_preregistered_tolerance(archived, smoke):
    validation = AUDIT.validate_bundle(
        archived,
        smoke,
        AUDIT.load_json_strict(TESTS),
        require_pass=True,
    )
    assert validation["ok"], validation["errors"]
    assert validation["raw_metric_samples"] == 63
    assert validation["summary_stats"] == 27
    assert validation["max_relative_difference"] <= AUDIT.REL_TOL


def test_behavior_probe_separates_actual_old_and_benchmark_legacy():
    probe = AUDIT.behavior_probe()
    assert probe["records"]["actual_preoptimization"]["double_backward_supported"] is False
    assert probe["records"]["benchmark_legacy"]["double_backward_supported"] is True
    assert probe["records"]["current_production"]["double_backward_supported"] is True
    assert probe["benchmark_legacy_behaviorally_equivalent"] is False
    assert all(row["first_order_bitwise_vs_old"] for row in probe["records"].values())


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_strict_gate_rejects_every_preregistered_mutation(mutation, archived, smoke):
    result = copy.deepcopy(archived)
    mutated_smoke = copy.deepcopy(smoke)
    AUDIT._apply_mutation(mutation, result, mutated_smoke)
    validation = AUDIT.validate_bundle(result, mutated_smoke, require_pass=True)
    assert not validation["ok"]
    assert validation["errors"]


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        AUDIT.load_json_strict(path)


def test_boolean_is_not_accepted_as_an_integer_count(archived):
    result = copy.deepcopy(archived)
    result["threads"] = True
    validation = AUDIT.validate_bundle(result, require_pass=True)
    assert not validation["ok"]
    assert any("threads must be a positive integer" in error for error in validation["errors"])


def test_nonfinite_gate_value_is_rejected(archived):
    result = copy.deepcopy(archived)
    result["gate"]["observed_reduction"] = float("inf")
    validation = AUDIT.validate_bundle(result, require_pass=True)
    assert not validation["ok"]
    assert any("non-finite or non-numeric" in error for error in validation["errors"])


def test_smoke_identity_is_recomputed_not_trusted(archived, smoke):
    mutated = copy.deepcopy(smoke)
    row = next(row for row in mutated["records"] if row["mode"] == "float32")
    row["cd_abs_error"] = 1.0
    validation = AUDIT.validate_bundle(archived, mutated, require_pass=True)
    assert not validation["ok"]
    assert any("cd_abs_error identity" in error for error in validation["errors"])


def test_completed_audit_artifact_binds_raw_evidence_and_mutations():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert payload["archived_recompute"]["validation"]["max_relative_difference"] <= AUDIT.REL_TOL
    assert payload["behavior"]["benchmark_legacy_behaviorally_equivalent"] is False
    assert payload["mutations"]["predeclared_mutations"] == 11
    assert payload["mutations"]["old_report_false_accepts"] >= 8
    assert payload["mutations"]["strict_rejections"] == 11
    assert all(row["strict_rejected"] for row in payload["mutations"]["records"])
    assert all(
        row["forward_bitwise"] and row["gradient_bitwise"]
        for row in payload["attribution"]["parity"].values()
    )


def test_fresh_benchmark_artifact_passes_strict_gate():
    assert FRESH.exists(), "fresh benchmark artifact is required"
    validation = AUDIT.validate_bundle(AUDIT.load_json_strict(FRESH), require_pass=True)
    assert validation["ok"], validation["errors"]
    assert validation["recomputed"]["gate"]["pass"] is True
