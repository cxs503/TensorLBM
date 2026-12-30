from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

import x166_x146_adversarial_audit as audit


@pytest.fixture(scope="module")
def target_payload() -> dict:
    return audit.strict_json_load(audit.TARGET_JSON)


@pytest.fixture(scope="module")
def audit_payload(target_payload: dict) -> dict:
    return audit.build_audit_payload(target_payload)


def test_reviewed_target_hashes() -> None:
    assert audit.verify_target_files() == audit.EXPECTED_TARGET_FILES


def test_strict_gate_accepts_original(target_payload: dict) -> None:
    audit.strict_validate_payload(target_payload)


def test_old_gate_accepts_original(target_payload: dict) -> None:
    audit.target.validate_payload(target_payload)


@pytest.mark.parametrize("control", audit.legal_controls(audit.strict_json_load(audit.TARGET_JSON)), ids=lambda row: row["id"])
def test_strict_gate_accepts_legal_controls(control: dict) -> None:
    audit.strict_validate_payload(control["payload"])


@pytest.mark.parametrize("mutation", audit.MUTATIONS, ids=lambda row: row["id"])
def test_x146_false_accepts_predeclared_mutation(target_payload: dict, mutation: dict) -> None:
    altered = copy.deepcopy(target_payload)
    mutation["apply"](altered)
    audit.target.validate_payload(altered)


@pytest.mark.parametrize("mutation", audit.MUTATIONS, ids=lambda row: row["id"])
def test_x166_rejects_predeclared_mutation(target_payload: dict, mutation: dict) -> None:
    altered = copy.deepcopy(target_payload)
    mutation["apply"](altered)
    with pytest.raises(ValueError):
        audit.strict_validate_payload(altered)


def test_mutation_summary(audit_payload: dict) -> None:
    mut = audit_payload["mutation_audit"]
    assert mut["predeclared_mutations"] == 18
    assert mut["x146_false_accepts"] == 18
    assert mut["x166_rejections"] == 18
    assert mut["x166_legal_control_accepts"] == 3
    assert mut["legal_controls"] == 3


def test_independent_recomputation_is_exact(audit_payload: dict) -> None:
    rec = audit_payload["independent_recomputation"]
    assert rec["max_run_mean_abs_delta"] == 0.0
    assert rec["max_force_abs_delta"] == 0.0
    assert rec["max_stationarity_abs_delta"] == 0.0
    assert rec["max_comparison_abs_delta"] == 0.0


def test_all_runs_and_comparisons_recomputed(audit_payload: dict) -> None:
    rec = audit_payload["independent_recomputation"]
    assert len(rec["runs"]) == 10
    assert len(rec["comparisons"]) == 4
    assert all(row["classification_match"] for row in rec["comparisons"])
    assert all(row["stationarity_reasons_match"] for row in rec["runs"])


def test_baseline_repeats_bitwise(audit_payload: dict) -> None:
    rows = audit_payload["independent_recomputation"]["baseline_repeats"]
    assert len(rows) == 2
    assert all(row["ct_bitwise_identical"] and row["force_bitwise_identical"] for row in rows)


def test_trend_prediction_reproduced(audit_payload: dict) -> None:
    rec = audit_payload["independent_recomputation"]
    assert rec["max_trend_relative_difference"] == pytest.approx(audit.EXPECTED_TREND_MAX_REL_DIFF, rel=0.0, abs=1.0e-15)
    assert rec["max_trend_relative_difference"] == pytest.approx(0.10362059939786697, rel=0.0, abs=1.0e-15)


def test_trend_classification_unchanged(audit_payload: dict) -> None:
    rec = audit_payload["independent_recomputation"]
    assert rec["classification_changes"] == 0
    assert rec["all_runs_nonstationary"] is True
    assert all(not row["x146_stationary"] and not row["x59_stationary"] for row in rec["trend_comparison"])


def test_protocol_assessor_agrees_on_nonstationary_labels(target_payload: dict) -> None:
    for run in target_payload["runs"]:
        result = audit.protocol.assess_stationarity(
            run["ct_series"],
            total_steps=60,
            warmup_steps=0,
            flow_through_steps=2.0 * run["L"] / 0.06,
        )
        assert result["stationary"] is False


def test_findings_are_severity_ranked(audit_payload: dict) -> None:
    findings = audit_payload["findings"]
    assert [row["id"] for row in findings] == ["X166-F1", "X166-F2", "X166-F3", "X166-F4"]
    assert [row["severity"] for row in findings] == ["high", "medium", "medium", "medium"]


def test_disposition(audit_payload: dict) -> None:
    assert audit_payload["disposition"] == "request_changes_to_X146_evidence_gate_and_stationarity_metric"


def test_markdown_deterministic(audit_payload: dict) -> None:
    assert audit.render_markdown(audit_payload) == audit.render_markdown(copy.deepcopy(audit_payload))


def test_checked_in_markdown_matches(audit_payload: dict) -> None:
    assert audit.AUDIT_MD.read_text(encoding="utf-8") == audit.render_markdown(audit_payload)


def test_checked_in_json_matches_fresh(target_payload: dict, audit_payload: dict) -> None:
    assert audit.strict_json_load(audit.AUDIT_JSON) == audit_payload


def test_duplicate_json_keys_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"a": 1, "a": 2}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_rejected(token: str) -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"a": ' + token + '}')


def test_typed_equality_rejects_bool_int_coercion() -> None:
    assert audit._typed_equal(True, 1) is False
    assert audit._typed_equal(1, 1.0) is False
    assert audit._typed_equal([1, True], [1, 1]) is False


def test_strict_gate_rejects_extra_run_key(target_payload: dict) -> None:
    altered = copy.deepcopy(target_payload)
    altered["runs"][0]["extra"] = "forged"
    with pytest.raises(ValueError):
        audit.strict_validate_payload(altered)


def test_strict_gate_rejects_wrong_source_commit(target_payload: dict) -> None:
    altered = copy.deepcopy(target_payload)
    altered["runs"][0]["source_commit"] = "0" * 40
    with pytest.raises(ValueError):
        audit.strict_validate_payload(altered)


def test_strict_gate_rejects_coherent_timing_change(target_payload: dict) -> None:
    altered = copy.deepcopy(target_payload)
    altered["runs"][0]["wall_s"] *= 2.0
    altered["runs"][0]["s_per_step"] *= 2.0
    with pytest.raises(ValueError):
        audit.strict_validate_payload(altered)


def test_strict_gate_rejects_coherent_force_change(target_payload: dict) -> None:
    altered = copy.deepcopy(target_payload)
    audit._mutate_denominator(altered)
    with pytest.raises(ValueError):
        audit.strict_validate_payload(altered)


def test_target_defect_mode_returns_nonzero(target_payload: dict) -> None:
    assert audit.main(["--check-target"]) == 1


def test_check_mode_returns_zero(target_payload: dict) -> None:
    assert audit.main(["--check"]) == 0


def test_figure_renders(audit_payload: dict, tmp_path: Path) -> None:
    path = tmp_path / "x166.png"
    audit.render_figure(audit_payload, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 10_000


def test_prereg_snapshot_is_bound() -> None:
    prereg = audit.strict_json_load(audit.PREREG_SNAPSHOT)
    assert prereg["lane"] == "X166"
    assert prereg["kind"] == "audit"
    assert prereg["resource_budget"]["remote_jobs"] == 0
    assert prereg["resource_budget"]["gpu_jobs"] == 0


def test_no_main_anchor_accuracy_claim(audit_payload: dict) -> None:
    text = audit.render_markdown(audit_payload)
    assert "not evaluated" in text
    assert "pending independent verification" in text
    assert "77.782779%" in text


def test_scope_resource_accounting(audit_payload: dict) -> None:
    scope = audit_payload["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
