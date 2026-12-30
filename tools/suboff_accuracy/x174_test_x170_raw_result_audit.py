"""Invariant and mutation tests for the X174 X170 raw-artifact audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x174_x170_raw_result_audit.py"
SPEC = importlib.util.spec_from_file_location("x174_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.strict_load(audit.TARGET_PATH)


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.strict_load(audit.DEFAULT_OUTPUT)


def test_original_payload_passes_strict_gate(payload: dict) -> None:
    audit.validate_semantic_binding(payload)


def test_frozen_target_and_tool_hashes() -> None:
    assert audit._sha256_file(audit.TARGET_PATH) == audit.EXPECTED_TARGET_SHA256
    assert audit._sha256_file(audit.X170_TOOL) == audit.EXPECTED_X170_TOOL_SHA256


@pytest.mark.parametrize("mutation", audit.MUTATION_CLASSES)
def test_strict_gate_rejects_every_predeclared_mutation(payload: dict, mutation: str) -> None:
    mutated, raw_text = audit.apply_mutation(payload, mutation)
    with pytest.raises(audit.AuditError):
        candidate = audit.strict_load_text(raw_text) if raw_text is not None else mutated
        audit.validate_semantic_binding(candidate)


def test_duplicate_json_key_is_rejected() -> None:
    with pytest.raises(audit.AuditError, match="duplicate JSON key"):
        audit.strict_load_text('{"schema":"x170-fixed-re-ma/v1","schema":"forged"}')


def test_nonfinite_json_constant_is_rejected() -> None:
    with pytest.raises(audit.AuditError, match="non-finite JSON constant"):
        audit.strict_load_text('{"value":NaN}')


def test_overflow_json_number_is_rejected() -> None:
    with pytest.raises(audit.AuditError, match="non-finite JSON number"):
        audit.strict_load_text('{"value":1e999}')


def test_independent_recompute_is_within_declared_tolerance(payload: dict) -> None:
    result = audit.independent_recompute(payload)
    assert result["arms_recomputed"] == 12
    assert result["max_result_mean_abs_delta"] <= 1.0e-12
    assert result["max_momentum_identity_abs_delta"] <= 1.0e-12
    assert result["max_observer_difference_abs_delta_pct"] <= 1.0e-12
    assert result["max_wall_applicability_abs_delta"] <= 1.0e-12
    assert result["stationarity_exact_matches"] == 12
    assert result["wall_applicability_exact_matches"] == 12
    assert result["all_raw_force_channels_finite"] is True


def test_result_summaries_match_raw_force_means(payload: dict) -> None:
    for run in payload["runs"]:
        entries = run["artifact"]["ct_time_series"]
        result = run["artifact"]["result"]
        for result_key, entry_key in (
            ("Ct_cv", "ct_cv"),
            ("Ct_fric", "ct_fric"),
            ("Ct_wall_total", "ct_wall_total"),
        ):
            values = [float(entry[entry_key]) for entry in entries]
            assert math.isclose(
                float(result[result_key]),
                math.fsum(values) / len(values),
                rel_tol=1.0e-13,
                abs_tol=1.0e-15,
            )


def test_control_volume_momentum_identity_holds(payload: dict) -> None:
    for run in payload["runs"]:
        for entry in run["artifact"]["ct_time_series"]:
            expected = float(entry["ct_cv_import"]) - float(entry["ct_cv_change"])
            assert math.isclose(
                float(entry["ct_cv"]), expected, rel_tol=1.0e-12, abs_tol=1.0e-12
            )


def test_runner_stationarity_report_is_reproduced(payload: dict) -> None:
    for run in payload["runs"]:
        values = [float(entry["ct_cv"]) for entry in run["artifact"]["ct_time_series"]]
        expected = audit.assess_force_stationarity(
            values, block_size=max(1, len(values) // 8)
        ).to_dict()
        assert audit._match(run["artifact"]["result"]["drag_stationarity"], expected)


def test_wall_diagnostics_are_reproduced(payload: dict) -> None:
    for run in payload["runs"]:
        artifact = run["artifact"]
        expected = audit._expected_wall_applicability(artifact["y_plus_history"])
        recorded = artifact["result"]["wall_stress_applicability"]
        assert set(recorded) == set(expected)
        for key, value in expected.items():
            assert audit._close(recorded[key], value)


def test_raw_artifact_key_sets_are_exact(payload: dict) -> None:
    for run in payload["runs"]:
        artifact = run["artifact"]
        assert set(artifact) == audit.ARTIFACT_KEYS
        assert set(artifact["configuration"]) == audit.CONFIG_KEYS
        assert set(artifact["result"]) == audit.RESULT_KEYS
        assert set(artifact["y_plus_history"]) == audit.YPLUS_KEYS
        assert all(set(entry) == audit.CT_KEYS for entry in artifact["ct_time_series"])


def test_force_step_sequence_is_exact(payload: dict) -> None:
    for run in payload["runs"]:
        steps = [entry["step"] for entry in run["artifact"]["ct_time_series"]]
        assert steps == list(range(1, run["steps"] + 1))


def test_reference_fields_are_bound_to_zero_reference_micro_run(payload: dict) -> None:
    for run in payload["runs"]:
        result = run["artifact"]["result"]
        assert result["ct_reference"] == 0.0
        assert result["reference_error_pct"] is None


def test_positivity_limiter_diagnostic_is_frozen(payload: dict) -> None:
    for run in payload["runs"]:
        assert run["artifact"]["result"]["maximum_positivity_limited_fraction"] == 0.0


def test_wall_traction_scheme_is_frozen(payload: dict) -> None:
    for run in payload["runs"]:
        assert run["artifact"]["wall_traction_source_scheme"] == audit.EXPECTED_WALL_SCHEME


def test_mutation_campaign_reproduces_twelve_false_accepts(payload: dict) -> None:
    rows = audit.run_mutation_campaign(payload)
    assert len(rows) == 12
    assert all(row["x170_check_rc"] == 0 for row in rows)
    assert all(row["x170_check_accepted"] is True for row in rows)
    assert all(row["x174_strict_accepted"] is False for row in rows)
    assert all(row["x174_rejection_reason"] for row in rows)


def test_committed_campaign_matches_summary(evidence: dict) -> None:
    summary = evidence["summary"]
    assert summary["mutation_classes"] == 12
    assert summary["x170_mutations_accepted"] == 12
    assert summary["x174_mutations_rejected"] == 12
    assert summary["original_strict_accepted"] is True
    assert summary["prediction_confirmed"] is True


def test_rejection_reasons_are_specific(evidence: dict) -> None:
    rows = {row["mutation"]: row for row in evidence["mutation_campaign"]}
    assert "drag stationarity" in rows["raw_drag_stationarity_rebind"]["x174_rejection_reason"]
    assert "wall-stress applicability" in rows["raw_wall_stress_applicability_rebind"]["x174_rejection_reason"]
    assert "positivity-limiter" in rows["raw_positivity_limiter_rebind"]["x174_rejection_reason"]
    assert "reference fields" in rows["raw_reference_fields_rebind"]["x174_rejection_reason"]
    assert "y-plus" in rows["raw_y_plus_history_rebind"]["x174_rejection_reason"]
    assert "wall traction" in rows["wall_traction_source_scheme_rebind"]["x174_rejection_reason"]
    assert "momentum identity" in rows["raw_cv_import_channel_rebind"]["x174_rejection_reason"]
    assert "momentum identity" in rows["raw_cv_change_channel_rebind"]["x174_rejection_reason"]
    assert "step sequence" in rows["raw_force_step_sequence_rebind"]["x174_rejection_reason"]
    assert "duplicate JSON key" in rows["duplicate_json_key_injection"]["x174_rejection_reason"]


def test_markdown_is_reproducible(evidence: dict) -> None:
    assert audit.DEFAULT_MARKDOWN.read_text(encoding="utf-8") == audit.render_markdown(evidence)


def test_prereg_hash_is_bound(evidence: dict) -> None:
    assert evidence["prereg_sha256"] == audit._sha256_file(audit.PREREG_PATH)


def test_resources_record_no_solver_or_remote_work(evidence: dict) -> None:
    assert evidence["resources"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_disposition_requests_evidence_gate_changes(evidence: dict) -> None:
    assert evidence["disposition"] == "REQUEST_CHANGES_TO_EVIDENCE_GATE"
    assert evidence["summary"]["prediction_confirmed"] is True


def test_deepcopy_mutation_does_not_change_original(payload: dict) -> None:
    original = copy.deepcopy(payload)
    audit.apply_mutation(payload, "raw_cv_import_channel_rebind")
    assert payload == original


def test_serialized_evidence_contains_no_nonfinite_values(evidence: dict) -> None:
    text = json.dumps(evidence, allow_nan=False)
    assert "NaN" not in text
    assert "Infinity" not in text
