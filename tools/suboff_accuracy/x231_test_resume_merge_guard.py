from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x231_resume_merge_guard as x231


EVIDENCE_PATH = Path(__file__).resolve().parents[2] / "docs/suboff_accuracy/X231_resume_merge_audit.json"
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
SAME = EVIDENCE["inputs"]["same_resume"]
CROSS = EVIDENCE["inputs"]["cross_anchor"]


@pytest.mark.parametrize(
    "case", EVIDENCE["mutation_campaign"], ids=lambda case: case["name"]
)
def test_predeclared_mutation_is_rejected_by_strict_gate(case):
    assert case["legacy_accepted"] is True
    assert case["legacy_violation_count"] >= 1
    assert case["strict_rejected"] is True
    assert case["strict_error"]


@pytest.mark.parametrize(
    "case", EVIDENCE["legal_controls"], ids=lambda case: case["name"]
)
def test_legal_control_remains_accepted(case):
    assert case["strict_accepted"] is True
    assert case["errors"] == []
    assert case["n_samples"] == 4


def test_campaign_summary_is_exact():
    assert EVIDENCE["summary"] == {
        "mutation_total": 12,
        "legacy_false_accepts": 12,
        "strict_mutation_rejections": 12,
        "legal_control_total": 6,
        "strict_legal_control_accepts": 6,
        "same_resume_sample_count": 4,
        "same_resume_stored_Ct_cv_rel_diff_pct": 10.930467885117876,
        "cross_anchor_sample_count": 4,
        "cross_anchor_identity_mixed": True,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_same_resume_production_observation_is_reproduced():
    observed = EVIDENCE["same_resume"]["production_observation"]
    assert observed["steps"] == [1, 2, 3, 4]
    assert observed["n_samples"] == 4
    assert observed["stored_Ct_cv"] == 0.2374937365522972
    assert observed["series_mean_Ct_cv"] == 0.21409243202530356
    assert observed["stored_Ct_cv_rel_diff_pct"] == 10.930467885117876
    assert observed["stationarity_sample_count"] == 2


def test_safe_merge_recomputes_full_series_summary():
    merged, mode = x231.merge_resume_artifacts(
        SAME["previous"], SAME["raw_current"]
    )
    assert mode == "append_new_chunk"
    assert [row["step"] for row in merged["ct_time_series"]] == [1, 2, 3, 4]
    assert merged["result"]["Ct_cv"] == 0.21409243202530356
    assert merged["result"]["reference_error_pct"] == 6713.746547398624
    assert merged["result"]["drag_stationarity"]["sample_count"] == 4
    assert merged["result"]["steps_completed"] == 4
    assert merged["benchmark_meta"]["n_series_samples"] == 4


def test_legacy_merge_reproduces_same_resume_series():
    legacy = x231.legacy_merge(SAME["previous"], SAME["raw_current"])
    assert legacy["ct_time_series"] == SAME["production"]["ct_time_series"]
    assert x231.legacy_violations(SAME["previous"], legacy)


def test_stale_production_summary_is_rejected():
    errors = x231.validate_merged_artifact(
        SAME["previous"], SAME["raw_current"], SAME["production"]
    )
    assert "merged.result.Ct_cv is inconsistent" in errors
    assert "merged.result.drag_stationarity is inconsistent" in errors
    assert "merged.result.steps_completed is inconsistent" not in errors


def test_json_roundtrip_of_safe_merge_is_accepted():
    merged, _ = x231.merge_resume_artifacts(SAME["previous"], SAME["raw_current"])
    serialized = json.loads(json.dumps(merged))
    assert x231.validate_merged_artifact(
        SAME["previous"], SAME["raw_current"], serialized
    ) == []


def test_cross_anchor_production_is_identity_mixed():
    observed = EVIDENCE["cross_anchor"]["production_observation"]
    assert observed["steps"] == [1, 2, 1, 2]
    assert observed["previous_run_id"] == "S0-A1"
    assert observed["current_run_id"] == "S0-A3"
    assert observed["identity_mixed"] is True
    assert EVIDENCE["cross_anchor"]["strict_error"]


def test_legacy_merge_reproduces_cross_anchor_series():
    legacy = x231.legacy_merge(CROSS["previous"], CROSS["raw_current"])
    assert legacy["ct_time_series"] == CROSS["production"]["ct_time_series"]
    assert x231.legacy_violations(CROSS["previous"], legacy)


def test_validate_evidence_accepts_canonical():
    assert x231.validate_evidence(EVIDENCE) == []


def test_validate_evidence_rejects_summary_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["strict_mutation_rejections"] = 11
    assert x231.validate_evidence(changed)


def test_validate_evidence_rejects_source_hash_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["source_sha256"]["benchmarks/LBM-SUBOFF-BENCH/solver_run.py"] = "0" * 64
    assert x231.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key():
    changed = copy.deepcopy(EVIDENCE)
    changed["audit_note"] = "unbound claim"
    assert x231.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["inputs"]["same_resume"]["raw_current"]["ct_time_series"][0]["ct_cv"] += 1.0
    assert x231.validate_evidence(changed)


def test_series_rejects_boolean_step():
    series = copy.deepcopy(SAME["previous"]["ct_time_series"])
    series[0]["step"] = True
    with pytest.raises(ValueError):
        x231.validate_series(series, 1)


def test_series_rejects_nonfinite_value():
    series = copy.deepcopy(SAME["previous"]["ct_time_series"])
    series[0]["ct_cv"] = float("nan")
    with pytest.raises(ValueError):
        x231.validate_series(series, 1)


def test_series_rejects_missing_key():
    series = copy.deepcopy(SAME["previous"]["ct_time_series"])
    del series[0]["ct_cv_import"]
    with pytest.raises(ValueError):
        x231.validate_series(series, 1)


def test_runner_carried_prefix_mismatch_is_rejected():
    current = copy.deepcopy(SAME["production"])
    current["ct_time_series"][0]["ct_cv"] += 1.0
    with pytest.raises(ValueError, match="prefix"):
        x231.merge_resume_artifacts(SAME["previous"], current)


def test_fresh_rerun_is_not_a_continuation():
    with pytest.raises(ValueError, match="fresh rerun"):
        x231.merge_resume_artifacts(SAME["previous"], SAME["previous"])


def test_missing_identity_field_is_rejected():
    current = copy.deepcopy(SAME["raw_current"])
    del current["benchmark_meta"]["anchor"]
    with pytest.raises(ValueError, match="anchor"):
        x231.merge_resume_artifacts(SAME["previous"], current)


def test_extra_non_physics_metadata_is_accepted():
    current = copy.deepcopy(SAME["raw_current"])
    current["benchmark_meta"]["audit_note"] = "legal extra metadata"
    merged, mode = x231.merge_resume_artifacts(SAME["previous"], current)
    assert mode == "append_new_chunk"
    assert merged["benchmark_meta"]["audit_note"] == "legal extra metadata"


def test_summary_mean_uses_fsum():
    rows = SAME["production"]["ct_time_series"]
    expected = math.fsum(row["ct_cv"] for row in rows) / len(rows)
    merged, _ = x231.merge_resume_artifacts(SAME["previous"], SAME["raw_current"])
    assert merged["result"]["Ct_cv"] == expected


def test_schema_mismatch_is_rejected():
    current = copy.deepcopy(SAME["raw_current"])
    current["schema"] = "tensorlbm.suboff-wallmodel-les/v999"
    with pytest.raises(ValueError, match="schema"):
        x231.merge_resume_artifacts(SAME["previous"], current)


def test_reference_area_mismatch_is_rejected():
    current = copy.deepcopy(SAME["raw_current"])
    current["result"]["reference_area"] *= 2.0
    with pytest.raises(ValueError, match="reference_area"):
        x231.merge_resume_artifacts(SAME["previous"], current)


def test_result_reference_mismatch_is_rejected_even_if_metadata_matches():
    current = copy.deepcopy(SAME["raw_current"])
    current["result"]["ct_reference"] = 0.003667
    with pytest.raises(ValueError, match="ct_reference"):
        x231.merge_resume_artifacts(SAME["previous"], current)
