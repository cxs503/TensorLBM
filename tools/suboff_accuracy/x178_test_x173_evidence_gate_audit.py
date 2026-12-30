"""Tests for the X178 adversarial audit of the X173 evidence gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x173_x170_observable_audit as x173
from tools.suboff_accuracy import x178_x173_evidence_gate_audit as x178

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def canonical_bundle():
    return x178.load_canonical()


@pytest.fixture(scope="session")
def canonical(canonical_bundle):
    return canonical_bundle[0]


@pytest.fixture(scope="session")
def canonical_text(canonical_bundle):
    return canonical_bundle[1]


@pytest.fixture(scope="session")
def hashes(canonical_bundle):
    return canonical_bundle[2]


@pytest.fixture(scope="session")
def legacy_campaign(canonical):
    return x178.canonical_legacy_campaign(canonical)


@pytest.fixture(scope="session")
def campaign(canonical, canonical_text, legacy_campaign):
    return x178.run_campaign(canonical, canonical_text, legacy_campaign)


@pytest.fixture(scope="session")
def mutations(campaign):
    return campaign[0]


@pytest.fixture(scope="session")
def controls(campaign):
    return campaign[1]


@pytest.fixture(scope="session")
def recompute(canonical):
    return x178.independent_recompute(canonical)


@pytest.fixture(scope="session")
def evidence(canonical, canonical_text, hashes, mutations, controls, recompute):
    return x178.build_evidence(
        canonical,
        canonical_text,
        hashes,
        mutations,
        controls,
        recompute,
        created_at="2026-12-30T11:10:00+00:00",
    )


def test_canonical_hashes_are_frozen(hashes):
    assert hashes == x178.EXPECTED_HASHES


def test_canonical_evidence_passes_strict_parser(canonical, canonical_text):
    parsed = x178.strict_validate_text(canonical_text, canonical)
    assert x178.typed_equal(parsed, canonical)


def test_independent_recompute_covers_twelve_arms(recompute):
    assert recompute["arms_recomputed"] == 12
    assert len(recompute["arms"]) == 12


def test_independent_recompute_value_count(recompute):
    assert recompute["values_checked"] == 52


def test_independent_recompute_max_relative_difference(recompute):
    assert recompute["max_relative_difference"] <= 1.0e-12


def test_independent_recompute_checks_four_slopes(recompute):
    assert len(recompute["slope_relative_differences"]) == 4
    assert max(recompute["slope_relative_differences"]) <= 1.0e-12


def test_independent_recompute_does_not_call_x173_arm_helper(canonical, monkeypatch):
    def forbidden(_payload):
        raise AssertionError("X173 recompute helper must not be called")

    monkeypatch.setattr(x173, "recompute_arms", forbidden)
    result = x178.independent_recompute(canonical)
    assert result["arms_recomputed"] == 12


def test_campaign_has_twelve_mutations(mutations):
    assert len(mutations) == 12
    assert tuple(row["mutation"] for row in mutations) == x178.MUTATION_CLASSES


def test_x173_false_accepts_all_mutations(mutations):
    assert sum(row["x173_check_accepted"] for row in mutations) == 12
    assert all(row["x173_check_rc"] == 0 for row in mutations)


def test_x178_rejects_all_mutations(mutations):
    assert sum(not row["x178_strict_accepted"] for row in mutations) == 12
    assert all(row["x178_rejection_reason"] for row in mutations)


def test_campaign_has_four_legal_controls(controls):
    assert len(controls) == 4
    assert tuple(row["control"] for row in controls) == x178.LEGAL_CONTROLS


def test_both_gates_accept_legal_controls(controls):
    assert all(row["x173_check_accepted"] for row in controls)
    assert all(row["x178_strict_accepted"] for row in controls)


@pytest.mark.parametrize("name", x178.MUTATION_CLASSES)
def test_predeclared_mutation_is_legacy_accepted_and_strict_rejected(name, mutations):
    row = next(item for item in mutations if item["mutation"] == name)
    assert row["x173_check_accepted"] is True
    assert row["x178_strict_accepted"] is False
    assert row["x178_rejection_reason"]


@pytest.mark.parametrize("name", x178.LEGAL_CONTROLS)
def test_legal_control_is_accepted_by_both_gates(name, controls):
    row = next(item for item in controls if item["control"] == name)
    assert row["x173_check_accepted"] is True
    assert row["x178_strict_accepted"] is True
    assert row["x178_error"] == ""


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": 2}',
        '{"outer": {"a": 1, "a": 2}}',
        '{"a": 1, "a": 1}',
    ],
)
def test_strict_parser_rejects_duplicate_keys(text):
    with pytest.raises(x178.AuditError, match="duplicate JSON key"):
        x178.strict_json_loads(text)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_strict_parser_rejects_nonfinite_numbers(token):
    with pytest.raises(x178.AuditError, match="non-finite JSON"):
        x178.strict_json_loads('{"value": ' + token + "}")


def test_typed_equal_rejects_bool_int_coercion():
    assert not x178.typed_equal(False, 0)
    assert not x178.typed_equal(True, 1)


def test_typed_equal_rejects_int_float_coercion():
    assert not x178.typed_equal(12, 12.0)
    assert not x178.typed_equal({"L": 20}, {"L": 20.0})


def test_typed_equal_accepts_same_nested_types():
    assert x178.typed_equal({"a": [1, 2.0, False]}, {"a": [1, 2.0, False]})


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-30T11:10:00+00:00",
        "2026-12-30T11:10:00.123456Z",
    ],
)
def test_valid_utc_timestamp_is_accepted(value):
    x178.validate_created_at(value)


@pytest.mark.parametrize(
    "value",
    [
        "not-a-timestamp",
        123,
        None,
        "2026-12-30T11:10:00",
        "2026-12-30T12:10:00+01:00",
    ],
)
def test_invalid_or_non_utc_timestamp_is_rejected(value):
    with pytest.raises(x178.AuditError):
        x178.validate_created_at(value)


def test_whitespace_control_preserves_typed_value(canonical):
    text = x178.legal_control_text("whitespace_only", canonical, "unused")
    assert x178.typed_equal(x178.strict_json_loads(text), canonical)


def test_key_order_control_preserves_typed_value(canonical):
    text = x178.legal_control_text("key_order_only", canonical, "unused")
    assert x178.typed_equal(x178.strict_json_loads(text), canonical)


def test_unicode_escape_control_preserves_typed_value(canonical):
    text = x178.legal_control_text("unicode_escape_only", canonical, "unused")
    assert x178.typed_equal(x178.strict_json_loads(text), canonical)


def test_top_level_duplicate_mutator_changes_raw_text(canonical, canonical_text):
    mutated = x178._mutate_duplicate_top_level_key(canonical_text, canonical)
    assert mutated != canonical_text
    assert mutated.count('"schema":') == 2


def test_nested_duplicate_mutator_changes_raw_text(canonical, canonical_text):
    mutated = x178._mutate_duplicate_nested_key(canonical_text, canonical)
    assert mutated != canonical_text
    assert mutated.count('"run_id": "forged"') == 1


def test_int_to_float_mutator_changes_type(canonical, canonical_text):
    mutated = x178._mutate_int_to_float(canonical_text, canonical)
    assert json.loads(mutated)["summary"]["arms_recomputed"] == 12.0
    assert type(json.loads(mutated)["summary"]["arms_recomputed"]) is float


def test_bool_to_int_mutator_changes_type(canonical, canonical_text):
    mutated = x178._mutate_bool_to_int(canonical_text, canonical)
    assert json.loads(mutated)["summary"]["all_runs_stationary"] == 0
    assert type(json.loads(mutated)["summary"]["all_runs_stationary"]) is int


def test_evidence_schema_and_disposition(evidence):
    assert evidence["schema"] == x178.SCHEMA
    assert evidence["disposition"] == "REQUEST_CHANGES_TO_X173_EVIDENCE_PARSER"
    assert evidence["status"] == "待独立复核"


def test_findings_are_severity_ranked(evidence):
    assert [row["severity"] for row in evidence["findings"]] == [
        "BLOCKING",
        "HIGH",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]


def test_summary_counts(evidence):
    assert evidence["summary"] == {
        "mutation_classes": 12,
        "x173_false_accepts": 12,
        "x178_strict_rejections": 12,
        "legal_controls": 4,
        "x178_legal_accepts": 4,
        "campaign_passed": True,
        "independent_arms_recomputed": 12,
        "independent_max_relative_difference": 0.0,
    }


def test_target_hashes_are_bound(evidence):
    target = evidence["target"]
    assert target["artifact_sha256"] == x178.EXPECTED_HASHES["x173_json"]
    assert target["markdown_sha256"] == x178.EXPECTED_HASHES["x173_markdown"]
    assert target["prereg_sha256"] == x178.EXPECTED_HASHES["x173_prereg"]
    assert target["tool_sha256"] == x178.EXPECTED_HASHES["x173_tool"]


def test_markdown_contains_key_counts(evidence):
    text = x178.render_markdown(evidence)
    assert "X173 false accepts: **12/12**" in text
    assert "X178 strict rejections: **12/12**" in text
    assert "Legal controls accepted by X178: **4/4**" in text


def test_checks_not_run_are_explicit(evidence):
    assert "New solver or remote computation." in evidence["checks_not_run"]
    assert "Different-model independent review." in evidence["checks_not_run"]


def test_reference_qualification_disclaims_physical_accuracy(evidence):
    assert "not a physical accuracy validation" in evidence["reference_qualification"]


def test_prereg_mutation_list_matches_implementation():
    prereg = json.loads((ROOT / "docs/suboff_accuracy/X178_prereg.json").read_text())
    assert tuple(prereg["mutation_classes"]) == x178.MUTATION_CLASSES
    assert tuple(prereg["legal_controls"]) == x178.LEGAL_CONTROLS


def test_prereg_thresholds_match_implementation():
    prereg = json.loads((ROOT / "docs/suboff_accuracy/X178_prereg.json").read_text())
    assert prereg["thresholds"]["max_recompute_rel_diff"] == x178.MAX_RECOMPUTE_REL_DIFF
    assert prereg["thresholds"]["expected_x173_false_accepts"] == 12
    assert prereg["thresholds"]["expected_x178_strict_rejections"] == 12


def test_evidence_is_json_serializable_without_nan(evidence):
    encoded = json.dumps(evidence, allow_nan=False)
    assert encoded
    assert x178.typed_equal(x178.strict_json_loads(encoded), evidence)
