"""Regression tests for the X194 adversarial audit of the X191 evidence gate."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x194_x191_prereg_audit as x  # noqa: E402


@pytest.fixture(scope="module")
def payload() -> dict:
    return x.build_payload("2026-12-30T13:20:00+00:00")


@pytest.fixture(scope="module")
def prereg() -> dict:
    return x._strict_json_load(x.TARGET_PREREG)


def test_target_false_accepts_are_exactly_the_predeclared_set(payload: dict) -> None:
    rows = payload["mutation_campaign"]
    assert tuple(row["id"] for row in rows) == x.MUTATION_NAMES
    assert len(rows) == 12
    assert all(row["target_accepted"] is True for row in rows)
    assert all(row["target_error"] is None for row in rows)


def test_strict_gate_rejects_every_predeclared_mutation(payload: dict) -> None:
    rows = payload["mutation_campaign"]
    assert all(row["strict_accepted"] is False for row in rows)
    assert all(row["strict_error"] for row in rows)


@pytest.mark.parametrize("index", range(12))
def test_each_mutation_has_a_specific_strict_rejection(payload: dict, index: int) -> None:
    row = payload["mutation_campaign"][index]
    assert row["target_accepted"] is True
    assert row["strict_accepted"] is False
    assert row["strict_error"].startswith("ContractError:")
    assert row["id"] in row["strict_error"] or row["field"] in row["strict_error"]


def test_prereg_content_mutations_are_nine_of_twelve(payload: dict) -> None:
    rows = payload["mutation_campaign"]
    assert sum(row["location"] == "prereg" for row in rows) == 10
    assert sum(row["location"] == "evidence" for row in rows) == 2
    assert sum(row["location"] == "prereg" and row["field"] != "created_at" for row in rows) == 9


def test_legal_controls_are_accepted_by_both_gates(payload: dict) -> None:
    rows = payload["legal_controls"]
    assert [row["id"] for row in rows] == [
        "canonical", "deep_copy", "json_roundtrip", "reversed_dict_order"
    ]
    assert all(row["target_accepted"] is True for row in rows)
    assert all(row["strict_accepted"] is True for row in rows)


def test_independent_mirror_replay_is_complete_and_exact(payload: dict) -> None:
    replay = payload["independent_mirror_replay"]
    assert replay["n_cases"] == 24
    assert replay["n_exact"] == 24
    assert replay["max_abs_difference"] == 0.0
    assert len({row["case_id"] for row in replay["cases"]}) == 24
    assert all(row["exact_equal"] is True for row in replay["cases"])
    assert all(row["production_sha256"] == row["reference_sha256"] for row in replay["cases"])


def test_independent_replay_covers_axes_dtypes_and_masks(payload: dict) -> None:
    rows = payload["independent_mirror_replay"]["cases"]
    assert {row["axis"] for row in rows} == {0, 1, 2}
    assert {row["dtype"] for row in rows} == {"float32", "float64"}
    assert {row["mask_kind"] for row in rows} == set(x.MASK_KINDS)


def test_validate_payload_recomputes_the_full_audit(payload: dict) -> None:
    result = x.validate_payload(payload)
    assert result["max_recomputation_difference"] == 0.0
    assert result["target_false_accepts"] == 12
    assert result["strict_false_accepts"] == 0
    assert result["legal_controls_accepted"] == 4
    assert result["independent_exact"] == 24


def test_canonical_hash_tamper_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["canonical_sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="canonical_sha256"):
        x.validate_payload(mutated)


def test_missing_created_at_is_a_contract_error(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated.pop("created_at")
    with pytest.raises(x.ContractError, match="created_at"):
        x.validate_payload(mutated)


@pytest.mark.parametrize("value", ["not-a-date", "2026-12-30T13:00:00", "2026-12-30T13:00:00+01:00", ""])
def test_invalid_utc_timestamps_are_rejected(prereg: dict, value: str) -> None:
    with pytest.raises(x.ContractError):
        x.validate_prereg(prereg, value)


def test_backdated_evidence_is_rejected(prereg: dict) -> None:
    with pytest.raises(x.ContractError, match="precedes"):
        x.validate_prereg(prereg, "2020-01-01T00:00:00+00:00")


def test_prereg_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    mutated = x._strict_json_load(x.TARGET_EVIDENCE)
    mutated["prereg"]["sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="prereg.sha256"):
        x._strict_semantic_validate(mutated, x.TARGET_PREREG, True, None)


def test_prereg_extra_key_is_rejected(prereg: dict) -> None:
    mutated = copy.deepcopy(prereg)
    mutated["unexpected"] = True
    with pytest.raises(x.ContractError, match="key set"):
        x.validate_prereg(mutated, "2026-12-30T13:20:00+00:00")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lane", "X999"),
        ("kind", "hypothesis"),
        ("target", "wrong target"),
        ("hypothesis", ""),
        ("predicted_sign", ""),
        ("predicted_magnitude", {}),
        ("distinguishing_experiment", ""),
        ("falsification_condition", []),
        ("planned_runs", []),
    ],
)
def test_prereg_semantic_fields_are_bound(prereg: dict, field: str, value: object) -> None:
    mutated = copy.deepcopy(prereg)
    mutated[field] = value
    with pytest.raises(x.ContractError):
        x.validate_prereg(mutated, "2026-12-30T13:20:00+00:00")


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"lane": "X191", "lane": "X999"}', encoding="utf-8")
    with pytest.raises(x.ContractError, match="duplicate"):
        x._strict_json_load(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(x.ContractError, match="non-standard"):
        x._strict_json_load(path)


def test_scope_contains_no_physical_or_remote_claim(payload: dict) -> None:
    scope = payload["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["C_T"] is None
    assert scope["C_T_ref"] is None
    assert scope["rel_err"] is None
    assert scope["stationarity"] == "not_applicable_evidence_audit"


def test_target_hashes_match_the_reviewed_files(payload: dict) -> None:
    target = payload["target"]
    assert target["evidence_sha256"] == x._sha256_file(x.TARGET_EVIDENCE)
    assert target["prereg_sha256"] == x._sha256_file(x.TARGET_PREREG)
    assert target["tool_sha256"] == x._sha256_file(x.TARGET_TOOL)


def test_findings_are_severity_ranked_and_bounded(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X194-F1", "X194-F2", "X194-F3"]
    assert [row["severity"] for row in findings] == ["HIGH", "HIGH", "INFO"]
    assert "operator" in findings[2]["finding"]


def test_markdown_contains_key_numbers_and_disposition(payload: dict) -> None:
    text = x.render_markdown(payload)
    assert "**9/9**" in text
    assert "**3/3**" in text
    assert "**24/24**" in text
    assert "**4/4**" in text
    assert "Request changes to X191" in text
    assert "pending independent review" in text


def test_summary_is_internally_consistent(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["mutations_total"] == len(payload["mutation_campaign"]) == 12
    assert summary["target_false_accepts"] == sum(row["target_accepted"] for row in payload["mutation_campaign"])
    assert summary["strict_false_accepts"] == sum(row["strict_accepted"] for row in payload["mutation_campaign"])
    assert summary["legal_controls_accepted"] == sum(row["strict_accepted"] for row in payload["legal_controls"])
    assert summary["independent_exact"] == sum(row["exact_equal"] for row in payload["independent_mirror_replay"]["cases"])


def test_checked_in_evidence_loads_as_strict_json() -> None:
    payload = x._strict_json_load(x.AUDIT_JSON)
    assert payload["schema"] == x.SCHEMA
    assert payload["summary"]["target_false_accepts"] == 12
    assert payload["summary"]["strict_false_accepts"] == 0
