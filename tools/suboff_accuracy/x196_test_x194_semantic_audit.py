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

import x196_x194_semantic_audit as x  # noqa: E402


@pytest.fixture(scope="module")
def payload() -> dict:
    return x.build_payload()


@pytest.fixture(scope="module")
def canonical_payload() -> dict:
    return x._strict_json_load(x.TARGET_X191_EVIDENCE)


@pytest.fixture(scope="module")
def canonical_prereg() -> dict:
    return x._strict_json_load(x.TARGET_X191_PREREG)


def test_mutation_campaign_has_twelve_unique_predeclared_cases(payload: dict) -> None:
    rows = payload["mutation_campaign"]
    assert len(rows) == 12
    assert len({row["id"] for row in rows}) == 12
    assert {row["id"] for row in rows} == {spec["id"] for spec in x._mutation_specs()}


@pytest.mark.parametrize("mutation_id", [spec["id"] for spec in x._mutation_specs()])
def test_x194_accepts_and_x196_rejects_each_semantic_mutation(payload: dict, mutation_id: str) -> None:
    row = next(item for item in payload["mutation_campaign"] if item["id"] == mutation_id)
    assert row["target_accepted"] is True
    assert row["target_error"] is None
    assert row["strict_accepted"] is False
    assert row["strict_error"].startswith("ContractError:")


def test_summary_matches_predeclared_adjudication(payload: dict) -> None:
    assert payload["summary"] == {
        "mutations_total": 12,
        "x194_false_accepts": 12,
        "x196_false_accepts": 0,
        "legal_controls_total": 4,
        "legal_controls_accepted": 4,
        "independent_hash_max_abs_difference": 0.0,
        "x194_summary_max_abs_difference": 0.0,
    }


def test_all_semantics_preserving_controls_are_accepted(payload: dict) -> None:
    rows = payload["legal_controls"]
    assert [row["id"] for row in rows] == [
        "canonical",
        "deep_copy",
        "json_roundtrip",
        "reversed_dict_order",
    ]
    assert all(row["target_accepted"] is True for row in rows)
    assert all(row["strict_accepted"] is True for row in rows)
    assert all(row["strict_error"] is None for row in rows)


def test_canonical_evidence_is_accepted(canonical_payload: dict) -> None:
    result = x.strict_validate(canonical_payload)
    assert result["target_accepted"] is True
    assert result["exact_semantic_match"] is True


def test_reversed_prereg_serialization_is_semantically_legal(
    tmp_path: Path, canonical_payload: dict, canonical_prereg: dict
) -> None:
    prereg_path = tmp_path / "prereg.json"
    x._write_prereg(x._reverse_dict_order(canonical_prereg), prereg_path)
    payload = copy.deepcopy(canonical_payload)
    x._refresh_payload_hashes(payload, prereg_path)
    result = x.strict_validate(payload, prereg_path)
    assert result["exact_semantic_match"] is True
    assert result["prereg_sha256"] == x._sha256_file(prereg_path)


def test_prereg_hash_tamper_is_rejected(canonical_payload: dict) -> None:
    payload = copy.deepcopy(canonical_payload)
    payload["prereg"]["sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="prereg.sha256|X194 rejected"):
        x.strict_validate(payload)


def test_canonical_hash_tamper_is_rejected(canonical_payload: dict) -> None:
    payload = copy.deepcopy(canonical_payload)
    payload["canonical_sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="canonical_sha256|X194 rejected"):
        x.strict_validate(payload)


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


def test_extra_top_level_prereg_key_is_rejected(
    tmp_path: Path, canonical_payload: dict, canonical_prereg: dict
) -> None:
    prereg = copy.deepcopy(canonical_prereg)
    prereg["unexpected"] = True
    path = tmp_path / "prereg.json"
    x._write_prereg(prereg, path)
    payload = copy.deepcopy(canonical_payload)
    x._refresh_payload_hashes(payload, path)
    with pytest.raises(x.ContractError, match="key set mismatch"):
        x.strict_validate(payload, path)


def test_missing_top_level_prereg_key_is_rejected(
    tmp_path: Path, canonical_payload: dict, canonical_prereg: dict
) -> None:
    prereg = copy.deepcopy(canonical_prereg)
    prereg.pop("scope")
    path = tmp_path / "prereg.json"
    x._write_prereg(prereg, path)
    payload = copy.deepcopy(canonical_payload)
    x._refresh_payload_hashes(payload, path)
    with pytest.raises(x.ContractError, match="key set mismatch"):
        x.strict_validate(payload, path)


def test_wrong_predicted_magnitude_type_is_rejected(
    tmp_path: Path, canonical_payload: dict, canonical_prereg: dict
) -> None:
    prereg = copy.deepcopy(canonical_prereg)
    prereg["predicted_magnitude"] = ["not", "an", "object"]
    path = tmp_path / "prereg.json"
    x._write_prereg(prereg, path)
    payload = copy.deepcopy(canonical_payload)
    x._refresh_payload_hashes(payload, path)
    with pytest.raises(x.ContractError, match="type mismatch|X194 rejected"):
        x.strict_validate(payload, path)


def test_frozen_target_hash_mismatch_is_rejected() -> None:
    evidence = x._strict_json_load(x.TARGET_X194_EVIDENCE)
    evidence["target"]["prereg_sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="frozen target hash mismatch"):
        x._verify_frozen_target_hashes(evidence)


def test_frozen_target_hashes_match() -> None:
    result = x._verify_frozen_target_hashes()
    assert result["all_match"] is True
    assert all(result["checks"].values())


def test_independent_recompute_has_zero_difference(payload: dict) -> None:
    independent = payload["independent_recompute"]
    assert independent["max_abs_difference"] == 0.0
    assert all(value == 0.0 for value in independent["absolute_differences"].values())
    assert independent["x194_validate_payload"]["max_recomputation_difference"] == 0.0
    assert independent["x194_validate_payload"]["target_false_accepts"] == 12
    assert independent["x194_validate_payload"]["strict_false_accepts"] == 0


def test_summary_is_internally_consistent(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["mutations_total"] == len(payload["mutation_campaign"])
    assert summary["x194_false_accepts"] == sum(row["target_accepted"] for row in payload["mutation_campaign"])
    assert summary["x196_false_accepts"] == sum(row["strict_accepted"] for row in payload["mutation_campaign"])
    assert summary["legal_controls_accepted"] == sum(row["strict_accepted"] for row in payload["legal_controls"])


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X196-F1", "X196-F2", "X196-F3", "X196-F4", "X196-F5"]
    assert [row["severity"] for row in findings] == ["HIGH", "HIGH", "HIGH", "HIGH", "INFO"]


def test_markdown_contains_key_numbers_and_disposition(payload: dict) -> None:
    text = x.render_markdown(payload)
    assert "**12/12**" in text
    assert "**0/12**" in text
    assert "**4/4**" in text
    assert "**0.000e+00**" in text
    assert "rejected **12/12** mutations" in text
    assert "Request changes to X194" in text
    assert "pending independent review" in text


def test_scope_contains_no_physical_or_remote_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "C_T": None,
        "C_T_ref": None,
        "rel_err": None,
        "stationarity": "not_applicable_evidence_audit",
    }


def test_target_hashes_are_recorded(payload: dict) -> None:
    target = payload["target"]
    assert target["reviewed_commit"] == x.REVIEWED_COMMIT
    assert target["audit_tool_sha256"] == x._sha256_file(Path(x.__file__))
    assert target["audit_prereg_sha256"] == x._sha256_file(x.AUDIT_PREREG)
    assert target["x194_tool_sha256"] == x._sha256_file(x.TARGET_X194_TOOL)
    assert target["x194_evidence_sha256"] == x._sha256_file(x.TARGET_X194_EVIDENCE)
    assert target["x191_prereg_sha256"] == x._sha256_file(x.TARGET_X191_PREREG)


def test_validate_payload_recomputes_the_full_audit(payload: dict) -> None:
    result = x.validate_payload(payload)
    assert result == {
        "max_recomputation_difference": 0.0,
        "x194_false_accepts": 12,
        "x196_false_accepts": 0,
        "legal_controls_accepted": 4,
        "independent_hash_max_abs_difference": 0.0,
    }


def test_checked_in_evidence_loads_as_strict_json() -> None:
    payload = x._strict_json_load(x.AUDIT_JSON)
    assert payload["schema"] == x.SCHEMA
    assert payload["summary"]["x194_false_accepts"] == 12
    assert payload["summary"]["x196_false_accepts"] == 0
    assert payload["summary"]["legal_controls_accepted"] == 4


def test_exact_semantic_equal_ignores_dictionary_order() -> None:
    x._exact_semantic_equal({"b": 2, "a": 1}, {"a": 1, "b": 2})


def test_exact_semantic_equal_rejects_list_order_change() -> None:
    with pytest.raises(x.ContractError, match="value mismatch"):
        x._exact_semantic_equal(["a", "b"], ["b", "a"])


def test_render_figure_writes_nonempty_png(payload: dict, tmp_path: Path) -> None:
    path = tmp_path / "x196.png"
    x.render_figure(payload, path)
    assert path.exists()
    assert path.stat().st_size > 1000
