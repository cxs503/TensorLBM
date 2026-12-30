"""Tests for X228 residual X224 reference-value/source contract audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "tools/suboff_accuracy/x228_x224_reference_contract_audit.py"
EVIDENCE = REPO / "docs/suboff_accuracy/X228_x224_reference_contract_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X228_x224_reference_contract_audit.md"
PREREG = REPO / "docs/suboff_accuracy/X228_prereg.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x228_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def x228():
    return _load_tool()


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_summary_matches_preregistered_acceptance(evidence):
    assert evidence["summary"] == {
        "n_mutations": 12,
        "x224_false_accepts": 10,
        "x228_rejections": 12,
        "n_legal_controls": 11,
        "x228_legal_control_accepts": 11,
        "n_bare_table14_controls": 6,
        "n_bare_diagnostic_controls": 2,
        "n_full_controls": 3,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_commit_is_pinned(evidence):
    assert evidence["target_commit"] == "25119dcadbe1662994796cb81a1d455a8c7f6a40"


def test_source_hashes_match_current_files(x228, evidence):
    assert evidence["source_sha256"] == x228._source_hashes()
    assert all(len(value) == 64 for value in evidence["source_sha256"].values())


def test_table14_registry_has_six_configuration1_rows(evidence):
    rows = evidence["table14_configuration1"]
    assert len(rows) == 6
    assert {row["configuration"] for row in rows} == {1}
    assert rows[0]["ct_reference"] == 0.0031420662705313055
    assert all(row["ct_reference"] > 0.0 for row in rows)


def test_table14_registry_has_six_configuration8_rows(evidence):
    rows = evidence["table14_configuration8"]
    assert len(rows) == 6
    assert {row["configuration"] for row in rows} == {8}


@pytest.mark.parametrize("index", range(12))
def test_every_mutation_is_rejected_by_x228(evidence, index):
    row = evidence["mutations"][index]
    assert row["x228"]["accepted"] is False
    assert row["x228_rejection"] is True
    assert row["x228"]["errors"]


@pytest.mark.parametrize("index", range(10))
def test_first_ten_mutations_are_x224_false_accepts(evidence, index):
    assert evidence["mutations"][index]["x224_false_accept"] is True


@pytest.mark.parametrize("index", [10, 11])
def test_nonfinite_and_negative_were_already_rejected_by_x224(evidence, index):
    assert evidence["mutations"][index]["x224_false_accept"] is False


def test_bool_reference_is_not_treated_as_real(x228):
    case = next(row for row in x228.build_mutations() if row["name"] == "bool_true_reference")
    result = x228.validate_reference_contract_x228(case["config"])
    assert result["accepted"] is False
    assert "not bool" in " ".join(result["errors"])


@pytest.mark.parametrize("name", ["arbitrary_positive_0p001", "arbitrary_positive_1p0", "near_aff8_outside_x224_band"])
def test_unregistered_positive_values_are_rejected(x228, name):
    case = next(row for row in x228.build_mutations() if row["name"] == name)
    result = x228.validate_reference_contract_x228(case["config"])
    assert result["accepted"] is False
    assert any("not an exact Table 14" in error for error in result["errors"])


@pytest.mark.parametrize(
    "name",
    [
        "zero_with_default_aff8_source",
        "exact_aff1_with_default_aff8_source",
        "exact_aff1_with_empty_source",
        "exact_aff1_with_aff8_source",
        "exact_aff1_with_nonstring_source",
        "exact_aff1_with_ambiguous_source",
    ],
)
def test_source_provenance_mutations_are_rejected(x228, name):
    case = next(row for row in x228.build_mutations() if row["name"] == name)
    result = x228.validate_reference_contract_x228(case["config"])
    assert result["accepted"] is False
    assert any("source" in error.lower() or "provenance" in error.lower() for error in result["errors"])


def test_all_six_bare_table14_controls_are_accepted(x228):
    rows = [row for row in x228.build_legal_controls() if row["family"] == "bare_table14"]
    assert len(rows) == 6
    for row in rows:
        result = x228.validate_reference_contract_x228(row["config"])
        assert result["accepted"] is True, row["name"]
        assert result["matched_reference"]["configuration"] == 1


def test_diagnostic_zero_controls_are_accepted(x228):
    rows = [row for row in x228.build_legal_controls() if row["family"] == "bare_diagnostic"]
    assert len(rows) == 2
    for row in rows:
        assert x228.validate_reference_contract_x228(row["config"])["accepted"] is True


def test_full_controls_are_accepted(x228):
    rows = [row for row in x228.build_legal_controls() if row["family"] == "full"]
    assert len(rows) == 3
    for row in rows:
        assert x228.validate_reference_contract_x228(row["config"])["accepted"] is True


def test_require_raises_on_invalid_configuration(x228):
    case = x228.build_mutations()[0]
    with pytest.raises(ValueError, match="X228 reference contract rejected"):
        x228.require_reference_contract_x228(case["config"])


def test_require_accepts_legal_configuration(x228):
    case = next(row for row in x228.build_legal_controls() if row["family"] == "bare_table14")
    x228.require_reference_contract_x228(case["config"])


def test_one_ulp_changed_reference_is_rejected(x228):
    point = x228._table14_registry("bare_hull")[0]
    changed = point["ct_reference"] + 1.0e-18
    cfg = x228._make_config(
        ct_reference=changed,
        reference_source=x228._bare_source(point["speed_kn"]),
    )
    result = x228.validate_reference_contract_x228(cfg)
    assert result["accepted"] is False
    assert result["matched_reference"] is None


def test_zero_with_empty_source_is_rejected(x228):
    cfg = x228._make_config(ct_reference=0.0, reference_source="")
    result = x228.validate_reference_contract_x228(cfg)
    assert result["accepted"] is False
    assert any("non-empty" in error for error in result["errors"])


def test_full_default_with_wrong_source_is_rejected(x228):
    cfg = x228._make_config(
        ct_reference=x228.FULL_HULL_REFERENCE_CT,
        reference_source="Table 14 configuration 1 bare hull",
        hull_type="FULL",
    )
    result = x228.validate_reference_contract_x228(cfg)
    assert result["accepted"] is False
    assert any("locked default" in error for error in result["errors"])


def test_target_hash_mismatch_fails_closed(x228, monkeypatch):
    monkeypatch.setattr(x228, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x228.verify_target_sources() if hasattr(x228, "verify_target_sources") else x228._source_hashes()


def test_preregistration_is_audit_lane_x228():
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    assert prereg["lane"] == "X228"
    assert prereg["kind"] == "audit"
    assert "X224" in prereg["target"]
    assert prereg["falsification_condition"]


def test_cli_check_reproduces_committed_evidence(x228, capsys):
    assert x228.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x224_false_accepts"] == 10
    assert summary["x228_rejections"] == 12
    assert json.loads(EVIDENCE.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(x228, tmp_path):
    result = x228.run_audit()
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(x228._render_markdown(result) + "\nUnverified claim.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        x228.validate_files(json_path, md_path)


def test_json_tampering_is_rejected(x228, tmp_path):
    result = copy.deepcopy(x228.run_audit())
    result["summary"]["x224_false_accepts"] = 0
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(x228._render_markdown(result), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh X228 audit"):
        x228.validate_files(json_path, md_path)


def test_semantically_equivalent_json_formatting_is_accepted(x228, tmp_path):
    result = x228.run_audit()
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    md_path.write_text(x228._render_markdown(result), encoding="utf-8")
    assert x228.validate_files(json_path, md_path) == result


def test_nonfinite_values_are_serialized_as_labels(x228):
    assert x228._jsonable(float("nan")) == "nan"
    assert x228._jsonable(float("inf")) == "inf"
