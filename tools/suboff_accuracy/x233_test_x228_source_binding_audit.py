"""Tests for the X233 residual X228 reference source-binding audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "tools/suboff_accuracy/x233_x228_source_binding_audit.py"
EVIDENCE = REPO / "docs/suboff_accuracy/X233_x228_source_binding_audit.json"
MARKDOWN = REPO / "docs/suboff_accuracy/X233_x228_source_binding_audit.md"
PREREG = REPO / "docs/suboff_accuracy/X233_prereg.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x233_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def x233():
    return _load_tool()


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_summary_matches_preregistered_acceptance(evidence):
    assert evidence["summary"] == {
        "n_mutations": 12,
        "x228_false_accepts": 12,
        "x233_rejections": 12,
        "n_legal_controls": 11,
        "x233_legal_control_accepts": 11,
        "n_bare_table14_controls": 6,
        "n_bare_diagnostic_controls": 2,
        "n_full_controls": 3,
        "production_unbound_x228_accept": True,
        "production_unbound_x233_reject": True,
        "prior_x228_mutation_rejections": 12,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_commit_and_source_are_pinned(x233, evidence):
    assert evidence["target_commit"] == "43a5f27c3"
    assert evidence["target_source_sha256"] == x233._sha256_file(x233.X228_TOOL)
    assert evidence["prereg_sha256"] == x233._sha256_file(PREREG)


def test_production_driver_evidence_is_speed_free(x233, evidence):
    driver = evidence["production_driver"]
    assert driver["source_sha256"] == x233._sha256_file(x233.DRIVER)
    assert driver["contains_speed_token"] is False
    assert "reference_source = (" in driver["reference_source_block"]
    assert "configuration 1, bare hull" in driver["reference_source_block"]


def test_table14_registry_has_six_configuration1_rows(evidence):
    rows = evidence["table14_configuration1"]
    assert len(rows) == 6
    assert {row["configuration"] for row in rows} == {1}
    assert rows[0]["ct_reference"] == 0.0031420662705313055


def test_table14_registry_has_six_configuration8_rows(evidence):
    rows = evidence["table14_configuration8"]
    assert len(rows) == 6
    assert {row["configuration"] for row in rows} == {8}


@pytest.mark.parametrize("index", range(12))
def test_every_mutation_is_x228_false_accept_and_x233_reject(evidence, index):
    row = evidence["mutations"][index]
    assert row["x228_accepted"] is True
    assert row["x233_accepted"] is False
    assert row["x233"]["errors"]


@pytest.mark.parametrize("index", range(11))
def test_every_legal_control_is_accepted(evidence, index):
    row = evidence["legal_controls"][index]
    assert row["x228_accepted"] is True
    assert row["x233_accepted"] is True


def test_production_speed_free_source_is_rejected(x233):
    case = next(
        row for row in x233.build_mutations()
        if row["name"] == "bare_production_speed_free_source"
    )
    assert x233.X228.validate_reference_contract_x228(case["config"])["accepted"] is True
    result = x233.validate_reference_source_binding_x233(case["config"])
    assert result["accepted"] is False
    assert result["expected_source"] == x233.X228._bare_source(5.92)


def test_prior_x228_mutations_remain_rejected(x233):
    rows = x233.X228.build_mutations()
    assert len(rows) == 12
    for case in rows:
        assert x233.validate_reference_source_binding_x233(case["config"])["accepted"] is False


def test_all_six_canonical_bare_anchors_are_accepted(x233):
    for point in x233.X228._table14_registry("bare_hull"):
        cfg = x233.X228._make_config(
            ct_reference=point["ct_reference"],
            reference_source=x233.X228._bare_source(point["speed_kn"]),
        )
        result = x233.validate_reference_source_binding_x233(cfg)
        assert result["accepted"] is True, point["speed_kn"]
        assert result["binding"] == "bare-table14-anchor"


def test_all_six_canonical_full_anchors_are_accepted(x233):
    for point in x233.X228._table14_registry("full"):
        cfg = x233.X228._make_config(
            ct_reference=point["ct_reference"],
            reference_source=x233.canonical_full_source_x233(point["speed_kn"]),
            hull_type="FULL",
        )
        result = x233.validate_reference_source_binding_x233(cfg)
        assert result["accepted"] is True, point["speed_kn"]
        assert result["binding"] == "full-table14-anchor"


def test_diagnostic_zero_controls_are_accepted(x233):
    rows = [row for row in x233.build_legal_controls() if row["family"] == "bare_diagnostic"]
    assert len(rows) == 2
    for row in rows:
        result = x233.validate_reference_source_binding_x233(row["config"])
        assert result["accepted"] is True
        assert result["binding"] == "diagnostic-zero"


def test_one_ulp_changed_reference_is_rejected(x233):
    point = x233.X228._table14_registry("bare_hull")[0]
    cfg = x233.X228._make_config(
        ct_reference=point["ct_reference"] + 1.0e-18,
        reference_source=x233.X228._bare_source(point["speed_kn"]),
    )
    assert x233.validate_reference_source_binding_x233(cfg)["accepted"] is False


def test_trailing_whitespace_makes_source_noncanonical(x233):
    point = x233.X228._table14_registry("bare_hull")[0]
    cfg = x233.X228._make_config(
        ct_reference=point["ct_reference"],
        reference_source=x233.X228._bare_source(point["speed_kn"]) + " ",
    )
    assert x233.X228.validate_reference_contract_x228(cfg)["accepted"] is True
    assert x233.validate_reference_source_binding_x233(cfg)["accepted"] is False


def test_require_raises_on_unbound_source(x233):
    case = next(row for row in x233.build_mutations() if row["name"] == "bare_wrong_speed_10kn")
    with pytest.raises(ValueError, match="X233 source binding rejected"):
        x233.require_reference_source_binding_x233(case["config"])


def test_require_accepts_canonical_source(x233):
    case = next(row for row in x233.build_legal_controls() if row["family"] == "bare_table14")
    x233.require_reference_source_binding_x233(case["config"])


def test_target_hash_mismatch_fails_closed(x233, monkeypatch):
    monkeypatch.setattr(x233, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x233.verify_target_source()


def test_preregistration_is_audit_lane_x233():
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    assert prereg["lane"] == "X233"
    assert prereg["kind"] == "audit"
    assert "X228" in prereg["target"]
    assert prereg["falsification_condition"]


def test_cli_check_reproduces_committed_evidence(x233, capsys):
    assert x233.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["summary"]["x228_false_accepts"] == 12
    assert summary["summary"]["x233_rejections"] == 12
    assert json.loads(EVIDENCE.read_text(encoding="utf-8"))["summary"] == summary["summary"]


def test_write_mode_creates_a_valid_pair(x233, tmp_path, monkeypatch, capsys):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    monkeypatch.setattr(x233, "OUT_JSON", json_path)
    monkeypatch.setattr(x233, "OUT_MD", md_path)
    assert x233.main(["--write"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["summary"]["x233_legal_control_accepts"] == 11
    assert x233.validate_files(json_path, md_path)["summary"] == summary["summary"]


def test_markdown_tampering_is_rejected(x233, tmp_path):
    result = x233.run_audit()
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(x233._render_markdown(result) + "\nUnverified claim.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        x233.validate_files(json_path, md_path)


def test_json_tampering_is_rejected(x233, tmp_path):
    result = copy.deepcopy(x233.run_audit())
    result["summary"]["x228_false_accepts"] = 0
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(x233._render_markdown(x233.run_audit()), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh X233 audit"):
        x233.validate_files(json_path, md_path)


def test_semantically_equivalent_json_formatting_is_accepted(x233, tmp_path):
    result = x233.run_audit()
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(x233._render_markdown(result) + "\n", encoding="utf-8")
    assert x233.validate_files(json_path, md_path) == result


def test_nonfinite_values_are_serialized_as_labels(x233):
    assert x233._jsonable(float("nan")) == "nan"
    assert x233._jsonable(float("inf")) == "inf"
    assert x233._jsonable(float("-inf")) == "-inf"


def test_resource_usage_is_static(evidence):
    usage = evidence["summary"]
    assert usage["solver_steps"] == 0
    assert usage["remote_jobs"] == 0
    assert usage["gpu_jobs"] == 0
    assert usage["node_hours"] == 0.0


def test_disposition_requests_changes(evidence):
    assert evidence["disposition"] == "REQUEST_CHANGES_TO_X228_SOURCE_BINDING_BEFORE_REUSE"


def test_markdown_contains_key_numbers(x233, evidence):
    text = x233._render_markdown(evidence)
    assert "X228 false accepts: **12/12**" in text
    assert "X233 rejections: **12/12**" in text
    assert "X233 legal controls accepted: **11/11**" in text
    assert "Prior X228 mutations rejected: **12/12**" in text


def test_result_is_strict_json_serializable(evidence):
    encoded = json.dumps(evidence, allow_nan=False)
    assert json.loads(encoded)["schema"] == "suboff-x233-x228-reference-source-binding-audit/v1"
