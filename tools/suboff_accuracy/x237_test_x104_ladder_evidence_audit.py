from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x237_x104_ladder_evidence_audit as x237


@pytest.fixture(scope="module")
def canonical_report():
    return x237.load_json_strict(
        (x237.REPO / "docs/suboff_accuracy/X104_ct_re_ladder.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def audit_result():
    return x237.run_audit()


def test_canonical_report_is_accepted(canonical_report):
    result = x237.validate_report(canonical_report)
    assert result["n_points"] == 6
    assert float(result["max_relative_error"]) <= 1.0e-12


def test_independent_recomputation_reproduces_all_six_points(audit_result):
    recomputation = audit_result["independent_recomputation"]
    assert recomputation["n_points"] == 6
    assert len(recomputation["points"]) == 6
    assert float(recomputation["max_relative_error"]) <= 1.0e-12
    assert recomputation["method"].startswith("60-digit Decimal")


def test_independent_anchor_matches_frozen_identity(audit_result):
    anchor = audit_result["independent_recomputation"]["main_anchor"]
    assert float(anchor["re"]) == pytest.approx(1.1647e7, rel=0.0, abs=1.0e-6)
    assert anchor["c_t_ref"] == "0.003142"
    assert abs(float(anchor["rel_err_pct"])) < 0.31


@pytest.mark.parametrize("case", x237.build_mutations(), ids=lambda case: case["name"])
def test_x104_false_accepts_each_predeclared_mutation(case):
    outcome = x237._legacy_check(case["report"])
    assert outcome["exit_code"] == 0


@pytest.mark.parametrize("case", x237.build_mutations(), ids=lambda case: case["name"])
def test_x237_rejects_each_predeclared_mutation(case):
    outcome = x237._strict_outcome(case["report"], x237.x104.build_report())
    assert outcome["accepted"] is False
    assert outcome["error_type"] == "ContractError"
    assert "non-canonical X104 report" in outcome["message"]


@pytest.mark.parametrize("index", range(6), ids=[f"L{index:02d}" for index in range(1, 7)])
def test_legal_serialization_control_is_accepted(canonical_report, index):
    case = x237.build_legal_controls(canonical_report)[index]
    parsed = x237.load_json_strict(case["text"])
    outcome = x237._strict_outcome(parsed, x237.x104.build_report())
    assert outcome["accepted"] is True


def test_legal_controls_really_change_serialization(canonical_report):
    controls = x237.build_legal_controls(canonical_report)
    assert len({case["text"] for case in controls}) == 6
    assert any("3.142e-3" in case["text"] for case in controls)
    assert any(case["text"].endswith("\n\n") for case in controls)


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x104_false_accepts": 12,
        "x237_rejections": 12,
        "n_legal_controls": 6,
        "x237_legal_control_accepts": 6,
        "independent_points_reproduced": 6,
        "independent_max_relative_error": audit_result["independent_recomputation"]["max_relative_error"],
        "solver_steps": 0,
        "remote_jobs": 0,
        "node_hours": 0.0,
    }
    assert all(audit_result["target_hashes_ok"].values())
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X104_ARCHIVED_EVIDENCE_CHECK_BEFORE_REUSE"


def test_every_mutation_records_both_outcomes(audit_result):
    for row in audit_result["mutations"]:
        assert row["x104_false_accept"] is True
        assert row["x237_rejected"] is True
        assert row["x104"]["exit_code"] == 0
        assert row["x237"]["accepted"] is False


def test_target_source_hashes_match_disk(audit_result):
    for relative, expected in x237.TARGET_SOURCE_SHA256.items():
        assert x237._sha256_file(relative) == expected
        assert audit_result["target_source_sha256"][relative] == expected


def test_source_manifest_contains_tool_test_and_prereg(audit_result):
    manifest = audit_result["source_sha256"]
    assert "tools/suboff_accuracy/x237_x104_ladder_evidence_audit.py" in manifest
    assert "tools/suboff_accuracy/x237_test_x104_ladder_evidence_audit.py" in manifest
    assert "docs/suboff_accuracy/X237_prereg.json" in manifest
    for relative, digest in manifest.items():
        assert x237._sha256_file(relative) == digest


def test_duplicate_json_key_is_rejected():
    with pytest.raises(x237.ContractError, match="duplicate JSON key"):
        x237.load_json_strict('{"a": 1, "a": 2}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constant_is_rejected(token):
    with pytest.raises(x237.ContractError, match="non-finite JSON constant"):
        x237.load_json_strict('{"value": ' + token + "}")


def test_overflow_to_infinity_is_rejected():
    with pytest.raises(x237.ContractError, match="non-finite number"):
        x237.load_json_strict('{"value": 1e999}')


def test_bool_is_not_canonical_number(canonical_report):
    mutated = copy.deepcopy(canonical_report)
    mutated["inputs"]["n_bare_hull_points"] = True
    with pytest.raises(x237.ContractError, match="non-canonical"):
        x237.validate_report(mutated)


def test_extra_field_is_rejected(canonical_report):
    mutated = copy.deepcopy(canonical_report)
    mutated["unexpected"] = "value"
    with pytest.raises(x237.ContractError, match=r"\$\.keys"):
        x237.validate_report(mutated)


def test_missing_field_is_rejected(canonical_report):
    mutated = copy.deepcopy(canonical_report)
    del mutated["form_factor_ref"]
    with pytest.raises(x237.ContractError, match=r"\$\.keys"):
        x237.validate_report(mutated)


def test_coherent_multifield_rebinding_cannot_bypass_source_binding(canonical_report):
    mutated = copy.deepcopy(canonical_report)
    factor = 1.01
    point = mutated["points"][0]
    point["resistance_n"] *= factor
    point["c_t"] *= factor
    point["form_factor"] *= factor
    sensitivity = mutated["form_factor_sensitivity"][0]
    for key in ("form_factor_base", "form_factor_min", "form_factor_max"):
        sensitivity[key] *= factor
    assert x237._legacy_check(mutated)["exit_code"] == 0
    with pytest.raises(x237.ContractError, match="non-canonical"):
        x237.validate_report(mutated)


def test_independent_recompute_detects_derived_field_drift(canonical_report):
    mutated = copy.deepcopy(canonical_report)
    mutated["points"][0]["c_t"] *= 1.01
    with pytest.raises(x237.ContractError, match="independent recomputation error"):
        x237.independent_recompute(mutated)


def test_target_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setattr(x237, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(x237.ContractError, match="target source hash mismatch"):
        x237.verify_target_sources()


def test_prereg_identity_is_checked(monkeypatch, tmp_path: Path):
    bad = tmp_path / "bad_prereg.json"
    bad.write_text(json.dumps({"lane": "X999", "kind": "audit"}), encoding="utf-8")
    monkeypatch.setattr(x237, "PREREG", bad)
    with pytest.raises(x237.ContractError, match="preregistration identity"):
        x237.run_audit()


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x237.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x104_false_accepts"] == 12
    assert summary["x237_rejections"] == 12
    assert json.loads(x237.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(tmp_path: Path):
    result = x237.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x237._render_markdown(result) + "\nUnverified claim appended.\n", encoding="utf-8")
    with pytest.raises(x237.ContractError, match="Markdown"):
        x237.validate_files(json_path, markdown_path)


def test_semantically_equivalent_json_formatting_is_accepted(tmp_path: Path):
    result = x237.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(x237._render_markdown(result), encoding="utf-8")
    assert x237.validate_files(json_path, markdown_path)["summary"] == result["summary"]


def test_copy_of_evidence_with_changed_summary_is_rejected(tmp_path: Path):
    result = copy.deepcopy(x237.run_audit())
    result["summary"]["x104_false_accepts"] = 0
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x237._render_markdown(result), encoding="utf-8")
    with pytest.raises(x237.ContractError, match="fresh audit"):
        x237.validate_files(json_path, markdown_path)


def test_nonfinite_float_cannot_enter_evidence():
    with pytest.raises(x237.ContractError, match="non-finite"):
        x237._assert_finite_tree(float("nan"))


def test_write_mode_creates_a_valid_pair(tmp_path: Path, monkeypatch, capsys):
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    monkeypatch.setattr(x237, "OUT_JSON", json_path)
    monkeypatch.setattr(x237, "OUT_MD", markdown_path)
    assert x237.main(["--write"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x237_rejections"] == 12
    assert x237.validate_files(json_path, markdown_path)["summary"] == summary


def test_markdown_contains_key_numbers_and_limits(audit_result):
    text = x237._render_markdown(audit_result)
    assert "**12/12**" in text
    assert "**6/6**" in text
    assert "not evaluated" in text
    assert "No solver step, remote job, or node-hour was used." in text


def test_evidence_contains_no_nonfinite_values(audit_result):
    x237._assert_finite_tree(audit_result)
