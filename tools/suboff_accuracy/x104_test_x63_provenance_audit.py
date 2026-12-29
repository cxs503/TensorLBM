"""Tests for the X104 independent audit of X63 provenance and semantics."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x104_x63_provenance_audit.py"
EVIDENCE = ROOT / "docs/suboff_accuracy/X104_x63_provenance_audit.json"
SNAPSHOT = ROOT / "docs/suboff_accuracy/X63_x10_prereg_snapshot.json"

spec = importlib.util.spec_from_file_location("x104_under_test", TOOL)
x104 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x104)


@pytest.fixture(scope="session")
def audit() -> dict:
    return x104.build_audit(ROOT)


@pytest.fixture(scope="session")
def legal_snapshot() -> dict:
    return x104.load_json_strict(SNAPSHOT)


def _copy_repo(tmp_path: Path) -> Path:
    for rel in x104.EXPECTED_HASHES:
        source = ROOT / rel
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return tmp_path


def test_decimal_recomputation_covers_all_six_anchors(audit):
    recomputation = audit["independent_recomputation"]
    assert recomputation["precision_digits"] == 60
    assert len(recomputation["rows"]) == 6
    assert [row["speed_kn"] for row in recomputation["rows"]] == list(x104.EXPECTED_SPEEDS)
    assert recomputation["all_reproduced"] is True
    assert Decimal(recomputation["max_reproduction_rel_error"]) <= Decimal("1e-12")
    assert Decimal(recomputation["max_p1_p2_rel_error"]) == 0


def test_each_anchor_is_within_declared_tolerance(audit):
    for row in audit["independent_recomputation"]["rows"]:
        assert row["reproduced"] is True
        assert max(Decimal(value) for value in row["reproduction_rel_error"].values()) <= Decimal("1e-12")


def test_prediction_adjudication_is_two_pass_four_fail(audit):
    predictions = audit["prediction_adjudication"]
    assert predictions["statuses"] == {
        "X10-P1": "PASS",
        "X10-P2": "FAIL",
        "X10-P3": "PASS",
        "X10-P4": "FAIL",
        "X10-P5": "FAIL",
        "X10-P6": "FAIL",
    }
    assert predictions["pass_count"] == 2
    assert predictions["fail_count"] == 4


def test_pressure_share_is_nonmonotonic(audit):
    predictions = audit["prediction_adjudication"]
    assert predictions["pressure_share_monotonic_decreasing"] is False
    assert predictions["pressure_share_monotonic_increasing"] is False
    assert predictions["pressure_share_pct"][0] == pytest.approx(7.001240910586129)
    assert predictions["pressure_share_pct"][-1] == pytest.approx(10.231397698984399)


def test_re_estimate_errors_match_x63(audit):
    errors = audit["prediction_adjudication"]["x10_re_estimate_abs_rel_error_pct"]
    assert errors["5.92"] == pytest.approx(76.81859235745125)
    assert errors["17.99"] == pytest.approx(76.83243257365437)


def test_snapshot_legal_control_passes(legal_snapshot):
    assert x104.snapshot_problems(legal_snapshot) == []
    assert legal_snapshot["source_sha256"] == x104.EXPECTED_SOURCE_SHA256
    assert x104._canonical_hash(legal_snapshot["prereg"]) == x104.EXPECTED_PREREG_CANONICAL_SHA256


def test_snapshot_semantic_change_is_rejected(legal_snapshot):
    mutated = copy.deepcopy(legal_snapshot)
    mutated["prereg"]["hypothesis"] = "post-hoc opposite"
    problems = x104.snapshot_problems(mutated)
    assert any("semantic content hash" in problem for problem in problems)


def test_snapshot_source_hash_change_is_rejected(legal_snapshot):
    mutated = copy.deepcopy(legal_snapshot)
    mutated["source_sha256"] = "0" * 64
    assert any("source hash" in problem for problem in x104.snapshot_problems(mutated))


def test_snapshot_missing_source_hash_is_rejected(legal_snapshot):
    mutated = copy.deepcopy(legal_snapshot)
    mutated.pop("source_sha256")
    assert any("source hash" in problem for problem in x104.snapshot_problems(mutated))


def test_snapshot_extra_key_is_rejected(legal_snapshot):
    mutated = copy.deepcopy(legal_snapshot)
    mutated["extra"] = "post-hoc"
    assert any("keys differ" in problem for problem in x104.snapshot_problems(mutated))


def test_snapshot_timestamp_change_is_rejected(legal_snapshot):
    mutated = copy.deepcopy(legal_snapshot)
    mutated["snapshot_created_at"] = "2099-01-01T00:00:00+00:00"
    assert any("timestamp" in problem for problem in x104.snapshot_problems(mutated))


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(x104.AuditError, match="duplicate JSON key"):
        x104.load_json_strict(path)


def test_strict_loader_rejects_nonfinite_numbers(tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(x104.AuditError, match="non-finite"):
        x104.load_json_strict(path)


def test_strict_loader_rejects_infinity(tmp_path):
    path = tmp_path / "infinity.json"
    path.write_text('{"a": Infinity}', encoding="utf-8")
    with pytest.raises(x104.AuditError, match="non-finite"):
        x104.load_json_strict(path)


def test_mutation_campaign_has_predeclared_22_cases(audit):
    campaign = audit["snapshot_mutation_campaign"]
    assert campaign["mutation_count"] == 22
    assert [row["id"] for row in campaign["records"]] == [f"M{i:02d}" for i in range(1, 23)]


def test_x63_accepts_all_22_regenerated_mutations(audit):
    campaign = audit["snapshot_mutation_campaign"]
    assert campaign["x63_accepted_count"] == 22
    assert all(row["x63_accepted_after_regeneration"] for row in campaign["records"])


def test_x104_rejects_all_22_mutations(audit):
    campaign = audit["snapshot_mutation_campaign"]
    assert campaign["x104_rejected_count"] == 22
    assert all(row["x104_rejected"] for row in campaign["records"])


def test_mutation_legal_control_is_accepted_by_both(audit):
    control = audit["snapshot_mutation_campaign"]["legal_control"]
    assert control["x63_accepted"] is True
    assert control["x104_rejected"] is False
    assert control["x63_problems"] == []
    assert control["x104_problems"] == []


@pytest.mark.parametrize("mutation_id", [f"M{i:02d}" for i in range(1, 23)])
def test_each_predeclared_mutation_is_a_false_pass(audit, mutation_id):
    record = next(row for row in audit["snapshot_mutation_campaign"]["records"] if row["id"] == mutation_id)
    assert record["x63_accepted_after_regeneration"] is True
    assert record["x104_rejected"] is True
    assert record["x104_problems"]


def test_duplicate_key_mutation_is_accepted_by_x63(audit):
    record = next(row for row in audit["snapshot_mutation_campaign"]["records"] if row["id"] == "M22")
    assert record["target"] == "duplicate prereg.hypothesis JSON key"
    assert record["x63_accepted_after_regeneration"] is True
    assert record["x104_rejected"] is True


def test_nonfinite_mutation_is_accepted_by_x63(audit):
    record = next(row for row in audit["snapshot_mutation_campaign"]["records"] if row["id"] == "M21")
    assert record["x63_accepted_after_regeneration"] is True
    assert record["x104_rejected"] is True


def test_x63_evidence_controls_reject_seven_of_eight(audit):
    controls = audit["x63_evidence_mutation_controls"]
    assert controls["mutation_count"] == 8
    assert controls["x63_rejected_count"] == 7
    assert controls["x104_rejected_count"] == 8


def test_invalid_generated_at_is_x63_false_pass(audit):
    record = next(
        row
        for row in audit["x63_evidence_mutation_controls"]["records"]
        if row["id"] == "E05_generated_at_invalid"
    )
    assert record["x63_rejected"] is False
    assert record["x104_rejected"] is True


def test_x104_evidence_check_accepts_committed_evidence(audit):
    assert x104.check_evidence(audit, ROOT) == []


def test_x104_evidence_check_rejects_summary_tamper(audit):
    tampered = copy.deepcopy(audit)
    tampered["prediction_adjudication"]["fail_count"] = 0
    problems = x104.check_evidence(tampered, ROOT)
    assert any("prediction_adjudication" in problem for problem in problems)


def test_x104_evidence_check_rejects_invalid_generated_at(audit):
    tampered = copy.deepcopy(audit)
    tampered["generated_at"] = "not-a-time"
    problems = x104.check_evidence(tampered, ROOT)
    assert any("generated_at" in problem for problem in problems)


def test_build_rejects_changed_source_bytes(tmp_path):
    repo = _copy_repo(tmp_path)
    case = repo / x104.CASE_REL
    case.write_text(case.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(x104.AuditError, match="source hash mismatch"):
        x104.build_audit(repo)


def test_build_rejects_changed_snapshot_semantics(tmp_path):
    repo = _copy_repo(tmp_path)
    path = repo / x104.SNAPSHOT_REL
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot["prereg"]["hypothesis"] = "post-hoc opposite"
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(x104.AuditError, match="source hash mismatch|strict snapshot"):
        x104.build_audit(repo)


def test_scope_declares_zero_solver_and_remote_work(audit):
    assert audit["scope"]["solver_steps"] == 0
    assert audit["scope"]["remote_jobs"] == 0
    assert audit["scope"]["n_points"] == 6


def test_findings_are_severity_ranked(audit):
    findings = audit["findings"]
    assert [row["id"] for row in findings] == ["X104-F1", "X104-F2", "X104-F3", "X104-F4", "X104-F5"]
    assert [row["severity"] for row in findings[:2]] == ["HIGH", "HIGH"]


def test_render_is_deterministic_and_contains_key_numbers(audit):
    first = x104.render_md(audit)
    second = x104.render_md(audit)
    assert first == second
    assert "22/22" in first
    assert "2.45461546101415089153104718543e-16" in first
    assert "2/6 PASS, 4/6 FAIL" in first
    assert "No `<3%` physical-accuracy claim is made." in first


def test_cli_check_passes_for_committed_evidence():
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(ROOT), "--check", str(EVIDENCE)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"status": "PASS", "problems": []}


def test_cli_check_fails_for_tampered_evidence(tmp_path):
    tampered = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    tampered["snapshot_mutation_campaign"]["x63_accepted_count"] = 0
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(ROOT), "--check", str(path)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["status"] == "FAIL"


def test_cli_fails_closed_for_missing_repository(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(tmp_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stderr)
    assert payload["status"] == "FAIL"
    assert "missing evidence file" in payload["error"]
