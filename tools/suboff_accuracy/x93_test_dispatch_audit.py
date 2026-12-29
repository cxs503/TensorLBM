from __future__ import annotations

import copy
import io
import json
import tarfile
from pathlib import Path

import pytest

from tools.suboff_accuracy import x93_dispatch_audit as x93

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "docs/suboff_accuracy/X93_dispatch_evidence.json"
AUDIT_JSON = REPO / "docs/suboff_accuracy/X93_dispatch_audit.json"
AUDIT_MD = REPO / "docs/suboff_accuracy/X93_dispatch_audit.md"


@pytest.fixture
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_real_bundle_reconstructs_single_node_coverage(evidence):
    report = x93.audit_evidence(evidence, expected_records=9)
    summary = report["summary"]
    assert summary["records_total"] == 9
    assert summary["observed_node_counts"] == [1]
    assert summary["expected_node_counts"] == [1, 2, 4]
    assert summary["missing_node_counts"] == [2, 4]
    assert summary["multi_node_records"] == 0
    assert summary["records_without_execution_evidence"] == 9
    assert summary["records_without_scheduler_reason"] == 9
    assert summary["ledger_matched_records"] == 9
    assert summary["unreported_ledger_claims"] == 2
    assert report["disposition"] == "INSUFFICIENT_FOR_MULTINODE_DIAGNOSIS"


def test_real_bundle_recomputes_leash_overhead(evidence):
    report = x93.audit_evidence(evidence, expected_records=9)
    overhead = report["summary"]["leash_overhead_s"]
    assert overhead["min"] == pytest.approx(581.2133433818817, abs=1.0e-12)
    assert overhead["max"] == pytest.approx(588.6320562362671, abs=1.0e-12)
    assert overhead["mean"] == pytest.approx(585.3351194063822, abs=1.0e-12)
    assert report["summary"]["staging_residual_s"]["min"] == pytest.approx(11.36794376373291, abs=1.0e-12)
    assert report["summary"]["staging_residual_s"]["max"] == pytest.approx(18.786656618118286, abs=1.0e-12)


def test_real_outputs_are_current():
    x93.check_outputs(EVIDENCE, AUDIT_JSON, AUDIT_MD, expected_records=9)


def test_valid_two_node_evidence_changes_conclusion(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["request"]["nodes"] = 2
    report = x93.audit_evidence(changed, expected_records=9)
    assert report["summary"]["observed_node_counts"] == [1, 2]
    assert report["summary"]["multi_node_records"] == 1
    assert report["summary"]["supports_multinode_diagnosis"] is True
    assert report["disposition"] == "MULTINODE_EVIDENCE_PRESENT"
    assert report["findings"][0]["status"] == "REFUTED"


def test_valid_execution_evidence_changes_conclusion(evidence):
    changed = copy.deepcopy(evidence)
    record = changed["records"][0]
    record["adapter"]["output_empty"] = False
    record["adapter"]["fetch_entries"] = ["job.sh", "out.txt", "rc"]
    record["adapter"]["error_kind"] = "completed"
    record["ledger_claim"]["rc"] = 0
    record["ledger_claim"]["node_hours"] = 0.01
    report = x93.audit_evidence(changed, expected_records=9)
    assert report["summary"]["records_without_execution_evidence"] == 8
    assert report["findings"][1]["status"] == "REFUTED"


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "1", None])
def test_reject_invalid_node_count(evidence, value):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["request"]["nodes"] = value
    with pytest.raises(x93.AuditError):
        x93.audit_evidence(changed)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, None, "1488"])
def test_reject_invalid_wait(evidence, value):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["waited_s"] = value
    with pytest.raises(x93.AuditError):
        x93.audit_evidence(changed)


def test_reject_wait_before_timeout(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["waited_s"] = 1.0
    with pytest.raises(x93.AuditError, match="precedes"):
        x93.audit_evidence(changed)


def test_reject_duplicate_report_hash(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][1]["report_sha256"] = changed["records"][0]["report_sha256"]
    with pytest.raises(x93.AuditError, match="duplicate report hash"):
        x93.audit_evidence(changed)


def test_reject_duplicate_label(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][1]["label"] = changed["records"][0]["label"]
    with pytest.raises(x93.AuditError, match="duplicate record label"):
        x93.audit_evidence(changed)


def test_reject_missing_fetched_script(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["fetch_entries"] = ["out.txt"]
    with pytest.raises(x93.AuditError, match="lacks job.sh"):
        x93.audit_evidence(changed)


def test_reject_path_in_fetch_entries(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["fetch_entries"] = ["../job.sh"]
    with pytest.raises(x93.AuditError, match="bare file names"):
        x93.audit_evidence(changed)


def test_reject_omp_resource_mismatch(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["job_sh"]["omp_fallback"] += 1
    with pytest.raises(x93.AuditError, match="omp_fallback mismatch"):
        x93.audit_evidence(changed)


def test_reject_ledger_core_mismatch(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["ledger_claim"]["cores"] += 1
    with pytest.raises(x93.AuditError, match="cores mismatch"):
        x93.audit_evidence(changed)


def test_reject_ledger_exclusivity_mismatch(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["ledger_claim"]["exclusive"] = True
    with pytest.raises(x93.AuditError, match="exclusivity mismatch"):
        x93.audit_evidence(changed)


def test_reject_completed_without_execution_evidence(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["error_kind"] = "completed"
    with pytest.raises(x93.AuditError, match="without execution evidence"):
        x93.audit_evidence(changed)


def test_reject_unreported_claim_upgraded_to_confirmed(evidence):
    changed = copy.deepcopy(evidence)
    changed["unreported_ledger_claims"][0]["evidence_level"] = "CONFIRMED"
    with pytest.raises(x93.AuditError, match="must remain WITHHELD"):
        x93.audit_evidence(changed)


def test_reject_unknown_top_level_key(evidence):
    changed = copy.deepcopy(evidence)
    changed["unexpected"] = True
    with pytest.raises(x93.AuditError, match="unknown keys"):
        x93.audit_evidence(changed)


def test_reject_wrong_schema(evidence):
    changed = copy.deepcopy(evidence)
    changed["schema"] = "x93.dispatch-evidence.v0"
    with pytest.raises(x93.AuditError, match="unsupported evidence schema"):
        x93.audit_evidence(changed)


def test_reject_wrong_record_count(evidence):
    with pytest.raises(x93.AuditError, match="expected 10 records"):
        x93.audit_evidence(evidence, expected_records=10)


def test_reject_duplicate_expected_node_count(evidence):
    changed = copy.deepcopy(evidence)
    changed["expected_node_counts"] = [1, 1, 2, 4]
    with pytest.raises(x93.AuditError, match="duplicates"):
        x93.audit_evidence(changed)


def test_reject_malformed_hash(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["report_sha256"] = "not-a-sha256"
    with pytest.raises(x93.AuditError, match="SHA-256"):
        x93.audit_evidence(changed)


def test_reject_nonboolean_scheduler_reason_flag(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["adapter"]["scheduler_reason_present"] = 0
    with pytest.raises(x93.AuditError, match="must be boolean"):
        x93.audit_evidence(changed)


def test_reject_nonzero_node_hours_without_execution(evidence):
    changed = copy.deepcopy(evidence)
    changed["records"][0]["ledger_claim"]["node_hours"] = 0.01
    with pytest.raises(x93.AuditError, match="node_hours mismatch"):
        x93.audit_evidence(changed)


def test_reject_duplicate_unreported_label(evidence):
    changed = copy.deepcopy(evidence)
    changed["unreported_ledger_claims"][1]["label"] = changed["unreported_ledger_claims"][0]["label"]
    with pytest.raises(x93.AuditError, match="duplicate unreported claim label"):
        x93.audit_evidence(changed)


def _write_report(path: Path, job_id: str = "raw-job-id") -> None:
    payload = {
        "job_id": job_id,
        "request": {"nodes": 1, "cpu": 16, "mem": "32GB", "timeout": 300, "x": None},
        "error": "job 12345 exceeded 888.5s and was stopped",
        "output": "",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_archive(path: Path, job_id: str, script: str = "#!/bin/sh\nexport OMP_NUM_THREADS=${VCORES:-16}\n", filename: str = "job.sh") -> None:
    with tarfile.open(path, "w:gz") as archive:
        raw = script.encode("utf-8")
        info = tarfile.TarInfo(f"{job_id}/{filename}")
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))


def test_builder_sanitizes_raw_identifiers(tmp_path):
    reports = tmp_path / "reports"
    fetches = tmp_path / "fetches"
    reports.mkdir()
    fetches.mkdir()
    _write_report(reports / "case.report.json")
    _write_archive(fetches / "case.tar.gz", "raw-job-id")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"jobs": [{"job_id": "raw-job-id", "cores": "16", "exclusive": False, "timeout_s": 300, "waited_s": 888.5, "rc": None, "node_hours": 0.0}]}), encoding="utf-8")
    evidence = x93.build_evidence([reports / "case.report.json"], [fetches], ledger)
    text = json.dumps(evidence)
    assert "raw-job-id" not in text
    assert str(tmp_path) not in text
    assert evidence["records"][0]["request"]["nodes"] == 1
    assert evidence["records"][0]["job_sh"]["omp_fallback"] == 16
    assert x93.audit_evidence(evidence)["summary"]["records_total"] == 1


def test_builder_rejects_archive_without_script(tmp_path):
    reports = tmp_path / "reports"
    fetches = tmp_path / "fetches"
    reports.mkdir()
    fetches.mkdir()
    _write_report(reports / "case.report.json")
    _write_archive(fetches / "case.tar.gz", "raw-job-id", script="# no script marker\n", filename="other.sh")
    with pytest.raises(x93.AuditError, match="exactly one job.sh"):
        x93.build_evidence([reports / "case.report.json"], [fetches])


def test_builder_rejects_duplicate_fetched_archive(tmp_path):
    reports = tmp_path / "reports"
    fetches = tmp_path / "fetches"
    reports.mkdir()
    fetches.mkdir()
    _write_report(reports / "case.report.json")
    _write_archive(fetches / "a.tar.gz", "raw-job-id")
    _write_archive(fetches / "b.tar.gz", "raw-job-id")
    with pytest.raises(x93.AuditError, match="duplicate fetched archive"):
        x93.build_evidence([reports / "case.report.json"], [fetches])
