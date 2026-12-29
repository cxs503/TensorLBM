from __future__ import annotations

import copy
import io
import json
import tarfile
from pathlib import Path

import pytest

from tools.suboff_accuracy import x99_x15_timeout_audit as x99

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X99_x15_timeout_evidence.json"
AUDIT_PATH = ROOT / "docs/suboff_accuracy/X99_x15_timeout_audit.json"
MD_PATH = ROOT / "docs/suboff_accuracy/X99_x15_timeout_audit.md"


@pytest.fixture
def evidence() -> dict:
    return json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def audit(evidence: dict) -> dict:
    return x99.audit_evidence(evidence, expected_records=3)


def test_original_evidence_is_contract_valid(evidence: dict) -> None:
    assert x99.validate_evidence(evidence, expected_records=3) == []


def test_watchdog_overhead_is_recomputed_from_raw_fields(evidence: dict, audit: dict) -> None:
    expected = [record["watchdog_s"] - record["request_timeout_s"] for record in evidence["records"]]
    assert audit["summary"]["watchdog_overhead_s"] == expected
    assert audit["summary"]["watchdog_overhead_span_s"] < 1.0


def test_three_records_have_no_execution_evidence(audit: dict) -> None:
    assert audit["summary"]["records_total"] == 3
    assert audit["summary"]["records_without_execution_evidence"] == 3
    assert audit["summary"]["all_output_empty"] is True
    assert audit["summary"]["all_archives_only_job_sh"] is True


def test_sequential_values_are_ceilings_not_lower_bounds(evidence: dict, audit: dict) -> None:
    expected = [record["case_count"] * record["case_timeout_s"] for record in evidence["records"]]
    assert expected == [12000.0, 10400.0, 8000.0]
    assert audit["summary"]["sequential_timeout_ceiling_s"] == expected
    assert audit["summary"]["all_ceilings_gt_watchdog"] is True
    assert x99.assess_claim(evidence, "sequential_budget_lower_bound")["disposition"] == "REJECTED"
    assert x99.assess_claim(evidence, "sequential_budget_ceiling")["disposition"] == "ACCEPTED"


def test_dynamic_probe_falsifies_pipe_hang_prediction(audit: dict) -> None:
    assert audit["summary"]["pipe_probe_descendant_over_threshold"] == 0
    assert audit["summary"]["pipe_probe_control_under_1s"] == 3
    assert audit["summary"]["pipe_hang_verdict"] == "FALSIFIED"


def test_original_completion_is_incomplete(audit: dict) -> None:
    assert audit["summary"]["completion_disposition"] == "INCOMPLETE"
    assert all(not record["complete"] for record in audit["records"])
    assert all("missing_rc" in record["completion_reasons"] for record in audit["records"])


def test_original_causal_claim_dispositions(evidence: dict) -> None:
    assert x99.assess_claim(evidence, "inner_case_timeout")["disposition"] == "REJECTED"
    assert x99.assess_claim(evidence, "pipe_hold_hang")["disposition"] == "REJECTED"
    assert x99.assess_claim(evidence, "queue_timeout")["disposition"] == "WITHHELD"
    assert x99.assess_claim(evidence, "fixed_outer_overhead")["disposition"] == "ACCEPTED"


def test_mutation_campaign_has_twelve_unique_predeclared_classes() -> None:
    specs = x99.mutation_specs()
    assert len(specs) == 12
    assert len({name for name, _ in specs}) == 12


@pytest.mark.parametrize("mutation_name", [name for name, _ in x99.mutation_specs()])
def test_each_predeclared_mutation_changes_and_is_not_accepted(
    mutation_name: str, evidence: dict, audit: dict
) -> None:
    results = {item["name"]: item for item in audit["mutations"]}
    result = results[mutation_name]
    assert result["changed"] is True
    assert result["rejected"] is True
    assert result["crashed"] is False
    assert result["pass"] is True


def test_mutation_audit_rejects_twelve_of_twelve_without_crashes(audit: dict) -> None:
    assert audit["summary"]["mutation_passed"] == 12
    assert audit["summary"]["mutation_total"] == 12
    assert audit["summary"]["mutation_crashed"] == 0


def _complete_evidence(evidence: dict) -> dict:
    changed = copy.deepcopy(evidence)
    for record in changed["records"]:
        record.update(
            failure_stage="completed",
            has_rc=True,
            has_waited_s=True,
            has_wall_s=True,
            output_len=10,
            archive_members=["job.sh", "result.json"],
        )
    return changed


def test_complete_positive_control_is_accepted(evidence: dict) -> None:
    complete = _complete_evidence(evidence)
    assert x99.assess_claim(complete, "completion_pass")["disposition"] == "ACCEPTED"


def test_explicit_scheduler_reason_positive_control_is_accepted(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    for record in changed["records"]:
        record["scheduler_reason_present"] = True
    assert x99.assess_claim(changed, "queue_timeout")["disposition"] == "ACCEPTED"


def test_supported_dynamic_probe_positive_control_is_accepted(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    trials = changed["dynamic_probe"]["trials_per_arm"]
    changed["dynamic_probe"]["descendant_elapsed_s"] = [3.0] * trials
    changed["dynamic_probe"]["control_elapsed_s"] = [0.3] * trials
    assert x99.assess_claim(changed, "pipe_hold_hang")["disposition"] == "ACCEPTED"


def test_solver_stage_timeout_positive_control_is_accepted(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    for record in changed["records"]:
        record["failure_stage"] = "solver_case_timeout"
        record["archive_members"] = ["job.sh", "partial.txt"]
    assert x99.assess_claim(changed, "inner_case_timeout")["disposition"] == "ACCEPTED"


def test_malformed_hash_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][0]["report_sha256"] = "not-a-sha256"
    assert any("SHA-256" in error for error in x99.validate_evidence(changed))


def test_boolean_is_not_accepted_as_numeric_timeout(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][0]["request_timeout_s"] = True
    assert any("request_timeout_s" in error for error in x99.validate_evidence(changed))


def test_missing_top_level_key_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    del changed["notes"]
    assert x99.validate_evidence(changed)


def test_duplicate_job_id_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][1]["job_id"] = changed["records"][0]["job_id"]
    assert any("duplicate job id" in error for error in x99.validate_evidence(changed))


def test_archive_path_traversal_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][0]["archive_members"] = ["../job.sh"]
    assert any("bare file names" in error for error in x99.validate_evidence(changed))


def test_case_count_mismatch_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][0]["case_count"] = 7
    assert any("case_count" in error for error in x99.validate_evidence(changed))


def test_nonfinite_watchdog_is_rejected(evidence: dict) -> None:
    changed = copy.deepcopy(evidence)
    changed["records"][0]["watchdog_s"] = float("nan")
    assert any("watchdog_s" in error for error in x99.validate_evidence(changed))


def test_markdown_contains_key_numbers_and_limitations(audit: dict) -> None:
    text = x99._markdown(audit)
    assert "584.113690" in text
    assert "0.849318" in text
    assert "12000, 10400, 8000" in text
    assert "FALSIFIED" in text
    assert "INCOMPLETE" in text
    assert "12/12" in text
    assert "Independent review remains pending" in text


def test_cli_check_accepts_committed_artifacts(capsys: pytest.CaptureFixture[str]) -> None:
    rc = x99.main(
        [
            "check",
            "--evidence",
            str(EVIDENCE_PATH),
            "--audit-json",
            str(AUDIT_PATH),
            "--audit-md",
            str(MD_PATH),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["integrity_pass"] is True
    assert payload["exact_json_match"] is True
    assert payload["exact_markdown_match"] is True


def test_cli_check_rejects_modified_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    changed = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    changed["summary"]["records_total"] = 99
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    rc = x99.main(["check", "--evidence", str(EVIDENCE_PATH), "--audit-json", str(path)])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["exact_json_match"] is False


def _write_report(path: Path, job_id: str = "case1") -> None:
    payload = {
        "job_id": job_id,
        "request": {"timeout": 300},
        "error": "job exceeded 888.5s and was stopped",
        "output": "",
        "fetch": {"size_kb": 1},
        "site_secret": "must-not-survive",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_archive(path: Path, job_id: str = "case1") -> None:
    script = (
        "python tool.py sweep --L 20 30 --inits uniform rest --steps 100 "
        "--case-timeout=10 --job-budget=30 --repo .\n"
    ).encode()
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(f"{job_id}/job.sh")
        info.size = len(script)
        archive.addfile(info, io.BytesIO(script))


def test_builder_sanitizes_raw_identifiers(tmp_path: Path, evidence: dict) -> None:
    report = tmp_path / "report.json"
    archive = tmp_path / "fetch.tar.gz"
    driver = tmp_path / "driver.py"
    _write_report(report)
    _write_archive(archive)
    driver.write_text(
        "subprocess.run(capture_output=True, timeout=timeout)\n"
        "for L in args.L:\n    for init in args.inits:\n        pass\n",
        encoding="utf-8",
    )
    built = x99.build_evidence([report], [archive], driver, "abcdef0", evidence["dynamic_probe"])
    text = json.dumps(built)
    assert "must-not-survive" not in text
    assert "site_secret" not in text
    assert built["records"][0]["case_count"] == 4
    assert built["records"][0]["report_keys"] == ["error", "fetch", "job_id", "opaque_metadata", "output", "request"]


def test_builder_rejects_report_archive_mismatch(tmp_path: Path, evidence: dict) -> None:
    report = tmp_path / "report.json"
    archive = tmp_path / "fetch.tar.gz"
    driver = tmp_path / "driver.py"
    _write_report(report, "case1")
    _write_archive(archive, "case2")
    driver.write_text("for L in args.L:\nfor init in args.inits:\n", encoding="utf-8")
    with pytest.raises(x99.AuditError, match="job ids differ"):
        x99.build_evidence([report], [archive], driver, "abcdef0", evidence["dynamic_probe"])


def test_real_probe_harness_records_both_arms() -> None:
    probe = x99.run_probe(
        trials=1,
        requested_timeout_s=0.05,
        hold_s=0.8,
        outer_guard_s=0.5,
        threshold_s=0.2,
    )
    assert probe["control_status"] == ["returned"]
    assert probe["descendant_status"] == ["returned"]
    assert probe["control_elapsed_s"][0] < 1.0
    assert probe["descendant_elapsed_s"][0] < 1.0
