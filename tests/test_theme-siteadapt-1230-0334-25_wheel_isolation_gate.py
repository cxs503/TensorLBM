from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0334-25_wheel_isolation_gate.py"
AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0334-25_wheel_isolation_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


GATE = _load("wheel_isolation_gate_test", GATE_PATH)
AUDIT = _load("wheel_isolation_audit_test", AUDIT_PATH)


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    output = tmp_path_factory.mktemp("wheel_isolation") / "results.json"
    markdown = output.with_name("README.md")
    completed = subprocess.run(
        [
            sys.executable,
            str(AUDIT_PATH),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=110,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    data = json.loads(output.read_text(encoding="utf-8"))
    AUDIT.validate_evidence(data)
    return data


@pytest.fixture(scope="module")
def installed_report(evidence):
    return evidence["gate"]["installed"]


def test_installed_wheel_passes_six_gate_checks(installed_report):
    assert installed_report["summary"] == {
        "total": 6,
        "passed": 6,
        "failed": 0,
        "overall": "PASS",
    }
    assert [row["name"] for row in installed_report["checks"]] == list(GATE.CHECK_NAMES)
    assert all(row["status"] == "PASS" and row["errors"] == [] for row in installed_report["checks"])
    GATE.validate_report(installed_report)


def test_installed_wheel_passes_four_numerical_smoke_checks(installed_report):
    assert installed_report["smoke"]["summary"] == {
        "total": 4,
        "passed": 4,
        "failed": 0,
        "skipped": 0,
        "overall": "PASS",
    }


def test_wheel_runtime_files_match_byte_for_byte(evidence, installed_report):
    wheel = evidence["wheel"]
    assert wheel["runtime_file_count"] == wheel["matched_runtime_files"]
    assert wheel["matched_runtime_files"] > 1000
    assert installed_report["wheel_match"]["missing_runtime_files"] == 0
    assert installed_report["wheel_match"]["mismatched_runtime_files"] == 0
    assert wheel["sha256"] == installed_report["execution"]["wheel_sha256"]


def test_legacy_smoke_cannot_distinguish_installed_and_source(evidence):
    assert evidence["legacy_smoke"]["installed"]["summary"]["passed"] == 4
    assert evidence["legacy_smoke"]["source"]["summary"]["passed"] == 4
    assert evidence["legacy_smoke"]["installed"]["summary"]["overall"] == "PASS"
    assert evidence["legacy_smoke"]["source"]["summary"]["overall"] == "PASS"


def test_source_shadow_is_rejected_while_smoke_still_passes(evidence):
    source = evidence["gate"]["source"]
    assert source["summary"]["overall"] == "FAIL"
    assert source["summary"]["passed"] == 4
    assert source["summary"]["total"] == 6
    assert source["smoke"]["summary"]["passed"] == 4
    assert source["packages"]["tensorlbm"]["origin_class"] == "source_checkout"
    assert source["environment"]["pythonpath_shadow_count"] >= 1
    assert source["environment"]["sys_path_shadow_count"] >= 1
    GATE.validate_report(source)


def test_source_failure_is_not_misreported_as_success(evidence):
    source = evidence["gate"]["source"]
    failed = {row["name"] for row in source["checks"] if row["status"] == "FAIL"}
    assert failed == {"environment", "tensorlbm"}


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS, ids=lambda item: item.identifier)
def test_predeclared_mutation_is_rejected_by_replay(installed_report, mutation):
    changed = copy.deepcopy(installed_report)
    mutation.apply(changed)
    replay = AUDIT.replay_check(changed, installed_report)
    assert replay["accepted"] is False
    assert replay["first_mismatch"]


@pytest.mark.parametrize(
    "mutation",
    [item for item in AUDIT.MUTATIONS if item.identifier != "tensorlbm_origin_hash"],
    ids=lambda item: item.identifier,
)
def test_predeclared_mutation_is_rejected_by_schema(installed_report, mutation):
    changed = copy.deepcopy(installed_report)
    mutation.apply(changed)
    with pytest.raises(ValueError):
        GATE.validate_report(changed)


def test_origin_hash_forgery_requires_fresh_replay(installed_report):
    changed = copy.deepcopy(installed_report)
    AUDIT._mutation_origin_hash(changed)
    GATE.validate_report(changed)
    assert AUDIT.replay_check(changed, installed_report)["accepted"] is False


def test_baseline_replay_accepts_itself(installed_report):
    assert AUDIT.replay_check(installed_report, installed_report) == {
        "accepted": True,
        "first_mismatch": None,
    }


def test_stable_replay_ignores_only_clock_fields(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["started_at"] = "2000-01-01T00:00:00Z"
    changed["finished_at"] = "2000-01-01T00:00:01Z"
    changed["duration_s"] += 10.0
    for row in changed["smoke"]["checks"]:
        row["duration_s"] += 1.0
    assert AUDIT.replay_check(changed, installed_report)["accepted"] is True


def test_validator_rejects_summary_drift(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["summary"]["passed"] = 5
    with pytest.raises(ValueError, match="summary"):
        GATE.validate_report(changed)


def test_validator_rejects_nonfinite_metric(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["smoke"]["checks"][2]["metrics"]["relative_max_error"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        GATE.validate_report(changed)


def test_validator_rejects_bool_integer_type_change(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["environment"]["pythonpath_entry_count"] = False
    with pytest.raises(ValueError, match="pythonpath_entry_count"):
        GATE.validate_report(changed)


def test_validator_rejects_missing_package(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["packages"].pop("torch")
    with pytest.raises(ValueError, match="packages fields"):
        GATE.validate_report(changed)


def test_validator_rejects_malformed_origin_hash(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["packages"]["tensorlbm"]["origin_sha256"] = "bad"
    with pytest.raises(ValueError, match="origin_sha256"):
        GATE.validate_report(changed)


def test_validator_rejects_wheel_accounting_drift(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["wheel_match"]["matched_runtime_files"] -= 1
    with pytest.raises(ValueError, match="wheel runtime accounting"):
        GATE.validate_report(changed)


def test_validator_rejects_smoke_numerical_gate_violation(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["smoke"]["checks"][2]["metrics"]["relative_max_error"] = 2e-12
    with pytest.raises(ValueError, match="smoke report is invalid"):
        GATE.validate_report(changed)


def test_validator_rejects_thread_count_drift(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["environment"]["expected_thread_count"] = 2
    with pytest.raises(ValueError, match="thread count drift"):
        GATE.validate_report(changed)


def test_validator_rejects_check_error_drift(installed_report):
    changed = copy.deepcopy(installed_report)
    changed["checks"][0]["errors"] = ["forged"]
    with pytest.raises(ValueError, match="errors drifted"):
        GATE.validate_report(changed)


def test_evidence_validator_rejects_summary_drift(evidence):
    changed = copy.deepcopy(evidence)
    changed["summary"]["mutation_rejected_count"] = 15
    with pytest.raises(ValueError, match="summary"):
        AUDIT.validate_evidence(changed)



def test_evidence_validator_rejects_wheel_hash_drift(evidence):
    changed = copy.deepcopy(evidence)
    changed["wheel"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="wheel hash"):
        AUDIT.validate_evidence(changed)

def test_evidence_validator_rejects_mutation_order_drift(evidence):
    changed = copy.deepcopy(evidence)
    changed["mutations"][0], changed["mutations"][1] = (
        changed["mutations"][1],
        changed["mutations"][0],
    )
    with pytest.raises(ValueError, match="mutation order"):
        AUDIT.validate_evidence(changed)


def test_subject_identity_is_bound_to_commit_and_files(evidence):
    subject = evidence["subject"]
    assert subject["commit"] == "unavailable" or len(subject["commit"]) == 40
    assert type(subject["git_available"]) is bool
    assert set(subject["files"]) == {
        "tools/theme-siteadapt-1230-0334-25_wheel_isolation_gate.py",
        "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
        "benchmarks/theme-siteadapt-1230-0334-25_wheel_isolation_audit.py",
    }
    assert all(len(value) == 64 for value in subject["files"].values())


def test_gate_check_cli_accepts_valid_pass_and_fail_reports(tmp_path, evidence):
    for label in ("installed", "source"):
        report_path = tmp_path / f"{label}.json"
        report_path.write_text(
            json.dumps(evidence["gate"][label]), encoding="utf-8"
        )
        completed = subprocess.run(
            [sys.executable, str(GATE_PATH), "--check", str(report_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-1000:]
        result = json.loads(completed.stdout)
        assert result["ok"] is True
        assert result["overall"] == evidence["gate"][label]["summary"]["overall"]


def test_audit_check_cli_accepts_reproducible_evidence(tmp_path, evidence):
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--check", str(evidence_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-1000:]
    result = json.loads(completed.stdout)
    assert result == {"ok": True, "mutation_count": 16, "mutation_rejected_count": 16}


def test_markdown_contains_key_numbers_and_no_figure_reason(evidence):
    markdown = AUDIT.render_markdown(evidence)
    assert "installed wheel | 4/4 PASS | 6/6 PASS" in markdown
    assert "source shadow | 4/4 PASS | 4/6 (FAIL closed)" in markdown
    matched = evidence["wheel"]["matched_runtime_files"]
    runtime = evidence["wheel"]["runtime_file_count"]
    assert f"{matched}/{runtime}" in markdown
    assert "Rejected: 16/16" in markdown
    assert "No figure is included" in markdown
