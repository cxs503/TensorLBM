from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1229_2107_05_test_subject", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(scope="session")
def evidence():
    result = AUDIT.run_audit()
    AUDIT.validate_evidence(result)
    return result


def test_real_baseline_passes_and_replays(evidence):
    assert evidence["summary"]["baseline_overall"] == "PASS"
    assert evidence["summary"]["baseline_passed"] == 4
    assert evidence["summary"]["baseline_mismatch_count"] == 0
    assert evidence["baseline_replay"]["accepted"] is True
    assert evidence["baseline_replay"]["mismatches"] == []


def test_stdout_and_output_file_are_byte_identical(evidence):
    assert evidence["cli"]["returncode"] == 0
    assert evidence["cli"]["stdout_file_bytes_equal"] is True
    assert evidence["cli"]["stdout_sha256"] == evidence["cli"]["file_sha256"]
    assert len(evidence["cli"]["stdout_sha256"]) == 64


def test_predeclared_mutation_count_and_order(evidence):
    assert evidence["summary"]["mutation_count"] == AUDIT.MUTATION_COUNT == 12
    assert [row["id"] for row in evidence["mutations"]] == [
        item.identifier for item in AUDIT.MUTATIONS
    ]
    assert len({row["id"] for row in evidence["mutations"]}) == 12


def test_strict_validator_accepts_all_coherent_forgeries(evidence):
    assert evidence["summary"]["strict_accepted_count"] == 12
    assert all(row["strict_validator_accepted"] is True for row in evidence["mutations"])
    assert all(row["strict_validator_error"] is None for row in evidence["mutations"])


def test_replay_rejects_all_coherent_forgeries(evidence):
    assert evidence["summary"]["replay_rejected_count"] == 12
    assert evidence["summary"]["all_replay_rejected"] is True
    assert all(row["replay_accepted"] is False for row in evidence["mutations"])
    assert all(row["replay_error"].startswith("ValueError:") for row in evidence["mutations"])


@pytest.mark.parametrize("mutation_id", [item.identifier for item in AUDIT.MUTATIONS])
def test_every_rejection_has_nonempty_mismatch(evidence, mutation_id):
    row = next(item for item in evidence["mutations"] if item["id"] == mutation_id)
    assert row["replay_mismatches"]
    assert all(isinstance(item, str) and item for item in row["replay_mismatches"])


def test_thread_positive_control_passes(evidence):
    control = evidence["thread_control"]
    assert control["threads"] == 2
    assert control["replay_accepted"] is True
    assert control["mismatches"] == []
    assert evidence["summary"]["thread_control_passed"] is True


def test_cross_thread_report_is_rejected(evidence):
    control = evidence["thread_control"]
    assert control["cross_thread_rejected"] is True
    assert control["cross_thread_error"].startswith("ValueError:")
    assert evidence["summary"]["cross_thread_rejected"] is True


def test_stable_report_ignores_only_clock_fields(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    changed["started_at"] = "2000-01-01T00:00:00+00:00"
    changed["finished_at"] = "2000-01-01T00:00:01+00:00"
    changed["duration_s"] = 999.0
    for row in changed["checks"]:
        row["duration_s"] = 999.0
    assert AUDIT._stable_report(changed) == AUDIT._stable_report(evidence["baseline"])


def test_stable_report_detects_bool_integer_type_change(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    changed["environment"]["torch_num_threads"] = True
    mismatches = AUDIT._diff(
        AUDIT._stable_report(evidence["baseline"]),
        AUDIT._stable_report(changed),
    )
    assert any("torch_num_threads" in item and "type" in item for item in mismatches)


def test_replay_check_rejects_invalid_candidate_without_crashing(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    changed["unexpected"] = "field"
    result = AUDIT.replay_check(changed, evidence["baseline"], expected_threads=1)
    assert result["accepted"] is False
    assert result["error"].startswith("ValueError:")


def test_validate_evidence_rejects_summary_drift(evidence):
    changed = copy.deepcopy(evidence)
    changed["summary"]["replay_rejected_count"] -= 1
    with pytest.raises(ValueError, match="summary"):
        AUDIT.validate_evidence(changed)


def test_validate_evidence_rejects_replay_acceptance_flip(evidence):
    changed = copy.deepcopy(evidence)
    changed["mutations"][0]["replay_accepted"] = True
    with pytest.raises(ValueError, match="replay acceptance"):
        AUDIT.validate_evidence(changed)


def test_subject_identity_is_bound_to_commit_and_files(evidence):
    subject = evidence["subject"]
    assert len(subject["commit"]) == 40
    assert set(subject["files"]) == {
        "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
        "tools/theme_siteadapt_1229_1809_61_wheel_smoke_audit.py",
    }
    assert all(len(value) == 64 for value in subject["files"].values())


def test_cli_writes_and_checks_reproducible_evidence(tmp_path):
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "audit.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    generated = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr[-1000:]
    AUDIT.validate_evidence(json.loads(output.read_text(encoding="utf-8")))
    assert "Replay auditor rejected 12/12" in markdown.read_text(encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    result = json.loads(checked.stdout)
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_mutations"] == 12
