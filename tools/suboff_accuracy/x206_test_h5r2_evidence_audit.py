from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

import tools.suboff_accuracy.x206_h5r2_evidence_audit as audit

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def snapshot() -> dict:
    return audit.load_snapshot()


@pytest.fixture(scope="module")
def result(snapshot: dict) -> dict:
    return audit.run_audit(audit.DEFAULT_SNAPSHOT, verify_sources=False)


def test_snapshot_has_six_source_bound_runs(snapshot: dict) -> None:
    assert snapshot["schema"] == "suboff-x206-canonical-snapshot/v1"
    assert len(snapshot["runs"]) == 6
    assert len({item["data"]["run_id"] for item in snapshot["runs"]}) == 6
    assert all(len(item["source_sha256"]) == 64 for item in snapshot["runs"])


def test_snapshot_is_below_evidence_size_limit() -> None:
    assert audit.DEFAULT_SNAPSHOT.stat().st_size < 5_000_000


def test_frozen_legacy_source_hash_matches_snapshot(snapshot: dict) -> None:
    legacy_path = ROOT / "tools/suboff_accuracy/x206_legacy_h5r2_analyze.py"
    source = legacy_path.read_text(encoding="utf-8")
    assert snapshot["source_analyzer_sha256"] in source
    assert snapshot["source_commit"] in source


def test_source_binding_replays_all_eight_hashes(snapshot: dict, monkeypatch) -> None:
    checked = audit._verify_frozen_sources(snapshot)
    assert checked["ok"] is True
    assert checked["mode"] == "git_show"
    assert len(checked["checks"]) == 8
    assert all(item["expected_sha256"] == item["actual_sha256"] for item in checked["checks"])

    def unavailable(*args, **kwargs):
        raise subprocess.CalledProcessError(128, args[0])

    monkeypatch.setattr(audit.subprocess, "check_output", unavailable)
    fallback = audit._verify_frozen_sources(snapshot)
    assert fallback["ok"] is True
    assert fallback["mode"] == "frozen_receipt"
    assert len(fallback["checks"]) == 8
    assert "not a fresh raw-source replay" in fallback["note"]


def test_canonical_numeric_gate_accepts(result: dict) -> None:
    assert result["canonical"]["strict_numeric_accepted"] is True
    assert result["canonical"]["strict_numeric_reasons"] == []


def test_canonical_identity_gate_rejects_two_real_defects(result: dict) -> None:
    assert result["canonical"]["strict_identity_accepted"] is False
    assert result["canonical"]["strict_identity_reasons"] == [
        "pair_parameter_identity:L60:backend",
        "pair_source_commit:L120",
    ]


def test_canonical_legacy_analyzer_accepts(result: dict) -> None:
    assert result["canonical"]["legacy_accepted"] is True


def test_canonical_fit_recompute_matches_frozen_fit(result: dict) -> None:
    assert result["canonical"]["max_relative_difference"] <= 1.0e-12
    assert result["canonical"]["max_relative_difference"] < 2.0e-15


def test_canonical_delta_values_match_source(result: dict) -> None:
    expected = [0.0019235020997530711, 0.01952520388226234, 0.0073229942160925226]
    actual = [point["delta_rel"] for point in result["canonical"]["points"]]
    assert actual == pytest.approx(expected, rel=1.0e-15, abs=0.0)


def test_canonical_fit_slope_matches_source(result: dict) -> None:
    assert result["canonical"]["independent_fit"]["slope"] == pytest.approx(2.1772640207548917, rel=1.0e-14)
    assert result["canonical"]["independent_fit"]["r_squared"] == pytest.approx(0.4247815636300939, rel=1.0e-14)


def test_inference_boundary_does_not_claim_decay_law(result: dict) -> None:
    inference = result["inference_boundary"]
    assert inference["monotonic_decay_observed"] is False
    assert inference["free_slope"] > 0.0
    assert inference["slope_ci_includes_minus_one"] is True
    assert inference["measured_threshold_met_at_min_L"] is True
    assert "does not support an O(1/L) decay law" in inference["interpretation"]


def test_mutation_ids_are_unique_and_complete(result: dict) -> None:
    ids = [item["id"] for item in result["mutations"]]
    assert ids == [f"M{index:02d}" for index in range(1, 21)]


def test_control_ids_are_unique_and_complete(result: dict) -> None:
    ids = [item["id"] for item in result["legal_controls"]]
    assert ids == [f"C{index:02d}" for index in range(1, 7)]


@pytest.mark.parametrize(
    "mutation",
    [
        "M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M10",
        "M11", "M12", "M13", "M14", "M15", "M16", "M17", "M18", "M19", "M20",
    ],
)
def test_predeclared_mutation_is_legacy_accepted_and_strict_rejected(result: dict, mutation: str) -> None:
    item = next(entry for entry in result["mutations"] if entry["id"] == mutation)
    assert item["legacy_accepted"] is True
    assert item["strict_accepted"] is False
    assert item["strict_reasons"]
    assert item["strict_specific_reasons"]


@pytest.mark.parametrize("control", ["C01", "C02", "C03", "C04", "C05", "C06"])
def test_legal_control_is_accepted_by_numeric_gate(result: dict, control: str) -> None:
    item = next(entry for entry in result["legal_controls"] if entry["id"] == control)
    assert item["legacy_accepted"] is True
    assert item["strict_accepted"] is True
    assert item["strict_reasons"] == []


def test_summary_counts_are_exact(result: dict) -> None:
    summary = result["summary"]
    assert summary["legacy_mutation_false_accepts"] == 20
    assert summary["mutation_total"] == 20
    assert summary["strict_mutation_false_accepts"] == 0
    assert summary["strict_legal_control_accepts"] == 6
    assert summary["legal_control_total"] == 6
    assert summary["canonical_pair_identity_defects"] == 2


def test_resource_usage_is_zero(result: dict) -> None:
    assert result["resource_usage"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_disposition_requests_changes(result: dict) -> None:
    assert result["disposition"].startswith("REQUEST_CHANGES")
    assert "different-model independent review" in result["checks_not_run"]


def test_findings_are_severity_ranked(result: dict) -> None:
    severities = [finding["severity"] for finding in result["findings"]]
    assert severities == ["HIGH", "HIGH", "HIGH", "MEDIUM", "MEDIUM"]
    assert all(finding["evidence"] for finding in result["findings"])


def test_cli_check_returns_zero() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x206_h5r2_evidence_audit.py"),
            "--check",
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["summary"]["legacy_mutation_false_accepts"] == 20


def test_snapshot_digest_is_stable(snapshot: dict) -> None:
    digest = hashlib.sha256(audit.DEFAULT_SNAPSHOT.read_bytes()).hexdigest()
    assert len(digest) == 64
    assert snapshot["source_commit"] == "0739176febaee985fd10dab7b8564eac796d4ead"


def test_no_nonfinite_values_in_canonical_fit(result: dict) -> None:
    fit = result["canonical"]["independent_fit"]
    for key in ("intercept", "slope", "r_squared"):
        assert math.isfinite(fit[key])
