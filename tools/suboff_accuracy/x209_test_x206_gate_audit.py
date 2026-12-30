from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

from tools.suboff_accuracy import x209_x206_gate_audit as audit

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def result() -> dict:
    return audit.run_audit()


def test_target_gate_and_snapshot_hashes_match(result: dict) -> None:
    target = result["target"]
    assert target["target_gate_hash_ok"] is True
    assert target["target_snapshot_hash_ok"] is True
    assert target["target_gate_sha256"] == audit.TARGET_GATE_SHA256
    assert target["target_snapshot_sha256"] == audit.TARGET_SNAPSHOT_SHA256


def test_canonical_numeric_control_is_accepted(result: dict) -> None:
    control = result["canonical_numeric_control"]
    assert control["x206_accepted"] is True
    assert control["x209_accepted"] is True
    assert control["x209_additional_reasons"] == []


def test_identity_normalized_full_control_is_accepted(result: dict) -> None:
    control = result["identity_normalized_control"]
    assert control["x206_accepted"] is True
    assert control["x209_accepted"] is True
    assert control["x209_additional_reasons"] == []
    assert "archived evidence is not modified" in control["description"]


def test_archive_recompute_has_six_rows(result: dict) -> None:
    assert len(result["archive_recompute"]) == 6
    assert {row["L"] for row in result["archive_recompute"]} == {60.0, 90.0, 120.0}
    assert {row["wall_treatment"] for row in result["archive_recompute"]} == {"stair", "bfl"}


def test_archive_recompute_max_relative_difference(result: dict) -> None:
    assert result["summary"]["archive_max_relative_difference"] <= 1.0e-10
    assert result["summary"]["archive_max_relative_difference"] == 0.0


@pytest.fixture(scope="session")
def archive_rows(result: dict) -> list[dict]:
    return result["archive_recompute"]


@pytest.mark.parametrize("index", range(6))
def test_archive_rows_exact(archive_rows: list[dict], index: int) -> None:
    assert archive_rows[index]["max_relative_difference"] <= 1.0e-10
    assert archive_rows[index]["recomputed"]["stationary"] is True


def test_mutation_ids_are_complete(result: dict) -> None:
    assert [item["id"] for item in result["mutations"]] == [f"M{index:02d}" for index in range(1, 13)]


def test_x206_false_accept_count_meets_preregistration(result: dict) -> None:
    assert result["summary"]["x206_false_accepts"] == 11
    assert result["summary"]["x206_false_accepts"] >= 10


def test_x209_has_no_false_accepts(result: dict) -> None:
    assert result["summary"]["x209_false_accepts"] == 0
    assert all(item["x209_accepted"] is False for item in result["mutations"])


@pytest.mark.parametrize(
    ("mutation_id", "x206_expected"),
    [(f"M{index:02d}", True) for index in range(1, 12)] + [("M12", False)],
)
def test_predeclared_mutation_outcomes(result: dict, mutation_id: str, x206_expected: bool) -> None:
    item = next(entry for entry in result["mutations"] if entry["id"] == mutation_id)
    assert item["x206_accepted"] is x206_expected
    assert item["x209_accepted"] is False
    assert item["x209_additional_reasons"]


def test_m01_raw_ramp_violates_all_stationarity_thresholds(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M01")
    assert probe["half_mean_drift_pct"] > 2.0
    assert probe["linear_trend_pct"] > 1.0
    assert probe["confidence95_half_width_pct"] > 1.0
    assert probe["stationary"] is False


def test_m02_row_force_residual_is_material(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M02")
    assert probe["max_abs_row_residual"] > 1.0e-12


def test_m03_sample_std_is_bound_to_raw_samples(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M03")
    assert probe["stored_std"] == 0.0
    assert probe["recomputed_std"] > 0.0


def test_m12_is_a_true_negative_control(result: dict) -> None:
    item = next(entry for entry in result["mutations"] if entry["id"] == "M12")
    assert item["x206_accepted"] is False
    assert any(reason.endswith("stationarity_block_count") for reason in item["x209_additional_reasons"])


def test_legal_control_ids_are_complete(result: dict) -> None:
    assert [item["id"] for item in result["legal_controls"]] == [f"C{index:02d}" for index in range(1, 8)]


@pytest.mark.parametrize("index", range(7))
def test_all_legal_controls_are_accepted(result: dict, index: int) -> None:
    item = result["legal_controls"][index]
    assert item["x206_accepted"] is True
    assert item["x209_accepted"] is True
    assert item["x209_additional_reasons"] == []


def test_summary_counts_are_exact(result: dict) -> None:
    assert result["summary"] == {
        "mutation_total": 12,
        "x206_false_accepts": 11,
        "x209_false_accepts": 0,
        "legal_control_total": 7,
        "x209_legal_control_accepts": 7,
        "archive_rows": 6,
        "archive_max_relative_difference": 0.0,
        "canonical_numeric_accepted": True,
        "identity_normalized_full_accepted": True,
    }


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
    assert [item["severity"] for item in result["findings"]] == [
        "HIGH", "HIGH", "HIGH", "HIGH", "MEDIUM", "INFO"
    ]
    assert all(item["evidence"] for item in result["findings"])


def test_cli_check_returns_zero() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x209_x206_gate_audit.py"), "--check"],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["summary"]["x206_false_accepts"] == 11
    assert payload["summary"]["x209_false_accepts"] == 0


def test_markdown_contains_key_counts(result: dict) -> None:
    text = audit._markdown(result)
    assert "X206 false accepts: `11/12`" in text
    assert "X209 false accepts: `0/12`" in text
    assert "X209 legal controls accepted: `7/7`" in text


def test_no_nonfinite_summary_values(result: dict) -> None:
    for value in result["summary"].values():
        if isinstance(value, float):
            assert math.isfinite(value)
