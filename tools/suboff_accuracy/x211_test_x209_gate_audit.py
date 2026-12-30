from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

from tools.suboff_accuracy import x211_x209_gate_audit as audit

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def result() -> dict:
    return audit.run_audit()


def test_frozen_target_hashes_match(result: dict) -> None:
    target = result["target"]
    assert target["all_hashes_ok"] is True
    assert target["x209_sha256"] == audit.TARGET_X209_SHA256
    assert target["x206_gate_sha256"] == audit.TARGET_X206_GATE_SHA256
    assert target["snapshot_sha256"] == audit.TARGET_SNAPSHOT_SHA256


def test_canonical_numeric_control_is_accepted(result: dict) -> None:
    control = result["canonical_numeric_control"]
    assert control["x209_accepted"] is True
    assert control["x211_accepted"] is True
    assert control["x211_additional_reasons"] == []


def test_identity_normalized_full_control_is_accepted(result: dict) -> None:
    control = result["identity_normalized_control"]
    assert control["x209_accepted"] is True
    assert control["x211_accepted"] is True
    assert control["x211_additional_reasons"] == []
    assert "archived evidence is not modified" in control["description"]


def test_mutation_ids_are_complete(result: dict) -> None:
    assert [item["id"] for item in result["mutations"]] == [f"M{index:02d}" for index in range(1, 13)]


def test_x209_false_accept_count_meets_preregistration(result: dict) -> None:
    assert result["summary"]["x209_false_accepts"] == 12
    assert result["summary"]["x209_false_accepts"] >= 10


def test_x211_has_no_false_accepts(result: dict) -> None:
    assert result["summary"]["x211_false_accepts"] == 0
    assert all(item["x211_accepted"] is False for item in result["mutations"])


@pytest.mark.parametrize("index", range(12))
def test_each_mutation_is_rejected_by_x211(result: dict, index: int) -> None:
    item = result["mutations"][index]
    assert item["x209_accepted"] is True
    assert item["x211_accepted"] is False
    assert item["x211_additional_reasons"]


def test_m01_block_duration_is_not_flowthrough(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M01")
    assert probe["block_size_samples"] == 1
    assert probe["block_duration_steps"] == 20
    assert probe["flow_through_steps"] > 3000.0
    assert probe["expected_blocks"] == 1249


def test_m02_physical_ftt_is_halved(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M02")
    assert probe["stored_flow_through_steps"] * 2.0 == pytest.approx(probe["derived_flow_through_steps"], rel=1.0e-12)


def test_m03_primitive_cb_fields_are_missing(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M03")
    assert probe == {"has_voxel_cb": False, "has_analytic_cb": False}


@pytest.mark.parametrize("mutation_id", ["M04", "M05", "M06"])
def test_invalid_solid_cell_values(result: dict, mutation_id: str) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == mutation_id)
    value = probe["voxel_solid_cells"]
    if mutation_id == "M04":
        assert value == -1
    elif mutation_id == "M05":
        assert value == probe["cells_total"] + 1
    else:
        assert value == 1.5


def test_m07_nested_cb_alias_is_broken(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M07")
    assert probe["nested_cb"] == pytest.approx(probe["top_level_cb"] + 0.01)


def test_m08_nested_area_alias_is_broken(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M08")
    assert probe["nested_area"] - probe["top_level_area"] == pytest.approx(1.0 - 0.0338527429403257)


def test_m09_mass_drift_is_not_recomputed(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M09")
    assert probe["stored_mass_drift_pct"] == 999.0
    assert probe["computed_mass_drift_pct"] < 0.01


def test_m10_fractional_sample_interval_is_accepted_by_x209(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M10")
    assert probe["sample_interval"] == 20.5


def test_m11_fractional_step_counts_are_accepted_by_x209(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M11")
    assert probe["warmup_steps"] % 1.0 == 0.5
    assert probe["completed_steps"] % 1.0 == 0.5
    assert probe["requested_steps"] % 1.0 == 0.5


def test_m12_float_block_count_is_accepted_by_x209(result: dict) -> None:
    probe = next(item["probe"] for item in result["mutations"] if item["id"] == "M12")
    assert probe["expected_stationarity_blocks"] == 8.0
    assert isinstance(probe["expected_stationarity_blocks"], float)


def test_legal_control_ids_are_complete(result: dict) -> None:
    assert [item["id"] for item in result["legal_controls"]] == [f"C{index:02d}" for index in range(1, 8)]


@pytest.mark.parametrize("index", range(7))
def test_all_legal_controls_are_accepted(result: dict, index: int) -> None:
    item = result["legal_controls"][index]
    assert item["x209_accepted"] is True
    assert item["x211_accepted"] is True
    assert item["x211_additional_reasons"] == []


def test_summary_counts_are_exact(result: dict) -> None:
    assert result["summary"] == {
        "mutation_total": 12,
        "x209_false_accepts": 12,
        "x211_false_accepts": 0,
        "legal_control_total": 7,
        "x211_legal_control_accepts": 7,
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
        "HIGH", "HIGH", "HIGH", "HIGH", "MEDIUM", "MEDIUM", "MEDIUM"
    ]
    assert all(item["evidence"] for item in result["findings"])


def test_cli_check_returns_zero() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x211_x209_gate_audit.py"), "--check"],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["summary"]["x209_false_accepts"] == 12
    assert payload["summary"]["x211_false_accepts"] == 0


def test_markdown_contains_key_counts(result: dict) -> None:
    text = audit._markdown(result)
    assert "X209 false accepts: `12/12`" in text
    assert "X211 false accepts: `0/12`" in text
    assert "X211 legal controls accepted: `7/7`" in text


def test_no_nonfinite_summary_values(result: dict) -> None:
    for value in result["summary"].values():
        if isinstance(value, float):
            assert math.isfinite(value)
