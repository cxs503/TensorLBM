"""Targeted invariant tests for the X212 residual X211 evidence-gate audit."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

import tools.suboff_accuracy.x212_x211_gate_audit as audit


@pytest.fixture(scope="module")
def result() -> dict:
    return audit.run_audit()


def _item(result: dict, section: str, item_id: str) -> dict:
    return next(item for item in result[section] if item["id"] == item_id)


def test_target_hashes_are_bound(result: dict) -> None:
    target = result["target"]
    assert target["x211_hash_ok"] is True
    assert target["x209_hash_ok"] is True
    assert target["x206_gate_hash_ok"] is True
    assert target["snapshot_hash_ok"] is True
    assert target["all_hashes_ok"] is True


def test_canonical_numeric_control_is_accepted(result: dict) -> None:
    assert result["canonical_numeric_control"]["x211_accepted"] is True
    assert result["canonical_numeric_control"]["x212_accepted"] is True
    assert result["canonical_numeric_control"]["x212_additional_reasons"] == []


def test_identity_normalized_control_is_accepted(result: dict) -> None:
    assert result["identity_normalized_control"]["x211_accepted"] is True
    assert result["identity_normalized_control"]["x212_accepted"] is True
    assert result["identity_normalized_control"]["x212_additional_reasons"] == []


def test_residual_mutation_summary_is_exact(result: dict) -> None:
    summary = result["summary"]
    assert summary["mutation_total"] == 12
    assert summary["x211_false_accepts"] == 12
    assert summary["x212_mutation_rejections"] == 12


def test_legal_control_summary_is_exact(result: dict) -> None:
    summary = result["summary"]
    assert summary["legal_control_total"] == 7
    assert summary["x212_legal_control_accepts"] == 7


def test_malformed_summary_is_exact(result: dict) -> None:
    summary = result["summary"]
    assert summary["malformed_probe_total"] == 3
    assert summary["x211_malformed_crashes"] == 3
    assert summary["x212_malformed_rejections"] == 3


def test_prior_x211_mutations_remain_rejected(result: dict) -> None:
    summary = result["summary"]
    assert summary["prior_mutation_total"] == 12
    assert summary["x212_prior_mutation_rejections"] == 12
    assert all(item["x211_accepted"] is False for item in result["prior_x211_mutations"])
    assert all(item["x212_accepted"] is False for item in result["prior_x211_mutations"])


def test_resource_usage_is_zero_compute(result: dict) -> None:
    usage = result["resource_usage"]
    assert usage["solver_steps"] == 0
    assert usage["remote_jobs"] == 0
    assert usage["gpu_jobs"] == 0
    assert usage["node_hours"] == 0.0


def test_independent_control_volume_recompute_matches_all_runs(result: dict) -> None:
    assert result["summary"]["independent_canonical_checks"]["control_volume_mismatches"] == 0


def test_independent_analytic_cb_recompute_is_within_rounding(result: dict) -> None:
    error = result["summary"]["independent_canonical_checks"]["max_analytic_cb_relative_difference"]
    assert 0.0 <= error < 1.0e-3


def test_independent_initial_mass_recompute_is_within_float32_rounding(result: dict) -> None:
    error = result["summary"]["independent_canonical_checks"]["max_initial_mass_relative_difference"]
    assert 0.0 <= error < 1.0e-6


@pytest.mark.parametrize("item_id", [f"M{i:02d}" for i in range(1, 13)])
def test_residual_mutation_is_rejected_for_the_intended_contract(result: dict, item_id: str) -> None:
    expected_reason = {
        "M01": "run_id_",
        "M02": "source_commit_not_bound_to_snapshot",
        "M03": "control_volume_bounds_identity",
        "M04": "control_volume_margin_identity",
        "M05": "hull_center_grid_identity",
        "M06": "domain_scaling_positive",
        "M07": "analytic_displacement_cb_identity",
        "M08": "analytic_bare_hull_area_alias",
        "M09": "analytic_hull_type",
        "M10": "conservation_initial_mass_grid_identity",
        "M11": "bfl_diagnostics_missing",
        "M12": "bfl_q_order",
    }[item_id]
    item = _item(result, "mutations", item_id)
    assert item["x211_accepted"] is True
    assert item["x212_accepted"] is False
    assert any(expected_reason in reason for reason in item["x212_additional_reasons"])


@pytest.mark.parametrize("item_id", [f"M{i:02d}" for i in range(1, 13)])
def test_prior_x211_mutation_is_rejected(result: dict, item_id: str) -> None:
    item = _item(result, "prior_x211_mutations", item_id)
    assert item["x211_accepted"] is False
    assert item["x212_accepted"] is False


@pytest.mark.parametrize("item_id", [f"C{i:02d}" for i in range(1, 8)])
def test_legal_control_is_accepted(result: dict, item_id: str) -> None:
    item = _item(result, "legal_controls", item_id)
    assert item["x211_accepted"] is True
    assert item["x212_accepted"] is True
    assert item["x212_additional_reasons"] == []


@pytest.mark.parametrize("item_id", ["R01", "R02", "R03"])
def test_malformed_container_is_fail_closed(result: dict, item_id: str) -> None:
    item = _item(result, "malformed_probes", item_id)
    assert item["x211_crashed"] is True
    assert item["x211_accepted"] is False
    assert item["x212_accepted"] is False
    assert any("AttributeError" in reason for reason in item["x212_reasons"])


def test_result_is_strict_json_serializable(result: dict) -> None:
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert json.loads(encoded)["schema"] == "suboff-x212-x211-gate-audit/v1"


def test_cli_check_returns_zero() -> None:
    root = pathlib.Path(audit.__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root)
    completed = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x212_x211_gate_audit.py", "--check"],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
