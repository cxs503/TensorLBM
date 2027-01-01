#!/usr/bin/env python3
"""Tests for the X331 unified archive stationarity re-review."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from tools.suboff_accuracy import x331_archive_stationarity_unified as x331


def test_selftest_passes() -> None:
    assert x331._selftest() == 0


def test_build_counts_and_verdicts() -> None:
    report = x331.build_report()
    c = report["counts"]
    assert c["total_series"] == c["primary_solver_runs"] + c["sail_resistance_samples"]
    assert c["primary_solver_runs"] == 4
    assert c["sail_resistance_samples"] == 14
    # No archived history is stationary under the frozen gate.
    assert c["stationary"] == 0
    assert c["salvageable_as_is"] == 0
    assert c["assessable"] == c["primary_solver_runs"]


def test_primary_runs_match_known_metadata() -> None:
    report = x331.build_report()
    by_id = {r["run_id"]: r for r in report["rows"] if r["family"] == "primary_solver_run"}
    assert set(by_id) == {"S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"}
    # Effective warmup is the sampling window start (600), giving warmup_ftt
    # 0.45 for the 80-lu domain and 0.60 for the 60-lu domain (X116).
    for rid in ("S0-A1", "S0-A3", "S0-A5"):
        assert by_id[rid]["warmup_steps"] == 600
        assert by_id[rid]["n_complete_ftt_blocks"] == 0
        assert by_id[rid]["stationary"] is False
        assert by_id[rid]["additional_steps_lower_bound"] > 0
    assert by_id["S0-A1-G0"]["warmup_steps"] == 600
    # S0-A5 declares steps=900 but stores 1200 samples: a recorded conflict.
    assert by_id["S0-A5"]["metadata_conflict"] is True
    assert by_id["S0-A1"]["metadata_conflict"] is False


def test_sail_samples_not_assessable() -> None:
    report = x331.build_report()
    sails = [r for r in report["rows"] if r["family"] == "sail_resistance_sample"]
    assert len(sails) == 14
    for r in sails:
        assert r["assessable"] is False
        assert r["verdict"] == "not_assessable"
        assert r["salvageable_as_is"] is False
        assert 2 <= r["n_samples"] <= 12  # sparse: 2-12 points, 100-step spacing
        assert r["ct_sample_min"] <= r["ct_sample_mean"] <= r["ct_sample_max"]


def test_sha256_binding_and_determinism() -> None:
    r1 = x331.build_report()
    r2 = x331.build_report()
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    for row in r1["rows"]:
        assert len(row["sha256"]) == 64
        # Every bound file must exist and re-hash to the recorded digest.
        path = REPO_ROOT / row["relative_path"]
        assert path.exists()
        assert x331._sha256(path) == row["sha256"]


def test_check_mode_reproduces() -> None:
    # Build once, then --check must reproduce byte-identical artifacts.
    out = REPO_ROOT / "docs" / "suboff_accuracy" / "X331_archive_stationarity.json"
    md = REPO_ROOT / "docs" / "suboff_accuracy" / "X331_archive_stationarity.md"
    x331.main([])
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "suboff_accuracy" / "x331_archive_stationarity_unified.py"), "--check"],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "CHECK PASS" in proc.stdout
    assert out.exists() and md.exists()


def test_extension_plan_is_lower_bound() -> None:
    report = x331.build_report()
    for r in report["rows"]:
        if r["family"] != "primary_solver_run":
            continue
        plan = r["extension_plan"]
        # The plan must close the step budget: existing + additional == target.
        assert plan["existing_total_steps"] + plan["min_additional_steps"] == plan["target_total_steps"]
        # Target must reach the 8-complete-FTT-block and 2-FTT-warmup minimums.
        assert plan["target_complete_ftt_blocks"] >= x331.MIN_BLOCKS - 1e-9
        assert plan["target_warmup_ftt"] >= x331.MIN_WARMUP_FTT - 1e-9
        assert plan["statistical_success_guaranteed"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
