#!/usr/bin/env python3
"""Regression tests for the X285 X181-band verification-debt re-run.

Asserts invariants, not mere execution:
- the x181 re-run exits 0 and reproduces every numeric field of the
  committed band JSON within 1e-12 (or the mismatch is attributable to a
  changed input);
- the independent recompute (raw source JSON, no x181 functions) agrees
  with the re-run output within 1e-12;
- band statistics are internally consistent;
- the evidence JSON schema is complete.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))

import x285_of12_band_rerun as x285  # noqa: E402

EVIDENCE = ROOT / "docs" / "suboff_accuracy" / "X285_of12_band_rerun.json"


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("x285") / "rerun.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "suboff_accuracy" / "x285_of12_band_rerun.py"),
         "--root", str(ROOT), "--scratch", str(scratch)],
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, f"re-run tool failed: {proc.stderr[-800:]}"
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_rerun_exit_zero(evidence):
    assert evidence["rerun"]["exit_code"] == 0
    assert evidence["rerun"]["scratch_sha256"]


def test_committed_vs_rerun_numeric_fields(evidence):
    d = evidence["diff_committed_vs_rerun"]
    assert d["n_numeric_compared"] >= 300
    changed = {r["path"] for r in evidence["input_drift"]["inputs"] if r["changed"]}
    for m in d["mismatches"]:
        # any mismatch must be attributable to a changed input
        assert changed, f"unexplained mismatch at {m['path']}: {m}"
        assert any(m["path"].startswith(c.split(".")[0]) or c in m["path"] for c in changed), m
    if not changed:
        assert d["max_rel_diff"] <= 1e-12


def test_independent_recompute_agrees(evidence):
    indep = evidence["independent_recompute"]
    assert indep["max_rel_diff_vs_rerun"] <= 1e-12
    for r in indep["records"]:
        assert math.isfinite(r["F_N_recomputed"])
        assert math.isfinite(r["C_T_wetted_recomputed"])
        assert r["F_N_recomputed"] > 0.0
        assert r["C_T_wetted_recomputed"] > 0.0


def test_conversion_identity(evidence):
    # C_T = Cd * A / S and F = Cd * q * A must hold for every record.
    a = evidence["independent_recompute"]["frontal_area_m2"]
    q = evidence["independent_recompute"]["dynamic_pressure_pa"]
    for r in evidence["independent_recompute"]["records"]:
        assert r["C_T_wetted_recomputed"] == pytest.approx(r["Cd_frontal"] * a / x285.S_ANALYTIC_M2, rel=1e-15)
        assert r["F_N_recomputed"] == pytest.approx(r["Cd_frontal"] * q * a, rel=1e-15)
        assert a == pytest.approx(math.pi * x285.D_M ** 2 / 4.0, rel=1e-15)


def test_band_statistics_consistent(evidence):
    band = evidence["independent_recompute"]["band_of12_wetted"]
    assert band["n_records"] == 4
    assert band["C_T_min"] <= band["C_T_center"] <= band["C_T_max"]
    assert band["C_T_width"] == pytest.approx(band["C_T_max"] - band["C_T_min"], rel=1e-15)
    assert band["C_T_width_pct_of_center"] == pytest.approx(
        band["C_T_width"] / band["C_T_center"] * 100.0, rel=1e-15)
    assert math.isfinite(band["center_dev_from_exp_anchor_pct"])


def test_verdict_and_schema(evidence):
    assert evidence["verdict"] in ("PASS", "PASS_WITH_INPUT_DRIFT")
    for key in ("schema", "lane", "target_lane", "scope", "rerun",
                "input_drift", "diff_committed_vs_rerun", "independent_recompute",
                "verdict", "verdict_reasons", "tolerance"):
        assert key in evidence
    assert evidence["scope"]["solver_runs"] == 0
    assert evidence["scope"]["remote_jobs"] == 0
    assert evidence["scope"]["physical_validation_verdict"] is None


def test_no_solver_or_remote_scope(evidence):
    assert evidence["scope"]["gpu_jobs"] == 0
    assert evidence["tolerance"]["rel"] == 1e-12
