"""Unit tests for the lbm-suboff-tau evidence pack builder (m32086).

Verifies:
  1. The build script runs end-to-end and produces the evidence pack.
  2. The key numbers in the evidence pack match the source JSON artifacts
     (zero hand-copy check).
  3. The error judgment is consistent (L128 err < 15% and < 3%).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "papers/lbm-suboff-tau/build_evidence_pack.py"
OUT = REPO / "papers/lbm-suboff-tau/evidence_pack.md"
E2 = REPO / "benchmarks/verified/suboff_sail_resistance/e2_verdict.json"
REPRO = REPO / "benchmarks/verified/suboff_sail_resistance/amr_negative_drag_repro.json"


def _build(tmp_path: Path) -> Path:
    """Run the build script with a temp output."""
    out = tmp_path / "evidence_pack.md"
    r = subprocess.run(
        [sys.executable, str(BUILD), "--out", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"build failed: {r.stderr[-2000:]}"
    return out


def test_build_runs(tmp_path):
    out = _build(tmp_path)
    assert out.exists()
    assert out.stat().st_size > 1000


def test_l128_err_matches_source(tmp_path):
    out = _build(tmp_path)
    e2 = json.loads(E2.read_text())
    err_l128 = e2["tiers"]["L128"]["err_pct"]
    cd_l128 = e2["tiers"]["L128"]["cd_tot_window"]
    text = out.read_text()
    # the L128 Cd_total and err must appear in the pack (zero hand-copy)
    assert f"{cd_l128:.10f}" in text, "L128 Cd_total not found in pack"
    assert f"{err_l128:+.4f}%" in text, "L128 err not found in pack"


def test_error_judgment_consistent(tmp_path):
    out = _build(tmp_path)
    e2 = json.loads(E2.read_text())
    err_l128 = e2["tiers"]["L128"]["err_pct"]
    text = out.read_text()
    # L128 err is +0.9542% which is < 15% and < 3%
    assert abs(err_l128) < 15.0
    assert abs(err_l128) < 3.0
    # the pack must explicitly answer the <15% and <3% questions
    assert "<15%" in text or "< 15%" in text
    assert "<3%" in text or "< 3%" in text


def test_negative_drag_verdict(tmp_path):
    out = _build(tmp_path)
    repro = json.loads(REPRO.read_text())
    verdict = repro["verdict"]
    text = out.read_text()
    # the verdict must appear in the pack
    assert "FALSIFIED" in text, "FALSIFIED verdict not found in pack"
    # the 6/6 positive arms must be reported
    f2 = repro["evaluation"]["F2_falsification"]
    assert f"{f2['positive_drag_arms']}/{f2['usable_matched_arms']}" in text


def test_figures_generated(tmp_path):
    out = _build(tmp_path)
    fig_dir = out.parent / "figures"
    # at least the grid ladder and negative drag figures must exist
    assert (fig_dir / "fig1_grid_ladder.png").exists()
    assert (fig_dir / "fig2_negative_drag.png").exists()
