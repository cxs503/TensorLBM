#!/usr/bin/env python3
"""Tests for X342 (X21 frozen low-Re control): decision rule, ITTC line,
stationarity three-piece, divergence handling, and a 20-step runner smoke."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x342_x21_lowre_control as x342  # noqa: E402


# --------------------------------------------------------------------------- #
# ITTC-1957 line and frozen constants
# --------------------------------------------------------------------------- #
def test_ittc1957_line_values():
    assert x342.ittc1957_cf(1000.0) == pytest.approx(0.075, rel=1e-12)
    assert x342.ittc1957_cf(1.0e4) == pytest.approx(0.01875, rel=1e-12)
    assert x342.ittc1957_cf(1.1647e7) == pytest.approx(
        0.075 / (math.log10(1.1647e7) - 2.0) ** 2, rel=1e-12)
    # frozen main anchor: (1+k)*C_F(Re_L=1.1647e7) must reproduce C_T_exp=0.003142
    line_anchor = x342.FORM_FACTOR * x342.ittc1957_cf(1.1647e7)
    assert line_anchor == pytest.approx(0.003142, rel=1e-3)


def test_frozen_constants():
    assert x342.S_ANALYTIC_PER_L2 == pytest.approx(0.31576485088492634, abs=0.0)
    assert x342.FORM_FACTOR == pytest.approx(1.075, abs=0.0)
    assert x342.TOTAL_STEPS == 4066
    assert x342.WARMUP_STEPS == 1333
    assert x342.SAMPLE_STEPS == 2733
    assert x342.HULL_FTT == pytest.approx(333.3333333333333, rel=1e-12)
    assert x342.analytic_wetted_area() == pytest.approx(126.30594035397053, rel=1e-12)


# --------------------------------------------------------------------------- #
# frozen decision rule (X21 prereg bands, not relaxed)
# --------------------------------------------------------------------------- #
def _verdict_for_ratio(ratio: float) -> str:
    """Mirror of the frozen rule as implemented in phase_analyze."""
    if 0.5 <= ratio <= 2.0:
        return "pipeline_sound_x21_supported"
    if ratio >= 5.0:
        return "pipeline_suspect_x21_not_supported"
    return "inconclusive_trigger_tiebreak_re1e4"


@pytest.mark.parametrize("ratio,expected", [
    (0.5, "pipeline_sound_x21_supported"),
    (1.0, "pipeline_sound_x21_supported"),
    (2.0, "pipeline_sound_x21_supported"),
    (2.4496075564454025, "inconclusive_trigger_tiebreak_re1e4"),
    (4.999, "inconclusive_trigger_tiebreak_re1e4"),
    (5.0, "pipeline_suspect_x21_not_supported"),
    (8.72, "pipeline_suspect_x21_not_supported"),
    (0.4999, "inconclusive_trigger_tiebreak_re1e4"),
    (0.0, "inconclusive_trigger_tiebreak_re1e4"),
])
def test_decision_rule_bands(ratio, expected):
    assert _verdict_for_ratio(ratio) == expected


# --------------------------------------------------------------------------- #
# stationarity three-piece (protocol section 4) on synthetic series
# --------------------------------------------------------------------------- #
def _three_piece(tail: list[float], block: int = 333) -> dict:
    half = len(tail) // 2
    m1 = sum(tail[:half]) / half
    m2 = sum(tail[half:]) / (len(tail) - half)
    split = 100.0 * abs(m1 - m2) / max(abs(m1), abs(m2), 1e-30)
    xs = list(range(len(tail)))
    mx = sum(xs) / len(xs)
    my = sum(tail) / len(tail)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, tail))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den > 0 else 0.0
    trend = 100.0 * abs(slope * len(tail)) / max(abs(my), 1e-30)
    ci95 = x342._block_ci95(tail, block)
    return {"split": split, "trend": trend, "ci95": ci95,
            "stationary": bool(split <= 2.0 and trend <= 1.0 and ci95 <= 1.0)}


def test_stationary_constant_series_passes():
    tail = [1.0] * 2733
    r = _three_piece(tail)
    assert r["stationary"]
    assert r["split"] == 0.0 and r["trend"] == 0.0 and r["ci95"] == 0.0


def test_period2_series_is_a_known_blind_spot():
    # pure period-2 (Nyquist) mode with zero net offset passes the three-piece
    # gate: the half-window means and FTT-block means both average it out.
    # This documents the known gate blind spot (cf. X338 observer sensitivity);
    # it is NOT a claim that period-2 force oscillation is stationary.
    tail = [1.0 + 0.5 * (1 if i % 2 == 0 else -1) for i in range(2733)]
    r = _three_piece(tail)
    assert r["stationary"]


def test_period2_with_midpoint_offset_fails():
    tail = [1.0 + 0.5 * (1 if i % 2 == 0 else -1) for i in range(2733)]
    half = len(tail) // 2
    tail = tail[:half] + [v + 0.2 for v in tail[half:]]
    r = _three_piece(tail)
    assert not r["stationary"]
    assert r["split"] > 2.0


def test_linear_drift_series_fails():
    tail = [1.0 + 0.001 * i for i in range(2733)]
    r = _three_piece(tail)
    assert not r["stationary"]
    assert r["trend"] > 1.0


def test_ci95_requires_eight_blocks():
    assert x342._block_ci95([1.0] * (8 * 333 - 1), 333) == float("inf")
    assert x342._block_ci95([1.0] * (8 * 333), 333) == 0.0


# --------------------------------------------------------------------------- #
# divergence handling in phase_analyze
# --------------------------------------------------------------------------- #
def test_analyze_detects_divergence(tmp_path):
    import torch
    state_dir = tmp_path / "div"
    state_dir.mkdir()
    forces = [1.0] * 1113 + [float("nan")] * (4066 - 1113)
    torch.save({"f": None, "n_done": 4066, "forces": forces, "re": 10000.0},
               state_dir / "x342_state.pt")
    out = state_dir / "out.json"
    r = x342.phase_analyze(str(state_dir), str(out))
    assert r["verdict"] == "diverged"
    assert r["C_T"] is None
    assert r["divergence"]["first_nan_step"] == 1113
    on_disk = json.loads(out.read_text())
    assert on_disk["verdict"] == "diverged"
    assert on_disk["C_T"] is None  # strict JSON, no NaN tokens


# --------------------------------------------------------------------------- #
# runner smoke: 20 steps at Re=1000 (container micro-smoke, ~3 s)
# --------------------------------------------------------------------------- #
def test_runner_smoke_20_steps(tmp_path):
    state_dir = tmp_path / "smoke"
    r = x342.phase_run(str(state_dir), 20, 1000.0)
    assert r["n_done"] == 20
    assert r["done"] is False
    st = __import__("torch").load(state_dir / "x342_state.pt", weights_only=False)
    assert len(st["forces"]) == 20
    assert all(math.isfinite(v) for v in st["forces"])
    # resume works and Re mismatch is rejected
    r2 = x342.phase_run(str(state_dir), 5, 1000.0)
    assert r2["n_done"] == 25
    with pytest.raises(SystemExit):
        x342.phase_run(str(state_dir), 5, 10000.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
