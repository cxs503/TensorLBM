"""X312 — tests of the proposed fail-closed continuity gate (counterexamples + archived replay).

Two layers:
* a predeclared mutation matrix M1..M8 on synthetic series, each of which the
  implemented two-long-window rule either accepts or cannot see, and which the
  proposed gate must classify fail-closed (M5 is the legitimate-accept guard);
* a read-only replay of the archived SP1-D1 three-arm series
  (``docs/suboff_accuracy/SP1_data/D1_{B0,A1,B2}_j*.json``) that binds every
  number to the in-tree data.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import x312_failclosed_gate as G  # noqa: E402

REPO = HERE.parent.parent
DOCS = REPO / "docs" / "suboff_accuracy"
PATCH = DOCS / "X312_sp1_d1_analysis_failclosed.patch"
FT = 2000.0


def _quiet(n: int = 4000, seed: int = 1, amp: float = 1.0e-6) -> list[float]:
    rng = np.random.default_rng(seed)
    return [1.0 + amp * float(v) for v in rng.standard_normal(n)]


def _job(name: str, series: list[float], index: int = 1) -> dict:
    return {
        "name": name,
        "driver": {"job_index": index, "start_step": 0},
        "series": {"ke_roi": series},
    }


@pytest.fixture(scope="module")
def archive() -> dict:
    return G.replay(DOCS)


# --- M1 burst of alternation: the long-window signed mean cancels ----------
def test_x312_M1_burst_alternation_old_rule_passes_proposed_rejects() -> None:
    series = _quiet(4000, seed=1)
    for t in range(2000, 2100):
        series[t] = 1.0 + 3.0e-3 * (-1.0) ** t
    old = G.old_rule_verdict(series, FT)
    assert old["pass"] is True  # the defect: a 100-step burst hides in the long means
    new = G.arm_verdict(series, [], FT)
    assert new["pass"] is False
    assert "continuity_trip" in new["fail_reasons"]
    w = new["continuity"]["widths"]
    assert w["250"]["n_trip"] > 0 and w["100"]["n_trip"] > 0 and w["20"]["n_trip"] > 0
    assert w["1000"]["n_trip"] == 0  # a 1000-step window dilutes the 100-step burst


# --- M2 linear drift cancels the alternation in the raw reading ------------
def test_x312_M2_drift_cancellation_is_rejected() -> None:
    a = 7.0e-4
    drift = 2.0 * a  # per step; cancels mean(x[1]-x[0]) of the pair-alternating term
    w = [1.0 + a * (-1.0) ** t + drift * t for t in range(250)]
    v = G.window_verdict(w)
    assert v["odd_even_rel_raw"] < 1.0e-9  # raw reading says "no alternation"
    assert v["odd_even_rel_detrended"] >= 1.0e-3
    assert v["criterion_1"] is False and v["trip"] is True
    assert v["odd_even_rel_worst"] == pytest.approx(v["odd_even_rel_detrended"])


# --- M3 one constituent job trips, the stitched series looks quiet ---------
def test_x312_M3_constituent_job_trip_fails_the_arm() -> None:
    # the width-20 spectral fragility (see the width-20 test below) is excluded
    # here so that the arm-level difference is the job trip alone
    good = _quiet(4000, seed=3)
    trip_series = [1.0 + 5.0e-3 * (-1.0) ** t for t in range(120)]
    jobs = [_job("j01", good, 1), _job("j02", trip_series, 2)]
    v = G.arm_verdict(good, jobs, FT, widths=(250, 100))
    assert v["pass"] is False
    assert v["fail_reasons"] == ["constituent_job_trip"]
    assert v["jobs"]["n_trip"] == 1 and v["jobs"]["tripped_jobs"] == ["j02"]
    # the same arm without the tripping job passes
    assert G.arm_verdict(good, [_job("j01", good, 1)], FT, widths=(250, 100))["pass"] is True


# --- M4 Nyquist component above the amplitude gate -------------------------
def test_x312_M4_nyquist_component_trips_criterion_2() -> None:
    ny = [1.0 + 5.0e-3 * (-1.0) ** t for t in range(4000)]
    v = G.window_verdict(ny[:250])
    assert v["nyquist_amp_rel"] == pytest.approx(5.0e-3, rel=0.05)
    assert v["trip_criterion_2"] is True and v["trip"] is True
    arm = G.arm_verdict(ny, [], FT)
    assert arm["pass"] is False and "continuity_trip" in arm["fail_reasons"]


# --- M5 legitimate accept: clean quiet series must pass --------------------
def test_x312_M5_clean_series_is_accepted() -> None:
    # widths >= 100: a clean series must be accepted (guard against a gate
    # that rejects everything); the width-20 spectral fragility is tested apart
    assert G.arm_verdict(_quiet(4000, seed=3), [], FT, widths=(1000, 250, 100))["pass"] is True
    t = np.arange(4000)
    eps = np.random.default_rng(4).standard_normal(4000) * 1.0e-7
    smooth = [float(1.0 + 0.01 * math.sin(2.0 * math.pi * i / 400.0) + eps[i]) for i in t]
    r = G.arm_verdict(smooth, [], FT, widths=(1000, 250, 100))
    assert r["pass"] is True, r["fail_reasons"]
    # criterion 1 never trips on a quiet series at any predeclared width
    for seed in (1, 2, 3, 4, 5, 6):
        c = G.scan_continuity(_quiet(4000, seed=seed), widths=(20,))["widths"]["20"]
        assert c["n_trip_criterion_1"] == 0, seed


def test_x312_width20_spectral_fragility_is_measured(archive: dict) -> None:
    w = archive["white_noise_width20"]
    assert w["width"] == 20 and w["n_seeds"] == 6
    assert w["criterion_1_trips_total"] == 0
    # the limitation is real and must stay visible in the artifact
    assert w["seeds_with_any_trip"] >= 1
    assert w["max_trip_fraction"] < 0.01
    # but the wider predeclared widths trip on the archived control arm alone
    widths = archive["arms"]["B0"]["proposed_gate"]["continuity"]["widths"]
    for wd in ("1000", "250", "100"):
        assert widths[wd]["n_trip"] > 0, wd


# --- M6..M8 fail-closed guards --------------------------------------------
def test_x312_M6_zero_series_fails_closed() -> None:
    r = G.arm_verdict([0.0] * 4000, [], FT)
    assert r["pass"] is False and r["fail_reasons"] == ["non_positive_scale"]


def test_x312_M7_short_series_fails_closed() -> None:
    r = G.arm_verdict(_quiet(1000), [], FT)
    assert r["pass"] is False and "span_below_two_flow_throughs" in r["fail_reasons"]


def test_x312_M8_non_finite_series_fails_closed() -> None:
    bad = _quiet(4000, seed=1)
    bad[10] = float("nan")
    r = G.arm_verdict(bad, [], FT)
    assert r["pass"] is False and r["fail_reasons"] == ["non_finite_sample"]


# --- archived replay: the flags and the decision ---------------------------
def test_x312_archived_replay_reproduces_implemented_and_flips_b0(archive: dict) -> None:
    assert archive["widths"] == [1000, 250, 100, 20]
    arms = archive["arms"]
    assert set(arms) == {"B0", "A1", "B2"}
    for arm in ("B0", "A1", "B2"):
        a = arms[arm]
        assert a["stitched_steps"] == 4000
        assert a["published"] is not None
        # the implemented rule reproduces the published pass flag and readings
        assert a["implemented_rule_reproduces_published"] is True
        assert a["implemented_rule"]["pass"] == a["published"]["pass"]
        assert a["implemented_rule"]["full_window_odd_even_rel"] == pytest.approx(
            a["published"]["full_window_odd_even_rel"], rel=1e-12
        )
        assert a["implemented_rule"]["late_half_odd_even_rel"] == pytest.approx(
            a["published"]["late_half_odd_even_rel"], rel=1e-12
        )
    # published flags: B0 passes the implemented gate; A1 and B2 fail
    assert arms["B0"]["published"]["pass"] is True
    assert arms["A1"]["published"]["pass"] is False
    assert arms["B2"]["published"]["pass"] is False
    # proposed gate: B0 flips, A1/B2 stay failed
    assert arms["B0"]["proposed_gate"]["pass"] is False
    assert arms["B0"]["gate_flag_flip"] is True
    assert arms["A1"]["proposed_gate"]["pass"] is False
    assert arms["B2"]["proposed_gate"]["pass"] is False
    assert arms["A1"]["gate_flag_flip"] is False
    assert arms["B2"]["gate_flag_flip"] is False
    # the lane decision is unchanged
    assert archive["lane_decision"]["implemented"] == "FAIL"
    assert archive["lane_decision"]["proposed"] == "FAIL"
    assert archive["lane_decision"]["unchanged"] is True


def test_x312_archived_replay_continuity_and_drift_numbers(archive: dict) -> None:
    b0 = archive["arms"]["B0"]
    widths = b0["proposed_gate"]["continuity"]["widths"]
    for w in ("1000", "250", "100", "20"):
        assert widths[w]["n_trip"] > 0, w
        assert widths[w]["n_windows"] == 4000 - int(w) + 1
    # first post-warm-up trip at the X310 audit width 250 lies after step 1000
    first250 = widths["250"]["first_trip_step_1based"]
    assert first250 is not None and 1000 <= first250 <= 2000
    # drift-robust reading of the control arm's late half exceeds the raw one
    o = b0["implemented_rule"]
    assert o["late_half_detrend_over_raw"] >= 1.5
    # per-job trips: the arm is not a single trajectory
    assert b0["proposed_gate"]["jobs"]["n_trip"] >= 1
    for arm in ("A1", "B2"):
        assert archive["arms"][arm]["proposed_gate"]["continuity"]["widths"]["250"]["n_trip"] > 0


# --- the companion patch -----------------------------------------------
def test_x312_patch_applies_cleanly_and_is_minimal() -> None:
    assert PATCH.exists()
    text = PATCH.read_text(encoding="utf-8")
    assert "tools/suboff_accuracy/sp1_d1_analysis.py" in text
    for name in ("CONTINUITY_WIDTHS", "detrend_window", "continuity_gate", "job_criterion_trips"):
        assert name in text
    # the patch only touches one file
    touched = [ln for ln in text.splitlines() if ln.startswith("+++ ")]
    assert touched == ["+++ b/tools/suboff_accuracy/sp1_d1_analysis.py"]
    proc = subprocess.run(
        ["git", "apply", "--check", str(PATCH)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
