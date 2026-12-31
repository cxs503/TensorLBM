#!/usr/bin/env python3
"""Invariant, mechanism and fail-closed tests for the X310 gate audit.

The tests assert invariants and pre-declared mutation effects, not mere
execution:

* the metric implementations reproduce closed-form values on synthetic
  signals (pure period-2, drift only, phase flip, trend + oscillation);
* the fail-open mechanism of the audited gate (long-window cancellation of a
  locally strong alternation) is demonstrated end to end on a synthetic arm;
* the stitching rule, the dropped-tail rule and the resume-reproducibility
  test behave as documented, including on a divergent resume;
* the committed audit JSON is reproduced field by field by a fresh run on the
  committed evidence file;
* eleven pre-declared mutations of the evidence flip the audit's findings in
  the pre-declared direction, so the audit gate can fail.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))

import x310_sp1_d1_gate_audit as x310  # noqa: E402

EVIDENCE = ROOT / "docs" / "suboff_accuracy" / "X310_sp1_d1_gate_audit_series.json"
AUDIT = ROOT / "docs" / "suboff_accuracy" / "X310_sp1_d1_gate_audit.json"


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _committed_audit() -> dict:
    return json.loads(AUDIT.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# metric implementations against closed-form values
# --------------------------------------------------------------------------
def test_odd_even_of_pure_period2_is_peak_to_peak_over_mean() -> None:
    m, a = 20.0, 0.05
    x = [m + a * ((-1.0) ** t) for t in range(400)]
    out = x310.odd_even(x)
    assert out["odd_even_rel"] == pytest.approx(2.0 * a / m, rel=1e-12)
    assert out["alternation_index"] == pytest.approx(2.0 * a / m, rel=1e-12)
    assert out["coherence"] == pytest.approx(1.0, rel=1e-12)


def test_odd_even_of_a_pure_drift_equals_the_drift_bias() -> None:
    m, d = 20.0, 1.0e-3
    x = [m + d * t for t in range(400)]
    out = x310.odd_even(x)
    scale = float(np.mean(np.abs(x)))
    assert out["odd_even_rel"] == pytest.approx(d / scale, rel=1e-12)
    assert x310.drift_bias(x) == pytest.approx(d / scale, rel=1e-12)


def test_odd_even_is_invariant_to_the_pairing_phase() -> None:
    m, a = 20.0, 0.05
    x = [m + a * ((-1.0) ** t) for t in range(401)]
    assert x310.odd_even(x)["odd_even_rel"] == pytest.approx(
        x310.odd_even(x[1:])["odd_even_rel"], rel=1e-12)


def test_nyquist_amplitude_of_pure_period2() -> None:
    m, a = 20.0, 0.05
    x = [m + a * ((-1.0) ** t) for t in range(400)]
    ny = x310.nyquist(x)
    # the linear detrend is not orthogonal to the alternation, so the estimate
    # carries a small bias (about 2e-5 relative here)
    assert ny["nyquist_amp_rel"] == pytest.approx(a / m, rel=1e-3)
    assert ny["dominant_is_nyquist"] is True
    assert ny["dominant_period_steps"] == pytest.approx(2.0, rel=1e-12)


def test_nyquist_ignores_a_linear_trend() -> None:
    m, a, d = 20.0, 0.05, 5.0e-3
    plain = [m + a * ((-1.0) ** t) for t in range(400)]
    trended = [m + d * t + a * ((-1.0) ** t) for t in range(400)]
    assert x310.nyquist(trended)["nyquist_amp_rel"] == pytest.approx(
        x310.nyquist(plain)["nyquist_amp_rel"], rel=5.0e-2)


def test_window_reading_trips_on_a_strong_alternation() -> None:
    m, a = 20.0, 0.05
    x = [m + a * ((-1.0) ** t) for t in range(400)]
    rep = x310.window_reading(x)
    assert rep["prereg_criterion_1_odd_even"] is False
    assert "odd_even_rel" in rep["gate_trips"]
    assert rep["label"] == "period2"


# --------------------------------------------------------------------------
# synthetic arms: mechanism of the fail-open gate, stitching and resumes
# --------------------------------------------------------------------------
def _job(job_index: int, start: int, done: int, series, rc: int = 0,
         ckpt: int | None = None, **kw) -> dict:
    rec = {
        "source_file": f"synthetic_j{job_index:02d}.json",
        "source_sha256": "0" * 64,
        "name": f"synthetic_j{job_index:02d}",
        "job_index": job_index,
        "start_step_reported": start,
        "steps_completed": done,
        "rc": rc,
        "checkpoint_step": ckpt,
        "resume": job_index > 1,
        "dtype_observed": "torch.float64",
        "inlet_sponge": False,
        "far_field_once": False,
        "wall_s": None,
        "s_per_step": None,
        "own_gate_pass": None,
        "own_gate_full_dke": None,
        "own_gate_late_dke": None,
        "own_gate_trips_full": None,
        "series": {"ke_roi": [float(v) for v in series], "ct_cv": [float(v) for v in series]},
        "configuration": {},
        "analysis_field": {"roi_region": None, "roi_shape": None, "full_domain_nyquist": None},
    }
    rec.update(kw)
    return rec


def _arm_state(series, flow_through_steps: float | None = None) -> dict:
    n = len(series)
    ft = float(flow_through_steps if flow_through_steps is not None else n / 2.0)
    st = x310.stitch_arm([_job(1, 0, n, series, rc=0, ckpt=n)])
    st["configuration"] = {"flow_through_steps": ft}
    return st


def _burst_alternation(n: int, m: float = 20.0, a: float = 0.05, width: int = 100) -> list[float]:
    """Two opposite-phase alternation bursts on a constant background.

    The bursts cancel in the full-window mean and contribute only
    ``width/n * 2a/m`` to the late-half mean, while a sub-window inside a
    burst reads the full ``2a/m``.
    """
    x = np.full(n, m, dtype=np.float64)
    t = np.arange(width)
    x[0:width] = m + a * ((-1.0) ** t)
    x[n // 2:n // 2 + width] = m - a * ((-1.0) ** t)
    return [float(v) for v in x]


def test_long_window_mean_cancels_a_locally_strong_alternation() -> None:
    x = _burst_alternation(4000)
    full = x310.window_reading(x)
    late = x310.window_reading(x[2000:])
    one_block = x310.window_reading(x[0:100])
    assert full["dke_odd_even_rel"] < 1.0e-12
    assert late["dke_odd_even_rel"] < 1.0e-3
    assert one_block["dke_odd_even_rel"] == pytest.approx(5.0e-3, rel=1e-9)
    assert full["prereg_criterion_1_odd_even"] is True
    assert one_block["prereg_criterion_1_odd_even"] is False


def test_as_implemented_gate_passes_where_the_continuity_reading_fails() -> None:
    st = _arm_state(_burst_alternation(4000), flow_through_steps=2000.0)
    arm = x310.analyse_arm("B0", st, 4000)
    assert arm["gate"]["pass"] is True
    assert arm["readings"]["as_implemented_window_means"] is True
    assert arm["readings"]["continuity_whole_run"] is False
    assert arm["readings"]["continuity_whole_run_per_width"]["width_100"] is False
    assert arm["scans"]["subwindows_after_1000_fine"]["n_windows_at_or_above_gate"] > 0
    assert arm["block_envelope"]["n_blocks_at_or_above_gate"] > 0


def test_continuity_reading_passes_on_a_quiet_series() -> None:
    x = [20.0 + 1.0e-9 * np.sin(0.01 * t) for t in range(4000)]
    arm = x310.analyse_arm("B0", _arm_state(x, flow_through_steps=2000.0), 4000)
    assert arm["gate"]["pass"] is True
    assert arm["readings"]["continuity_whole_run"] is True


def test_stitch_keeps_a_stopped_job_only_up_to_its_checkpoint() -> None:
    first = [20.0 + 0.001 * t for t in range(100)]
    second = [20.0 + 0.001 * (100 + t) for t in range(20)]
    st = x310.stitch_arm([
        _job(1, 0, 100, first, rc=3, ckpt=80),
        _job(2, 80, 20, second, rc=0, ckpt=100),
    ])
    assert st["steps"] == 100
    assert st["jobs"][0]["steps_kept"] == 80
    assert st["jobs"][0]["dropped_tail_steps"] == 20
    assert st["errors"] == []
    assert len(st["series"]["ke_roi"]) == 100


def test_stitch_reports_an_unresolvable_gap() -> None:
    st = x310.stitch_arm([
        _job(1, 0, 50, [20.0] * 50, rc=0, ckpt=50),
        _job(2, 200, 10, [20.0] * 10, rc=0, ckpt=210),
    ])
    assert st["errors"], "a gap that no documented inference rule explains must be reported"


def test_resume_reproducibility_flags_a_divergent_rerun() -> None:
    first = [20.0 + 1.0e-4 * t for t in range(100)]
    tail = first[80:100]
    second = [v * (1.0 + 1.0e-3) for v in tail] + [20.0 + 1.0e-4 * (100 + t) for t in range(20)]
    st = x310.stitch_arm([
        _job(1, 0, 100, first, rc=3, ckpt=80),
        _job(2, 80, 40, second, rc=0, ckpt=120),
    ])
    info = x310.seam_and_resumption(st)
    assert info["n_divergent_resumes"] == 1
    assert info["divergent_resumes"][0]["seam_step"] == 80
    assert info["max_dropped_tail_vs_rerun_rel_diff"] > 1.0e-6


def test_resume_reproducibility_accepts_an_exact_rerun() -> None:
    first = [20.0 + 1.0e-4 * t for t in range(100)]
    second = first[80:100] + [20.0 + 1.0e-4 * (100 + t) for t in range(20)]
    st = x310.stitch_arm([
        _job(1, 0, 100, first, rc=3, ckpt=80),
        _job(2, 80, 40, second, rc=0, ckpt=120),
    ])
    info = x310.seam_and_resumption(st)
    assert info["n_divergent_resumes"] == 0
    assert info["max_dropped_tail_vs_rerun_rel_diff"] == 0.0


# --------------------------------------------------------------------------
# committed evidence: reproducibility and data-driven findings
# --------------------------------------------------------------------------
def _finding(result: dict, fid: str) -> dict:
    return next(f for f in result["findings"] if f["id"] == fid)


def test_committed_audit_is_reproduced_field_by_field() -> None:
    result = x310.audit(_evidence())
    assert x310.deep_diff(result, _committed_audit()) == []


def test_published_table_is_reproduced_bitwise() -> None:
    result = x310.audit(_evidence())
    for arm in x310.ARMS:
        comp = result["comparisons"][arm]
        assert comp["all_match"] is True, [r for r in comp["rows"] if r["status"] != "match"][:5]
        assert comp["max_rel_diff"] == 0.0
    assert result["internal_consistency"]["all_arms_series_length_ok"] is True
    assert result["internal_consistency"]["all_arms_steps_ok"] is True


def test_headline_findings_are_present_and_data_driven() -> None:
    result = x310.audit(_evidence())
    f1 = _finding(result, "F1")
    assert f1["severity"] == "high"
    assert f1["evidence"]["n_divergent_resumes"] == 1
    seam = f1["evidence"]["divergent_resumes"]["A1"][0]
    assert seam["seam_step"] == 1870
    assert seam["dropped_tail_vs_rerun_max_rel_diff"] > 1.0e-4
    loc = f1["evidence"]["artifact_localisation"]["A1"][0]
    assert loc["blocks_at_or_above_gate_before_seam"] == 0
    assert loc["blocks_at_or_above_gate_from_seam"] > 0
    f2 = _finding(result, "F2")
    assert f2["evidence"]["arms_passing_as_implemented_but_failing_continuity"] == ["B0"]
    assert f2["evidence"]["B0_fine_windows_at_or_above_gate"] > 0
    assert result["disposition"]["d1_decision_reproduced"] is True


# --------------------------------------------------------------------------
# pre-declared mutations: the audit gate must be able to fail
# --------------------------------------------------------------------------
def _mutate(fn) -> dict:
    ev = copy.deepcopy(_evidence())
    fn(ev)
    return ev


def _a1_tail_index(ev: dict, source_file: str) -> int:
    rows = ev["arms"]["A1"]["jobs"]
    return next(i for i, r in enumerate(rows) if r["source_file"] == source_file)


def test_mutation_m1_truncated_series_breaks_internal_consistency() -> None:
    def m(ev: dict) -> None:
        for key in x310.SERIES_KEYS:
            ev["arms"]["B0"]["series"][key] = ev["arms"]["B0"]["series"][key][:-1]
    result = x310.audit(_mutate(m))
    assert result["internal_consistency"]["all_arms_series_length_ok"] is False
    assert result["arms"]["B0"]["series_length_ok"] is False


def test_mutation_m2_swapped_pair_breaks_the_published_comparison() -> None:
    def m(ev: dict) -> None:
        ke = ev["arms"]["B0"]["series"]["ke_roi"]
        ke[1000], ke[1001] = ke[1001], ke[1000]
    result = x310.audit(_mutate(m))
    assert result["comparisons"]["B0"]["all_match"] is False
    assert result["comparisons"]["B0"]["max_rel_diff"] > 0.0


def test_mutation_m3_reflected_late_window_breaks_the_published_comparison() -> None:
    def m(ev: dict) -> None:
        ke = ev["arms"]["B0"]["series"]["ke_roi"]
        mean = float(np.mean(ke[3000:]))
        ev["arms"]["B0"]["series"]["ke_roi"] = ke[:3000] + [2.0 * mean - v for v in ke[3000:]]
    result = x310.audit(_mutate(m))
    assert result["comparisons"]["B0"]["all_match"] is False


def test_mutation_m4_quiet_control_removes_the_fail_open_finding() -> None:
    def m(ev: dict) -> None:
        smooth = [20.0 + 1.0e-9 * float(np.sin(0.01 * t)) for t in range(4000)]
        ev["arms"]["B0"]["series"]["ke_roi"] = smooth
        ev["arms"]["B0"]["series"]["ct_cv"] = smooth
    result = x310.audit(_mutate(m))
    f2 = _finding(result, "F2")
    assert f2["evidence"]["arms_passing_as_implemented_but_failing_continuity"] == []
    assert result["arms"]["B0"]["readings"]["continuity_whole_run"] is True


def test_mutation_m5_repaired_resume_removes_the_artifact_finding() -> None:
    def m(ev: dict) -> None:
        arm = ev["arms"]["A1"]
        i = _a1_tail_index(ev, "D1_A1_j08.json")
        seam = int(arm["jobs"][i]["stitched_end_step"])
        tail = arm["tails"][i]
        arm["tails"][i] = list(arm["series"]["ke_roi"][seam:seam + len(tail)])
    result = x310.audit(_mutate(m))
    f1 = _finding(result, "F1")
    assert f1["evidence"]["n_divergent_resumes"] == 0
    assert f1["severity"] == "informational"


def test_mutation_m6_published_gate_flag_is_checked() -> None:
    def m(ev: dict) -> None:
        ev["published_results"]["arms"]["B0"]["gate"]["pass"] = False
    result = x310.audit(_mutate(m))
    assert result["comparisons"]["B0"]["all_match"] is False
    bad = [r for r in result["comparisons"]["B0"]["rows"] if r["status"] != "match"]
    assert any(r["field"] == "gate.pass" for r in bad)


def test_mutation_m7_perturbed_published_value_is_detected() -> None:
    def m(ev: dict) -> None:
        gate = ev["published_results"]["arms"]["B0"]["gate"]["late_half"]
        gate["dke_odd_even_rel"] = gate["dke_odd_even_rel"] * 1.01
    result = x310.audit(_mutate(m))
    assert result["comparisons"]["B0"]["all_match"] is False
    assert result["comparisons"]["B0"]["max_rel_diff"] == pytest.approx(1.0 - 1.0 / 1.01, rel=1e-6)


def test_mutation_m8_published_verdict_is_checked() -> None:
    def m(ev: dict) -> None:
        ev["published_results"]["decision"]["verdict"] = "PASS"
        ev["published_results"]["decision"]["d3_may_be_dispatched"] = True
    result = x310.audit(_mutate(m))
    assert result["disposition"]["d1_decision_reproduced"] is False


def test_mutation_m9_kept_steps_mismatch_is_detected() -> None:
    def m(ev: dict) -> None:
        ev["arms"]["A1"]["jobs"][0]["steps_kept"] -= 10
    result = x310.audit(_mutate(m))
    assert result["arms"]["A1"]["series_length_matches_kept_steps"] is False
    assert result["internal_consistency"]["all_arms_series_length_matches_kept_steps"] is False


def test_mutation_m10_constant_control_removes_every_finding_on_that_arm() -> None:
    def m(ev: dict) -> None:
        ev["arms"]["B0"]["series"]["ke_roi"] = [20.0] * 4000
        ev["arms"]["B0"]["series"]["ct_cv"] = [0.0] * 4000
    result = x310.audit(_mutate(m))
    assert result["comparisons"]["B0"]["all_match"] is False
    assert _finding(result, "F2")["evidence"]["arms_passing_as_implemented_but_failing_continuity"] == []


def test_mutation_m11_coherent_alternation_fails_both_readings() -> None:
    def m(ev: dict) -> None:
        ke = ev["arms"]["B0"]["series"]["ke_roi"]
        ev["arms"]["B0"]["series"]["ke_roi"] = [v + 0.05 * ((-1.0) ** t) for t, v in enumerate(ke)]
    result = x310.audit(_mutate(m))
    f2 = _finding(result, "F2")
    assert result["arms"]["B0"]["gate"]["pass"] is False
    assert result["arms"]["B0"]["readings"]["continuity_whole_run"] is False
    assert f2["evidence"]["arms_passing_as_implemented_but_failing_continuity"] == []


def test_mutation_m12_second_divergent_resume_is_counted() -> None:
    def m(ev: dict) -> None:
        arm = ev["arms"]["A1"]
        i = _a1_tail_index(ev, "D1_A1_j01.json")
        seam = int(arm["jobs"][i]["stitched_end_step"])
        tail = arm["tails"][i]
        arm["tails"][i] = [v * 1.001 for v in arm["series"]["ke_roi"][seam:seam + len(tail)]]
    result = x310.audit(_mutate(m))
    assert _finding(result, "F1")["evidence"]["n_divergent_resumes"] == 2
