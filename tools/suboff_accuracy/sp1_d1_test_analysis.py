"""SP1-D1: tests of the gate readings, growth-rate fits and the prereg decision.

The fits are exercised on synthetic sequences with a known growth rate, the
gate on a truth table of synthetic signals, the stitching on synthetic job
records and the decision on the prereg's falsification clauses.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sp1_d1_analysis as A  # noqa: E402
import sp1_period2 as p2  # noqa: E402


def _period2(n: int, amp: float, rate: float = 0.0, base: float = 1.0) -> list[float]:
    return [base + amp * math.exp(rate * t) * (-1.0) ** t for t in range(n)]


def _background(n: int, amp: float = 1.0e-3, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    return [amp * float(rng.standard_normal()) for _ in range(n)]


def _with_background(series: list[float], amp: float = 1.0e-3, seed: int = 3) -> list[float]:
    return [v + b for v, b in zip(series, _background(len(series), amp, seed))]


def test_sp1_d1_growth_rate_recovers_synthetic_rate() -> None:
    for rate in (0.01, -0.005, 0.0):
        series = _period2(2000, 1.0e-4, rate)
        fit = A.fit_growth_rate(series, block=20, first=1000)
        assert fit["window_steps"] == 1000 and fit["n_blocks"] == 50
        assert fit["rate_per_step"] == pytest.approx(rate, abs=2.0e-4)
        assert fit["tool_rate_per_step"] == pytest.approx(rate, abs=2.0e-4)
        assert fit["abs_delta_rate_per_step"] == pytest.approx(rate, abs=2.0e-4)
        if rate != 0.0:
            assert fit["r2"] is not None and fit["r2"] > 0.99
    # a linear drift of the mean must not leak into the primary estimator
    series = [1.0 + 1.0e-3 * t + 1.0e-5 * math.exp(0.004 * t) * (-1.0) ** t for t in range(2000)]
    fit = A.fit_growth_rate(series, block=20, first=1000)
    assert fit["rate_per_step"] == pytest.approx(0.004, abs=3.0e-4)
    # the plain block odd/even estimator is contaminated by the drift (known)
    assert abs(fit["tool_rate_per_step"] - 0.004) > 3.0e-4
    # deterministic noise: the estimate stays within 10 % of the true rate
    noisy = [v + b for v, b in zip(_period2(2000, 1.0e-4, 0.006), _background(2000, 1.0e-6, 7))]
    fit = A.fit_growth_rate(noisy, block=20, first=1000)
    assert fit["rate_per_step"] == pytest.approx(0.006, rel=0.1)
    # a series without any period-2 component has no measurable rate
    fit = A.fit_growth_rate(_background(2000, 1.0e-3, 5), block=20, first=1000)
    assert fit["rate_per_step"] is None or abs(fit["rate_per_step"]) < 0.002


def test_sp1_d1_envelopes() -> None:
    x = [2.0 + 3.0e-4 * (-1.0) ** (t + 1) for t in range(200)]
    y = [2.0 + 3.0e-4 * (-1.0) ** t for t in range(200)]
    assert A.amplitude_envelope(x, 20) == pytest.approx(A.amplitude_envelope(y, 20))
    assert A.amplitude_envelope(x, 20)[0] == pytest.approx(6.0e-4)
    assert A.amplitude_envelope([1.0, 1.0, 1.0], 20) == []
    assert A.detrended_nyquist_envelope(x, 20) == pytest.approx([-3.0e-4] * 10)
    assert A.detrended_nyquist_envelope(y, 20) == pytest.approx([3.0e-4] * 10)
    drift = [1.0 + 5.0e-3 * t for t in range(200)]
    assert A.detrended_nyquist_envelope(drift, 20) == pytest.approx([0.0] * 10, abs=1e-12)
    assert A.detrended_nyquist_envelope([1.0, 2.0], 20) == []


def test_sp1_d1_gate_truth_table() -> None:
    # broadband background, no coherent Nyquist component: gate clear
    r = A.window_reading(_with_background([1.0] * 2000))
    assert r["prereg_criterion_1_odd_even"] and r["prereg_criterion_2_nyquist"]
    assert r["gate_trips"] == [] and r["tool_gate_pass"]
    # period-2 above the gate (odd_even_rel is the peak-to-peak amplitude)
    r = A.window_reading(_with_background(_period2(2000, 2.0e-3)))
    assert r["dke_odd_even_rel"] == pytest.approx(4.0e-3, rel=2e-2)
    assert not r["prereg_criterion_1_odd_even"] and not r["prereg_criterion_2_nyquist"]
    assert "odd_even_rel" in r["gate_trips"] and "nyquist_peak" in r["gate_trips"]
    assert r["label"] == "period2"
    # pure period-2 above the gate, no background
    r = A.window_reading(_period2(2000, 2.0e-3))
    assert r["dke_odd_even_rel"] == pytest.approx(4.0e-3, rel=1e-6)
    assert "odd_even_rel" in r["gate_trips"] and "nyquist_peak" in r["gate_trips"]
    # period-2 below the gate: reported, not tripped (the gate is relative)
    r = A.window_reading(_with_background(_period2(2000, 1.0e-4)))
    assert r["prereg_criterion_1_odd_even"] and r["prereg_criterion_2_nyquist"]
    assert r["gate_trips"] == []
    # period-4 grid-scale oscillation above the gate
    r = A.window_reading(_with_background([1.0 + 2.0e-3 * math.cos(math.pi * t / 2.0) for t in range(2000)]))
    assert "short_period_peak" in r["gate_trips"] and r["label"] == "grid_scale_oscillation"
    assert not r["tool_gate_pass"]
    # monotone drift: gate clear, protocol drift label
    r = A.window_reading(_with_background([1.0 + 1.0e-3 * t for t in range(2000)]))
    assert r["gate_trips"] == [] and r["label"] in ("transient", "nonstationary")
    # literal prereg criterion 2 is stricter than the tool trip: a Nyquist
    # amplitude above 1e-3 of the scale that is not the dominant bin
    series = [1.0 + 5.0e-3 * (-1.0) ** t + 0.2 * math.sin(2.0 * math.pi * t / 7.0) for t in range(2000)]
    r = A.window_reading(series)
    assert r["nyquist_amp_rel"] > p2.GATE_NYQUIST_AMP_REL
    assert "nyquist_peak" not in r["gate_trips"]
    assert not r["prereg_criterion_2_nyquist"]


def test_sp1_d1_subwindow_scan_finds_burst_after_step_1000() -> None:
    series = _period2(4000, 1.0e-5)
    for t in range(1500, 1750):
        series[t] += 5.0e-3 * (-1.0) ** t
    scan = A.subwindow_scan(series)
    assert scan["n_windows"] == 12
    assert not scan["odd_even_never_reaches_gate"]
    assert scan["max_dke_odd_even_rel"]["start_step"] == 1501
    quiet = A.subwindow_scan(_period2(4000, 1.0e-5))
    assert quiet["odd_even_never_reaches_gate"]


def _job(start: int, steps: int, *, rc: int = 0, ckpt: int | None = None, offset: float = 0.0, job_index: int = 1) -> dict[str, Any]:
    return {
        "name": "fake",
        "run": {"steps_completed": steps, "rc": rc, "wall_s": 1.0, "s_per_step": 0.1},
        "driver": {
            "job_index": job_index,
            "start_step": start,
            "checkpoint_step": ckpt,
            "target_step": start + steps,
            "dtype_observed": "torch.float64",
            "inlet_sponge": False,
            "far_field_once": False,
        },
        "series": {k: [offset + start + i for i in range(steps)] for k in A.SERIES_KEYS},
        "configuration": {"flow_through_steps": 2000.0, "grid": [120, 60, 60]},
        "analysis": {},
    }


def test_sp1_d1_stitch_uses_checkpoint_of_budget_stopped_jobs() -> None:
    a = _job(0, 10, job_index=1)
    b = _job(10, 20, offset=100.0, job_index=2)
    st = A.stitch([b, a])
    assert st["steps"] == 30
    assert st["series"]["ke_roi"][9] == 9.0 and st["series"]["ke_roi"][10] == 110.0
    # a budget-stopped job only counts up to its checkpoint
    c = _job(0, 9, rc=3, ckpt=6, job_index=1)
    d = _job(6, 10, offset=50.0, job_index=2)
    st = A.stitch([c, d])
    assert st["steps"] == 16
    assert st["series"]["ke_roi"][5] == 5.0 and st["series"]["ke_roi"][6] == 56.0
    # a budget-stopped job without checkpoint contributes nothing
    st = A.stitch([_job(0, 9, rc=3, job_index=1), _job(0, 10, job_index=2)])
    assert st["steps"] == 10
    with pytest.raises(ValueError):
        A.stitch([_job(0, 10), _job(12, 10)])


def _arm(rate: float | None, *, gate: bool, quiet: bool = True, dtype_ok: bool = True, steps_ok: bool = True) -> dict[str, Any]:
    return {
        "growth": {"late_half": {"rate_per_step": rate, "tool_rate_per_step": rate}},
        "gate": {"pass": gate},
        "subwindows_after_1000": {"odd_even_never_reaches_gate": quiet},
        "dtype_ok": dtype_ok,
        "steps_ok": steps_ok,
    }


def test_sp1_d1_decision_truth_table() -> None:
    grows = _arm(0.01, gate=False)
    ok = _arm(-0.001, gate=True)
    d = A.decide({"A1": _arm(-0.001, gate=True, steps_ok=False), "B0": grows, "B2": grows})
    assert d["verdict"] == "INCOMPLETE" and not d["d3_may_be_dispatched"]
    d = A.decide({"A1": ok, "B0": grows, "B2": grows})
    assert d["verdict"] == "PASS" and d["d3_may_be_dispatched"]
    assert not d["tool_estimator_would_falsify"]
    d = A.decide({"A1": _arm(0.004, gate=False), "B0": grows, "B2": grows})
    assert d["verdict"] == "FAIL" and not d["d3_may_be_dispatched"]
    assert any("0.002" in c for c in d["falsification_clauses_triggered"])
    d = A.decide({"A1": _arm(0.004, gate=True), "B0": grows, "B2": grows})
    assert d["verdict"] == "FAIL"
    d = A.decide({"A1": _arm(-0.001, gate=True, quiet=False), "B0": grows, "B2": grows})
    assert d["verdict"] == "FAIL"
    assert any("1e-3" in c for c in d["falsification_clauses_triggered"])
    d = A.decide({"A1": _arm(0.004, gate=False), "B0": _arm(0.0, gate=True), "B2": grows})
    assert d["verdict"] == "FAIL"
    assert any("B0 shows no growth" in c for c in d["falsification_clauses_triggered"])
    d = A.decide({"A1": ok, "B0": _arm(0.0, gate=True), "B2": grows})
    assert d["verdict"] == "PASS_NO_CONTRAST" and d["d3_may_be_dispatched"]
    d = A.decide({"A1": _arm(-0.001, gate=True, dtype_ok=False), "B0": grows, "B2": grows})
    assert d["verdict"] == "INCOMPLETE" and not d["d3_may_be_dispatched"]
    d = A.decide({"A1": _arm(None, gate=False), "B0": grows, "B2": grows})
    assert d["verdict"] == "FAIL"


def test_sp1_d1_seed_comparison() -> None:
    b0 = {
        "growth": {"late_half": {"rate_per_step": 0.004, "last_block_abs_delta": 2.0e-4}, "full": {"first_block_abs_delta": 1.0e-6}},
        "block_envelope": {"first_block_at_or_above_gate_step": 1901, "last_window_max": 1.8e-2},
    }
    b2 = {
        "growth": {"late_half": {"rate_per_step": 0.008, "last_block_abs_delta": 4.0e-4}, "full": {"first_block_abs_delta": 1.0e-4}},
        "block_envelope": {"first_block_at_or_above_gate_step": 1301, "last_window_max": 1.4e-2},
    }
    s = A.seed_comparison(b0, b2)
    assert s["rate_ratio_fp32_over_fp64"] == pytest.approx(2.0)
    assert s["seed_ratio_fp32_over_fp64"] == pytest.approx(100.0)
    assert s["fp32_grows_at_least_as_fast"]
    assert s["fp32_first_block_above_gate_step"] < s["fp64_first_block_above_gate_step"]
    assert s["fp64_last_window_max_block_amplitude"] == pytest.approx(1.8e-2)


def test_sp1_d1_stitch_infers_start_of_aborted_job() -> None:
    # a job that aborted at its first checkpoint (driver block not written)
    job = _job(0, 50, rc=4, ckpt=1200, job_index=3)
    st = A.stitch([_job(0, 366, job_index=1), _job(366, 784, offset=10.0, job_index=2), job])
    assert st["steps"] == 1200
    assert st["jobs"][-1]["start_step_inferred"] is True
    assert st["jobs"][-1]["start_step"] == 1150
    assert st["jobs"][-1]["steps_kept"] == 50
    # a budget-stopped job whose driver block lacks the start step
    st = A.stitch([_job(0, 366, job_index=1), _job(0, 823, rc=3, ckpt=1150, job_index=2)])
    assert st["steps"] == 1150 and st["jobs"][-1]["start_step_inferred"] is True
    assert st["jobs"][-1]["steps_kept"] == 784
    # the inference needs the job to end exactly at its checkpoint
    with pytest.raises(ValueError):
        A.stitch([_job(0, 366, job_index=1), _job(400, 30, rc=4, ckpt=1200, job_index=2)])
