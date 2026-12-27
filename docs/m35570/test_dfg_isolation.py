"""Invariant tests for the DFG 2D-2 lift-deviation isolation harness (m35570).

These tests assert *invariants of the root-cause claim*, not merely that code
runs.  They are scored on the frozen solver records shipped with the benchmark
(``benchmarks/verified/cylinder/re100_dfg/artifacts/*.series.npz``) plus the
scores produced by ``docs/m35570/dfg_isolation.py score``.

Run:  PYTHONPATH=src python3 -m pytest docs/m35570/test_dfg_isolation.py -q
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dfg_isolation as di  # noqa: E402

FROZEN = REPO / "benchmarks/verified/cylinder/re100_dfg/artifacts"
SCORES = HERE / "results" / "scores_frozen.json"
MACHINE_TOL_PCT = di.MACHINE_TOL_PCT


def _scores() -> dict:
    return json.loads(SCORES.read_text())


def test_legacy_estimator_reproduces_the_recorded_35pct() -> None:
    """The p9405/w1 headline is the legacy whole-record peak-pick: +36.0 % (D28)
    and +35.1 % (D40); it must come out of an independent re-implementation."""
    s = _scores()
    assert abs(s["frozen_D28_u0833"]["legacy_err_pct"] - 36.042) < 0.01
    assert abs(s["frozen_D40_u0833"]["legacy_err_pct"] - 35.072) < 0.01
    # bit-level agreement with the number the delivered artifact itself reports
    lvl = json.loads((FROZEN / "level_D28_u0833.json").read_text())
    assert abs(lvl["cl_amp"] - s["frozen_D28_u0833"]["legacy_peakpick_all_record"]["amp"]) < 1e-6


def test_legacy_metric_is_not_any_single_period_amplitude() -> None:
    """Root cause: the delivered metric is the *global* max-minus-min of the
    whole record, i.e. an extreme-value statistic over all periods and both
    phases.  At D28/D40 its two halves come from two different periods and the
    result exceeds the amplitude of every single period of the record."""
    s = _scores()
    for lab in ("frozen_D28_u0833", "frozen_D40_u0833"):
        sc = s[lab]
        T = sc["period_steps_acf"]
        leg = sc["legacy_peakpick_all_record"]
        p_max, p_min = leg["argmax"] / T, leg["argmin"] / T
        assert int(p_max) != int(p_min), "the two halves must come from different periods"
        assert p_max < 1.0, "the global max sits in the first (start-up) period"
        assert leg["amp"] > max(sc["envelope_all_periods"]), "legacy exceeds every per-period amplitude"
    # D20: both halves come from the same period, but that period is the
    # largest of the record (extreme-value selection over 17 periods)
    sc = s["frozen_D20_u0833"]
    T = sc["period_steps_acf"]
    leg = sc["legacy_peakpick_all_record"]
    assert int(leg["argmax"] / T) == int(leg["argmin"] / T)
    assert leg["amp"] > 1.03 * sc["primary"]["peak_median"]


def test_window_factor_dominates_the_headline_at_the_production_grid() -> None:
    s = _scores()["frozen_D40_u0833"]
    delta_pp = s["legacy_err_pct"] - s["primary_err_pct"]["peak_median"]
    assert delta_pp > 25.0, f"window factor only {delta_pp:.2f} pp of the 35 pp headline"
    assert abs(s["primary_err_pct"]["peak_median"]) < MACHINE_TOL_PCT


def test_corrected_error_is_grid_dependent_and_reported_honestly() -> None:
    s = _scores()
    e20 = s["frozen_D20_u0833"]["primary_err_pct"]["peak_median"]
    e28 = s["frozen_D28_u0833"]["primary_err_pct"]["peak_median"]
    e40 = s["frozen_D40_u0833"]["primary_err_pct"]["peak_median"]
    assert e20 > MACHINE_TOL_PCT and e28 > MACHINE_TOL_PCT, "under-resolved grids must stay FAIL"
    assert abs(e40) < MACHINE_TOL_PCT
    assert e40 < e28


def test_estimator_spread_is_disclosed_and_bounded() -> None:
    p = _scores()["frozen_D40_u0833"]["primary"]
    vals = [p["peak_median"], p["fundamental"], p["maxabs_median"], p["rms_sqrt2"]]
    spread_pct = (max(vals) / min(vals) - 1.0) * 100.0
    assert spread_pct < 10.0, f"estimator spread {spread_pct:.2f} % is not small"
    assert p["peak_median"] >= p["fundamental"], "peak statistic must not be below the fundamental"


def test_library_default_window_is_still_inside_the_growth_phase() -> None:
    """5 dropped periods (library default) are not enough: the envelope has not
    settled and the fundamental fit is biased low by the growth phase."""
    s = _scores()["frozen_D40_u0833"]
    assert s["settle_index_5pct"] is not None and s["settle_index_5pct"] >= 5
    f5 = s["sensitivity"]["drop_5"]["fundamental"]
    f9 = s["sensitivity"]["drop_9"]["fundamental"]
    assert abs(f5 - f9) / f9 > 0.005


def test_independent_estimator_matches_the_library_estimator() -> None:
    """Cross-validation: the harness's fundamental amplitude and Strouhal number
    must agree with the library implementations on the same window."""
    import torch

    from tensorlbm.validation import cylinder_dfg as cdfg

    sc = _scores()["frozen_D40_u0833"]
    z = np.load(FROZEN / "level_D40_u0833.series.npz")
    cl = z["cl"].astype(np.float64)
    T = sc["period_steps_acf"]
    win = cl[sc["transient_steps_dropped"]:]
    mine, _ = di.fundamental_amplitude(win, T)
    lib = cdfg.limit_cycle_amplitude(torch.tensor(win, dtype=torch.float64), T,
                                      d_cells=40, u_mean_lb=0.0833)
    assert lib["status"] == "ok"
    assert abs(lib["amp"] - mine) / mine < 0.01

    st = cdfg.strouhal_from_series(torch.tensor(win, dtype=torch.float32), T, 0.30, 40, 0.0833)
    assert abs(st["period_acf"] - T) / T < 0.02


def test_root_cause_decomposition_closes() -> None:
    """legacy = (transient+peak bias) + settled residual, exactly additive."""
    s = _scores()["frozen_D40_u0833"]
    leg = s["legacy_err_pct"]
    settled = s["primary_err_pct"]["peak_median"]
    window_part = leg - settled
    assert abs((window_part + settled) - leg) < 1e-9
    assert window_part > 0.0


def test_reference_band_is_the_published_one() -> None:
    assert di.REF_BANDS["cl_amp"] == (0.9900, 1.0100)
    assert di.REF_BANDS["cd"] == (3.2200, 3.2400)
    assert di.band_mid("cl_amp") == 1.0


def test_fresh_run_reproduces_the_frozen_record() -> None:
    """A fresh solver run (cluster job, production entry point) must reproduce
    the frozen D28 record: same legacy deviation, same settled amplitude, same
    per-period envelope."""
    new = json.loads((HERE / "results" / "scores_new.json").read_text())["new_repro_D28"]
    old = _scores()["frozen_D28_u0833"]
    assert abs(new["legacy_err_pct"] - old["legacy_err_pct"]) < 0.05
    assert abs(new["primary"]["peak_median"] - old["primary"]["peak_median"]) < 0.005
    assert np.allclose(new["envelope_all_periods"], old["envelope_all_periods"], atol=2e-3)


def test_library_estimator_is_window_sensitive_on_a_contaminated_window() -> None:
    """Adversarial finding: with the start-up transient inside the window the
    library's fundamental fit returns a fortuitously small error (+0.2 % at D28)
    although its own diagnostic warns that the record is not sinusoidal; the
    settled per-period median of the same record fails the 15 % criterion."""
    run = json.loads((HERE / "runs" / "run_repro_D28.json").read_text())
    assert run["transient_periods"] == 0.0 and run["avg_window"] == run["n_steps"]
    lib_err_pct = (run["cl_amp"] - 1.0) * 100.0
    assert abs(lib_err_pct) < 1.0, "the contaminated-window number looks perfect"
    assert run["cl_amp_stats"]["peakpick_excess_pct"] > 10.0, "the library warning must fire"
    assert "warning" in run["cl_amp_stats"]
    settled = json.loads((HERE / "results" / "scores_new.json").read_text())["new_repro_D28"]
    assert abs(settled["primary_err_pct"]["peak_median"]) > MACHINE_TOL_PCT


def test_fresh_d40_run_reproduces_the_frozen_d40_record() -> None:
    new = json.loads((HERE / "results" / "scores_d40.json").read_text())["new_confirm_D40"]
    old = _scores()["frozen_D40_u0833"]
    assert abs(new["legacy_err_pct"] - old["legacy_err_pct"]) < 0.05
    assert abs(new["primary"]["peak_median"] - old["primary"]["peak_median"]) < 0.005


def test_finer_grid_d48_keeps_the_legacy_bias_but_passes_the_criterion() -> None:
    """D=48: the legacy bias grows further (+47 %) while the settled per-period
    median stays inside the 15 % criterion - and is *not* better than D=40, so
    no monotone-convergence claim may be made."""
    s = json.loads((HERE / "results" / "scores_d48.json").read_text())["new_res_D48"]
    d40 = _scores()["frozen_D40_u0833"]
    assert s["legacy_err_pct"] > 40.0
    assert abs(s["primary_err_pct"]["peak_median"]) < MACHINE_TOL_PCT
    assert s["primary_err_pct"]["peak_median"] > d40["primary_err_pct"]["peak_median"]


def test_low_mach_d40_reaches_the_3pct_floor() -> None:
    """D=40 with u_mean=0.06 (Ma_max 0.156): all four DFG observables fall
    inside 3 %, i.e. the ecosystem floor is reachable in the declared domain."""
    s = json.loads((HERE / "results" / "scores_tau.json").read_text())["new_tau_D40_u006"]
    assert s["D_cells"] == 40 and abs(s["u_mean_lb"] - 0.06) < 1e-9
    assert abs(s["primary_err_pct"]["peak_median"]) < 3.0
    assert abs(s["cd_err_pct"]) < 3.0
    assert abs(s["st_err_pct"]["fft"]) < 3.0
    assert abs(s["dp_err_pct"]) < 3.0
    # and the legacy metric on the same record is even worse than at u=0.0833
    d40 = _scores()["frozen_D40_u0833"]
    assert s["legacy_err_pct"] > d40["legacy_err_pct"]


def test_longer_record_does_not_change_the_d40_verdict() -> None:
    """24-period D=40 record (15 settled periods) vs the 17-period one: the
    settled amplitude must agree to better than 0.5 %, i.e. the +4.7..4.9 %
    result is not a record-length artefact."""
    long_run = json.loads((HERE / "results" / "scores_long.json").read_text())["new_long_D40"]
    short = _scores()["frozen_D40_u0833"]
    assert long_run["primary"]["n_periods"] >= 14
    assert abs(long_run["primary"]["peak_median"] - short["primary"]["peak_median"]) / short["primary"]["peak_median"] < 0.005
    assert abs(long_run["primary_err_pct"]["peak_median"]) < MACHINE_TOL_PCT
