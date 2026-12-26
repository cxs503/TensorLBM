"""Regression tests for the Norberg square-cylinder benchmark case implementation.

Anchor: ``BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED``
(``benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/run.py``).

Defect under test (fixed 2026-12-26, m35460): the post-processing Strouhal
estimator :func:`strouhal_from_lift` mis-handled its sampling-interval
argument ``dt``.

* FFT branch computed ``St = (k + delta) / N * dt * D / U`` — ``dt`` was
  *multiplied* where the frequency ``f = (k + delta) / (N * dt)`` requires it to
  be *divided*, i.e. an error factor ``dt**2``.
* zero-crossing branch used the period in *samples* without converting to time
  units, i.e. an error factor ``dt``.

Both errors vanish at the case's ``dt = 1`` call site, so the benchmark numbers
themselves were unaffected, but any decimated/sub-sampled force series (a
natural way to cut the 60000-sample history) silently returned a wrong St.
These tests pin the dimensional behaviour with synthetic signals of known
frequency, check invariance under a change of sampling interval, cross-check
against the library estimator at ``dt = 1``, and guard the case-spec parameter
consistency.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks" / "LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED"
RUN_PY = BENCH_DIR / "run.py"
CASE_JSON = BENCH_DIR / "case.json"

torch = pytest.importorskip("torch")

if str(ROOT / "src") not in sys.path:  # keep the test runnable without an install
    sys.path.insert(0, str(ROOT / "src"))


def _load_run_module():
    spec = importlib.util.spec_from_file_location("_norberg_verified_run", RUN_PY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


RUN = _load_run_module()

# Lattice scales of the case itself (D = 20, u_in = 0.05): one shedding period
# is D / (St * U) = 2666.7 time units, so the series is well resolved at any of
# the sampling intervals exercised below.
ST_TRUE = 0.15
D = 20.0
U = 0.05
PERIODS = 40
T_TOTAL = PERIODS * D / (ST_TRUE * U)  # time units spanned by the window
REL_TOL_FFT = 1e-4
REL_TOL_CROSS = 2e-3


def _synthetic_lift(dt: float, t_total: float = T_TOTAL) -> np.ndarray:
    """Deterministic 'lift' signal sampled every ``dt`` time units.

    Fundamental at ``f = St * U / D`` plus a weak second harmonic and a weak
    incommensurate tone, so the peak is not a pure single-bin spike.
    """
    n = int(round(t_total / dt))
    t = np.arange(n) * dt
    f0 = ST_TRUE * U / D
    return (
        0.30 * np.sin(2.0 * math.pi * f0 * t)
        + 0.03 * np.sin(2.0 * math.pi * 2.0 * f0 * t + 0.4)
        + 0.01 * np.cos(2.0 * math.pi * 0.37 * f0 * t)
    )


@pytest.mark.parametrize("dt", [0.5, 1.0, 2.0])
def test_strouhal_fft_branch_is_dimensionally_correct(dt: float) -> None:
    """FFT branch must recover the analytic St for any sampling interval."""
    st, _ = RUN.strouhal_from_lift(_synthetic_lift(dt), dt, D, U)
    assert math.isfinite(st)
    assert abs(st - ST_TRUE) / ST_TRUE < REL_TOL_FFT, f"dt={dt}: St={st} vs {ST_TRUE}"


@pytest.mark.parametrize("dt", [0.5, 1.0, 2.0])
def test_strouhal_crossing_branch_is_dimensionally_correct(dt: float) -> None:
    """Hysteretic zero-crossing cross-check must use periods in time units."""
    _, st_cross = RUN.strouhal_from_lift(_synthetic_lift(dt), dt, D, U)
    assert math.isfinite(st_cross)
    assert abs(st_cross - ST_TRUE) / ST_TRUE < REL_TOL_CROSS, f"dt={dt}: St={st_cross} vs {ST_TRUE}"


def test_strouhal_invariant_under_resampling() -> None:
    """The same physical window sampled at dt and dt/2 must give the same St."""
    st_coarse, cross_coarse = RUN.strouhal_from_lift(_synthetic_lift(1.0), 1.0, D, U)
    st_fine, cross_fine = RUN.strouhal_from_lift(_synthetic_lift(0.5), 0.5, D, U)
    assert abs(st_coarse - st_fine) / ST_TRUE < REL_TOL_FFT
    assert abs(cross_coarse - cross_fine) / ST_TRUE < REL_TOL_CROSS


def test_matches_library_estimator_at_dt_one() -> None:
    """At dt = 1 the case estimator must agree with the library implementation."""
    from tensorlbm.square_cylinder import strouhal_fft

    sig = _synthetic_lift(1.0)
    st_case, _ = RUN.strouhal_from_lift(sig, 1.0, D, U)
    st_lib = strouhal_fft(sig, U, D)["st"]
    assert abs(st_case - st_lib) / st_lib < REL_TOL_FFT


def test_short_series_returns_nan_not_garbage() -> None:
    """Guard: fewer than 256 samples is reported as NaN, never as a number."""
    st, st_cross = RUN.strouhal_from_lift(np.zeros(128), 1.0, D, U)
    assert math.isnan(st) and math.isnan(st_cross)


def test_case_spec_is_self_consistent() -> None:
    """case.json must be internally consistent (Re, nu, tau, blockage, refs)."""
    case = json.loads(CASE_JSON.read_text())
    p = case["params"]
    d, re, u_in = float(p["D"]), float(p["Re"]), float(p["u_in"])
    nu = u_in * d / re
    assert abs(nu - float(p["nu_lb"])) < 1e-12
    assert abs(float(p["tau"]) - (0.5 + 3.0 * nu)) < 1e-9
    ld, hd = (float(v) for v in str(p["domain"]).lower().split("x"))
    assert 0.0 < d / (hd * d) <= 0.05  # blockage small enough for a free-stream claim
    assert float(p["sponge_D"]) < ld - float(p["cyl_x_D"]) - 1.0
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    assert {"Cd", "St"} <= set(refs)
    assert float(case["tolerance"]["rel_tol"]) == 0.08
