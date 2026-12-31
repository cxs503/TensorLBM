#!/usr/bin/env python3
"""Tests for X294 (X227 exact-config re-run + p-sign root cause).

Fast tests assert the arithmetic root-cause (fit on |C_T| reproduces the committed
fit; the committed fitter degenerates on the stored negative C_T). One integration
test re-runs the three solver arms (~30 s) to confirm bit-exact C_T reproduction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parent
_REPO = _TOOLS.parent.parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_REPO / "src"))

import x294_x227_rerun as x294  # noqa: E402

COMMITTED = _REPO / "docs" / "suboff_accuracy" / "X227_results.json"


def _committed():
    return json.loads(COMMITTED.read_text(encoding="utf-8"))


def _committed_runs():
    return {r["length_lu"]: r["C_T"] for r in _committed()["runs"]}


def test_committed_ct_values_are_negative():
    """The stored X227 C_T values are all negative (momentum-exchange sign convention)."""
    runs = _committed_runs()
    assert set(runs) == {20, 30, 40}
    assert all(v < 0 for v in runs.values())


def test_fit_on_abs_ct_reproduces_committed_fit():
    """Fitting |C_T| reproduces the committed (a=1874.318953, p=0.674580) to <=1e-6."""
    runs = _committed_runs()
    xs = [20, 30, 40]
    ys = [runs[L] for L in xs]
    a, p = x294.fit_abs_power_law(xs, ys)
    cf = _committed()["fit"]
    assert abs(a - cf["a"]) <= 1e-6 * abs(cf["a"])
    assert abs(p - cf["p"]) <= 1e-6


def test_committed_fitter_degenerates_on_negative_ct():
    """The committed tool's fit_power_law filters y>0 -> empty for negative C_T -> (a=1,p=0)."""
    from x227_stair_estimation import fit_power_law
    runs = _committed_runs()
    xs = [20, 30, 40]
    ys = [runs[L] for L in xs]
    a, p = fit_power_law(xs, ys)
    assert abs(p) < 1e-12
    assert abs(a - 1.0) < 1e-12


def test_analyze_flags_reproducible_and_abs_fit_match():
    """analyze() on the committed record itself: reproducible, abs-fit matches, fitter degenerate."""
    committed = _committed()
    rerun = {"runs": [{"length_lu": r["length_lu"], "C_T": r["C_T"]} for r in committed["runs"]]}
    out = x294.analyze(rerun, committed)
    assert out["reproducible"] is True
    assert out["all_bitwise_equal"] is True
    assert out["max_rel_diff"] == 0.0
    assert out["abs_fit_matches_committed"] is True
    assert out["committed_fitter_degenerate_on_negative_CT"] is True


def test_analyze_detects_drift():
    """analyze() must flag non-reproducible when a C_T drifts beyond 1e-6."""
    committed = _committed()
    runs = [{"length_lu": r["length_lu"], "C_T": r["C_T"]} for r in committed["runs"]]
    runs[0]["C_T"] = runs[0]["C_T"] * (1.0 + 1e-3)  # 0.1% drift
    out = x294.analyze({"runs": runs}, committed)
    assert out["reproducible"] is False
    assert out["all_bitwise_equal"] is False
    assert out["max_rel_diff"] > 1e-6


def test_solver_rerun_bitwise_reproduces_committed_ct():
    """Integration: re-run the three X227 arms on current main; C_T must match committed."""
    from x227_stair_estimation import run_micro_case
    committed = _committed_runs()
    for L in (20, 30, 40):
        res = run_micro_case(L, x294.STEPS, x294.WARMUP, device="cpu")
        assert res["C_T"] == committed[L], (L, res["C_T"], committed[L])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
