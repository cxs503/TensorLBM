"""Fail-closed tests for the L=120 SUBOFF shape-opt ``mean_cd`` definition fix.

Task: theme-adapp-1231-2347-74 (AD_APP, defect fix).

The merged evidence ``docs/evidence/ad_opt120/eval_L120.json`` (m35922) reported
``mean_cd`` = 0.3099 / 0.3089 (the **all-step mean**, including the 300 -> 0.8
transient) and ``improvement_rel`` = +0.31% (a false "decrease").  The independent
audit (m37695, #4735) showed the converged (last flow-through) drag is ~0.1009 /
~0.1015, i.e. the optimised shape *increases* the converged drag.  This fix changes
``tools/opt120_collect.py::force_stability`` so that ``mean_cd`` is the **tail mean**
(mean of the last 20% of steps) instead of the all-step mean.

These tests lock the corrected behaviour: ``mean_cd`` must be the tail mean (not the
all-step mean), and the L=120 ``improvement_rel`` must be a regression (negative,
direction=increase).  A synthetic transient run is the negative control: the all-step
mean is dominated by the transient and must be rejected.
"""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

TOOL = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "opt120_collect.py"
)
SPEC = importlib.util.spec_from_file_location("opt120_collect", TOOL)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

EVAL = Path(__file__).resolve().parents[1] / "docs/evidence/ad_opt120/eval_L120.json"

RHO0 = 1.0
U_IN = 0.06
TAIL_FRACTION = 0.20


def _q() -> float:
    return 0.5 * RHO0 * U_IN * U_IN


def _make_transient_run(n_steps: int = 4000, transient_frac: float = 0.5) -> list[dict]:
    """A run with a high-drag transient followed by a low-drag converged period.

    The transient decays linearly from 300 to 0.8 over the first ``transient_frac``
    of the run; the converged period oscillates around 0.8.  This reproduces the
    qualitative shape of the L=120 force history (300 -> 0.8).
    """
    fx = []
    n_trans = int(transient_frac * n_steps)
    for s in range(1, n_steps + 1):
        if s <= n_trans:
            v = 300.0 - 299.2 * (s - 1) / n_trans
        else:
            v = 0.8 + 0.01 * math.sin(s / 10)
        fx.append({"step": s, "fx": v})
    return fx


def _tail_mean_cd(rec: dict, s_ref: float) -> float:
    """The corrected definition: mean of the last 20% of steps / (q * S_ref)."""
    steps = [int(r["step"]) for r in rec]
    vals = [float(r["fx"]) for r in rec]
    last = steps[-1]
    start = (1.0 - TAIL_FRACTION) * last
    tail = [v for s, v in zip(steps, vals) if s > start]
    return statistics.fmean(tail) / (_q() * s_ref)


def _all_step_mean_cd(rec: dict, s_ref: float) -> float:
    """The defect definition: mean of every sampled step / (q * S_ref)."""
    vals = [float(r["fx"]) for r in rec]
    return statistics.fmean(vals) / (_q() * s_ref)


# ---------------------------------------------------------------------------
# synthetic negative control
# ---------------------------------------------------------------------------


def test_force_stability_mean_cd_is_tail_mean_not_all_step_mean() -> None:
    """``force_stability`` must report the tail mean, not the all-step mean.

    On a synthetic transient run the all-step mean is ~150 (dominated by the
    300 -> 0.8 transient) while the tail mean is ~0.8 (the converged drag).  The
    reported ``mean_cd`` must be the tail mean.
    """
    fx = _make_transient_run()
    s_ref = 4541.8332949920705  # the L=120 wetted area (a constant scale factor)
    st = MOD.force_stability(fx, s_ref)

    tail = _tail_mean_cd(fx, s_ref)
    all_step = _all_step_mean_cd(fx, s_ref)

    # the tail mean is an order of magnitude below the all-step mean
    assert all_step > 10 * tail, (
        f"all-step mean {all_step} should be transient-dominated (tail {tail})"
    )
    assert tail < 0.15, f"tail mean {tail} should be the converged drag"
    # the reported mean_cd equals the tail mean (not the all-step mean)
    assert abs(st["mean_cd"] - tail) / abs(tail) < 1e-12, (
        f"reported mean_cd {st['mean_cd']} must equal the tail mean {tail}"
    )
    assert abs(st["mean_cd"] - all_step) / abs(all_step) > 0.5, (
        f"reported mean_cd {st['mean_cd']} must NOT equal the all-step mean {all_step}"
    )


def test_force_stability_tail_mean_fx_is_recorded() -> None:
    """The tail-mean force is recorded alongside the all-step mean."""
    fx = _make_transient_run()
    st = MOD.force_stability(fx, None)
    assert st["tail_mean_fx"] is not None
    assert st["tail_mean_fx"] < 1.0  # the converged force, not the transient


# ---------------------------------------------------------------------------
# L=120 archived evidence
# ---------------------------------------------------------------------------


def test_l120_improvement_is_regression_on_corrected_mean_cd() -> None:
    """The L=120 ``improvement_rel`` must be a regression on the corrected mean_cd.

    The archived evidence reported +0.31% (a false "decrease").  On the corrected
    (tail-mean) definition the optimised shape *increases* the converged drag, so
    ``improvement_rel`` must be negative and the direction must be "increase".
    """
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    base = []
    opt = []
    for p in ev["parts"]:
        s_ref = float(p["cd"]["s_ref"])
        st = MOD.force_stability(p["fx"], s_ref)
        assert st["mean_cd"] is not None
        if p["case"] == "baseline":
            base.append(st["mean_cd"])
        else:
            opt.append(st["mean_cd"])
    assert len(base) == 2 and len(opt) == 2

    mb = statistics.fmean(base)
    mo = statistics.fmean(opt)
    delta = mb - mo
    imp = delta / abs(mb)

    # the corrected mean_cd is the converged drag (~0.10), not the all-step mean (~0.31)
    assert mb < 0.15, f"baseline corrected mean_cd {mb} must be the converged drag"
    assert mo < 0.15, f"optimized corrected mean_cd {mo} must be the converged drag"
    # the optimised shape increases the converged drag (regression)
    assert imp < 0.0, f"improvement_rel {imp} must be a regression (negative)"
    assert abs(imp) > 5e-3, f"regression magnitude {abs(imp)} must be material"
    # direction is reversed from the reported "decrease"
    assert ev["direction"] == "decrease", "archived direction must be the false 'decrease'"
    assert ev["improvement_rel"] > 0.0, "archived improvement_rel must be the false +0.31%"


def test_l120_corrected_mean_cd_matches_independent_tail_recomputation() -> None:
    """The corrected ``mean_cd`` equals an independent tail-mean recomputation.

    Zero hand-copied numbers: every value is recomputed from the ``fx`` histories.
    """
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    for p in ev["parts"]:
        s_ref = float(p["cd"]["s_ref"])
        st = MOD.force_stability(p["fx"], s_ref)
        indep = _tail_mean_cd(p["fx"], s_ref)
        assert abs(st["mean_cd"] - indep) / abs(indep) < 1e-12, (
            p["case"],
            p["repeat"],
            st["mean_cd"],
            indep,
        )
