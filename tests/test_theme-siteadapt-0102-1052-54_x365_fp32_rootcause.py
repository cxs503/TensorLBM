"""Regression test: X365 fp32 GEMM-vs-eager root-cause verdict (task theme-siteadapt-0102-1052-54).

The archived evidence (docs/suboff_accuracy/theme-siteadapt-0102-1052-54_x365_fp32_rootcause.json)
records a pre-registered decision rule and a verdict.  This test re-derives the
verdict from the *raw* archived numbers (d_fp32, d_fp64, eps ratio, growth exponent)
and asserts that the stored verdict is consistent with the rule — i.e. the evidence
and the conclusion agree, and the H1 (inherent roundoff) claim is supported by the
numbers rather than asserted.

It also guards the X365 reproducibility (this run vs the archived X365 symptom
numbers) and the dtype-scaling ratio R against the machine-eps prediction.

No simulation is run here (the four arms are archived); re-running the arms is the
job of the tool in tools/suboff_accuracy/.
"""

from __future__ import annotations

import json
import math
import os

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAIN = os.path.join(
    REPO,
    "docs",
    "suboff_accuracy",
    "theme-siteadapt-0102-1052-54_x365_fp32_rootcause.json",
)
LONG = os.path.join(
    REPO,
    "docs",
    "suboff_accuracy",
    "theme-siteadapt-0102-1052-54_x365_fp32_rootcause_long60.json",
)


def _load(path):
    with open(path) as fh:
        return json.load(fh)


def _fit_alpha(d):
    """d(n) ~ C n^alpha over the given {step: value} dict (log-log least squares)."""
    ns = sorted(int(n) for n in d)
    dd = {int(n): d[n] for n in d}
    if len(ns) < 2 or any(dd[n] <= 0 for n in ns):
        return float("nan")
    ln_n = [math.log(n) for n in ns]
    ln_d = [math.log(dd[n]) for n in ns]
    m = len(ns)
    sx = sum(ln_n)
    sy = sum(ln_d)
    sxx = sum(x * x for x in ln_n)
    sxy = sum(x * y for x, y in zip(ln_n, ln_d))
    denom = m * sxx - sx * sx
    if denom == 0:
        return float("nan")
    return (m * sxy - sx * sy) / denom


def test_main_evidence_exists_and_verdict_h1():
    d = _load(MAIN)
    assert d["verdict"] == "H1_inherent_roundoff"
    assert d["h1_roundoff"] is True
    # raw numbers present
    for key in (
        "d_fp64_max_rel",
        "d_fp32_max_rel",
        "eps_fp32",
        "eps_fp64",
        "eps_ratio_theory",
        "R_d32_over_d64_at_sref",
        "alpha_fp32",
    ):
        assert key in d, key


def test_verdict_consistent_with_preregistered_rule():
    """Re-derive the verdict from raw numbers; it must match the stored verdict."""
    d = _load(MAIN)
    eps_ratio = d["eps_fp32"] / d["eps_fp64"]
    # eps ratio must match torch.finfo (guards against a stale/hardcoded value)
    assert (
        abs(
            eps_ratio
            - float(torch.finfo(torch.float32).eps) / float(torch.finfo(torch.float64).eps)
        )
        < 1e-6 * eps_ratio
    )
    sample_step = str(d["s_ref"])
    ratio = d["d_fp32_max_rel"][sample_step] / d["d_fp64_max_rel"][sample_step]
    assert math.isclose(ratio, d["R_d32_over_d64_at_sref"], rel_tol=1e-12)
    alpha = _fit_alpha(d["d_fp32_max_rel"])
    # the stored alpha must agree with a re-fit of the raw d_fp32 series
    assert abs(alpha - d["alpha_fp32"]) < 0.05
    h1 = (0.1 * eps_ratio <= ratio <= 10.0 * eps_ratio) and (alpha <= 1.2)
    assert h1, f"rule says H1={h1} but stored verdict={d['verdict']}"
    assert d["verdict"] == "H1_inherent_roundoff"


def test_dtype_scaling_ratio_matches_machine_eps():
    """R (fp32/fp64 divergence) must be within [0.1,10]x the machine-eps ratio."""
    d = _load(MAIN)
    eps_ratio = d["eps_ratio_theory"]
    R = d["R_d32_over_d64_at_sref"]
    assert 0.1 * eps_ratio <= R <= 10.0 * eps_ratio
    # and close to the theoretical value (within a factor of 2)
    assert 0.5 * eps_ratio <= R <= 2.0 * eps_ratio


def test_growth_is_sublinear():
    """The fp32 divergence must grow sub-linearly (alpha <= 1.2), not super-linearly."""
    d = _load(MAIN)
    alpha = _fit_alpha(d["d_fp32_max_rel"])
    assert alpha <= 1.2, f"super-linear growth alpha={alpha} would indicate H2"
    # fp64 grows with a comparable exponent (roundoff-accumulation signature)
    alpha64 = _fit_alpha(d["d_fp64_max_rel"])
    assert abs(alpha - alpha64) < 0.5


def test_x365_reproducibility():
    """This run must reproduce the archived X365 symptom within a factor of 2."""
    d = _load(MAIN)
    for s, ratio in d["x365_repro_ratio_this_over_x365"].items():
        assert 0.5 <= ratio <= 2.0, f"step {s}: repro ratio {ratio} outside [0.5,2]"


def test_long_run_stays_sublinear_and_h1():
    """The 60-step fp32 extension must not turn super-linear and must keep H1."""
    d = _load(LONG)
    assert d["verdict"] == "H1_inherent_roundoff"
    alpha = _fit_alpha(d["d_fp32_max_rel"])
    assert alpha <= 1.2, f"long-run super-linear growth alpha={alpha}"
    # the 60-step divergence must remain in the roundoff band (no blow-up)
    d60 = d["d_fp32_max_rel"]["60"]
    assert d60 < 1e-4, f"60-step divergence {d60} exceeds roundoff expectation"


if __name__ == "__main__":
    test_main_evidence_exists_and_verdict_h1()
    test_verdict_consistent_with_preregistered_rule()
    test_dtype_scaling_ratio_matches_machine_eps()
    test_growth_is_sublinear()
    test_x365_reproducibility()
    test_long_run_stays_sublinear_and_h1()
    print("all x365 fp32 rootcause regression tests passed")
