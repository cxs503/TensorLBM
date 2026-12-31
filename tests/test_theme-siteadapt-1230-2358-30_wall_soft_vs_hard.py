"""Tests for the soft-vs-hard wall-treatment drag comparison example.

Invariants asserted (all container-runnable, small grid / few steps):

1. Both arms produce a finite, strictly positive drag coefficient.
2. The soft arm (w = 0.5) has a larger C_D than the hard arm (direction).
3. The soft arm with w = 0.0 is *bitwise identical* to the hard arm
   (the two arms share one code path; only the weight differs).
4. The soft-vs-hard ratio is > 1 (the wall-treatment effect is present).

The absolute C_D values are scale/Re dependent and are NOT pinned to the
full-scale SUBOFF reference (L=60, Re=1000, ratio 1.94x); only the direction
and the code-path identity are asserted, which are scale-independent.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
_EXAMPLE = _REPO / "examples" / "theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py"


def _load_example():
    spec = importlib.util.spec_from_file_location(
        "wall_soft_vs_hard_example", _EXAMPLE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ex():
    return _load_example()


_SMALL = dict(
    nx=24, ny=16, nz=16, radius=3.0, u_in=0.05, re=100.0,
    warm=30, steps=40, seed=20261231,
)


def _run(ex, *, hard: bool, soft_w: float, **over):
    kw = dict(_SMALL)
    kw.update(over)
    return ex.run_arm(
        hard=hard, soft_w=soft_w, device=torch.device("cpu"), **kw
    )


def test_both_arms_finite_positive_cd(ex):
    hard = _run(ex, hard=True, soft_w=0.0)
    soft = _run(ex, hard=False, soft_w=0.5)
    for res in (hard, soft):
        assert math.isfinite(res["cd"]), res
        assert res["cd"] > 0.0, res
        assert math.isfinite(res["fx_mean"]), res
        assert res["fx_mean"] > 0.0, res


def test_soft_has_larger_cd_than_hard(ex):
    hard = _run(ex, hard=True, soft_w=0.0)
    soft = _run(ex, hard=False, soft_w=0.5)
    assert soft["cd"] > hard["cd"], (hard["cd"], soft["cd"])
    ratio = soft["cd"] / hard["cd"]
    assert ratio > 1.0, ratio


def test_soft_w0_is_bitwise_hard(ex):
    # w = 0 soft bounce-back must reduce exactly to the hard half-way
    # bounce-back: same code path, only the weight differs.
    hard = _run(ex, hard=True, soft_w=0.0)
    soft0 = _run(ex, hard=False, soft_w=0.0)
    assert hard["fx_mean"] == soft0["fx_mean"], (
        hard["fx_mean"], soft0["fx_mean"]
    )
    assert hard["cd"] == soft0["cd"], (hard["cd"], soft0["cd"])


def test_ratio_exceeds_unity(ex):
    hard = _run(ex, hard=True, soft_w=0.0)
    soft = _run(ex, hard=False, soft_w=0.5)
    ratio = soft["cd"] / hard["cd"]
    assert ratio > 1.0
    # the effect is material, not numerical noise: well above unity
    assert ratio > 1.2, ratio


def test_soft_weight_monotone_in_cd(ex):
    # a softer boundary (larger w, more slip) should not increase drag beyond
    # the w=0.5 value in this configuration; check the ordering w=0 < w=0.5.
    c0 = _run(ex, hard=False, soft_w=0.0)["cd"]
    c_half = _run(ex, hard=False, soft_w=0.5)["cd"]
    assert c_half > c0, (c0, c_half)
