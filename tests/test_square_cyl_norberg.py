"""Regression tests for CASE-LBM-SQUARE-CYL-NORBERG (Norberg 1993 square cylinder).

Run::

    PYTHONPATH=src python -m pytest tests/test_square_cyl_norberg.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
CASE_DIR = REPO / "benchmarks" / "case_pool" / "square_cyl_norberg"
sys.path.insert(0, str(CASE_DIR))

from run_case import square_mask, strouhal_from_lift  # noqa: E402


def test_square_mask_geometry():
    """Mask is boolean, has exactly D^2 solid cells, at the requested location."""
    nx, ny, D = 60, 40, 10
    x0, y0 = 20, 15
    m = square_mask(nx, ny, x0, y0, D, torch.device("cpu"))
    assert m.dtype == torch.bool
    assert m.shape == (ny, nx)
    assert int(m.sum()) == D * D
    assert bool(m[y0, x0]) and bool(m[y0 + D - 1, x0 + D - 1])
    assert not bool(m[y0 - 1, x0]) and not bool(m[y0, x0 - 1])
    assert not bool(m[y0 + D, x0]) and not bool(m[y0, x0 + D])


def test_strouhal_synthetic_recovery():
    """A synthetic lift signal at known frequency must recover St (invariant)."""
    D, u_in, st_true, n = 20.0, 0.1, 0.13, 12000
    t = np.arange(n)
    lift = np.sin(2.0 * np.pi * st_true * u_in / D * t) + 0.01 * np.random.default_rng(
        7
    ).standard_normal(n)
    st, st_cross = strouhal_from_lift(lift, 1.0, D, u_in)
    assert abs(st - st_true) / st_true < 0.02
    assert math.isfinite(st_cross) and abs(st_cross - st_true) / st_true < 0.05


def test_refs_match_ledger_anchor():
    """refs.json carries the ledger-mandated anchor, Re, blockage and tolerances."""
    refs = json.loads((CASE_DIR / "refs.json").read_text())
    assert refs["anchor"] == "CASE-LBM-SQUARE-CYL-NORBERG"
    assert refs["dimensionless"]["Re"] == 200.0
    assert (
        abs(refs["dimensionless"]["u_in"] * 20.0 / 200.0 - refs["dimensionless"]["nu_lb"]) < 1e-12
    )
    assert refs["tolerance"]["st"] == pytest.approx(0.08)
    assert refs["tolerance"]["cd"] == pytest.approx(0.10)
    assert "10.1016/0167-6105(93)90014-f" in refs["ref"]["source"]


def test_smoke_run_finite_and_forcing():
    """Tiny run: populations stay finite, drag force is non-zero and positive-mean."""
    from run_case import run

    out = REPO / "runs" / "test_square_cyl_norberg_smoke"
    res = run(
        D=10,
        ld=12.0,
        hd=20.0,
        u_in=0.1,
        re=200.0,
        steps=300,
        warmup_frac=0.5,
        out_dir=out,
        nthreads=4,
        snapshot=False,
    )
    assert res["finite"] is True
    assert res["blockage"] == pytest.approx(0.05)  # D/H = 1/20 per ledger
    assert res["cd"] > 0.0  # drag opposes the flow
    assert math.isfinite(res["cd"]) and math.isfinite(res["cl_amp"])


def test_pool_driver_discovers_case():
    """The case-pool driver (platform-side caller) must discover this case."""
    import importlib

    pool = REPO / "benchmarks" / "case_pool"
    spec = importlib.util.spec_from_file_location("run_pool", pool / "run_pool.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "square_cyl_norberg" in mod.discover()
