"""Container tests of the SUBOFF shape-optimization driver (one rank, small grids)."""

from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_shape_opt import (  # noqa: E402
    HULL_PARAMS,
    Evaluator,
    LoopOptions,
    project_volume,
    revolved_hull_measure,
    run_audit,
    run_loop,
)

L = 12.0


def _evaluator(tmp_path, dtype="float32"):
    cfg = {
        "L": L,
        "n_steps": 1,
        "device": "cpu",
        "dtype": dtype,
        "form": "split",
        "init": "rest",
        "checkpoint": True,
    }
    return Evaluator(cfg, 1, str(tmp_path), threads=2)


def test_project_volume_restores_the_band_and_the_box():
    lo = {n: 0.9 for n in HULL_PARAMS}
    hi = {n: 1.1 for n in HULL_PARAMS}
    gv = {"r_over_l": 2.0, "l_over_d_mult": -2.0, "nose_len_mult": -0.1, "stern_len_mult": -0.2}
    tol = 0.01
    # a step that leaves the band is pulled back to its boundary (linearised volume)
    x = project_volume(
        {"r_over_l": 0.95, "l_over_d_mult": 1.05, "nose_len_mult": 1.0, "stern_len_mult": 1.0},
        gv,
        tol,
        lo,
        hi,
    )
    v = 1.0 + sum(gv[n] * (x[n] - 1.0) for n in x)
    assert v == pytest.approx(1.0 - tol, abs=1e-12)
    assert all(lo[n] <= x[n] <= hi[n] for n in x)
    # a step inside the band is untouched
    x0 = {"r_over_l": 1.001, "l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
    assert project_volume(x0, gv, tol, lo, hi) == x0
    # the box wins over an unreachable volume target
    x = project_volume(
        {"r_over_l": 0.0, "l_over_d_mult": 0.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0},
        gv,
        tol,
        lo,
        hi,
    )
    assert all(lo[n] <= x[n] <= hi[n] for n in x)


def test_micro_loop_runs_two_iterations(tmp_path):
    ev = _evaluator(tmp_path)
    g = ev("geometry", grad=True)
    theta0 = g["theta"]
    ref = {"V0": g["volume"], "S_ref": g["wetted_area"], "lam": 0.0}
    opts = LoopOptions(iters=2, window=2, alpha0=0.02, backtracks=3, tol_volume=0.01, bound=0.10)
    out = run_loop(ev, theta0, ref, opts)
    hist = out["history"]
    assert len(hist) == 3  # two accepted steps and the final evaluation
    assert hist[0]["J"] > hist[1]["J"] > hist[2]["J"]
    for rec in hist:
        assert set(rec["theta"]) == set(DIFF_PARAM_NAMES)
        assert math.isfinite(rec["J"]) and rec["grad_norm"] > 0.0
        assert abs(rec["dv"]) <= opts.tol_volume
        for name in DIFF_PARAM_NAMES:
            assert math.isfinite(rec["grad_J_scaled"][name])
    for rec in hist[:2]:
        assert rec["accepted"] == "armijo"
        assert rec["alpha"] in {opts.alpha0 * 0.5**k for k in range(opts.backtracks + 1)}
        assert rec["trials"] and all(
            {"J", "dv", "slope", "feasible", "armijo"} <= set(t) for t in rec["trials"]
        )
        assert any(t["feasible"] and t["armijo"] for t in rec["trials"])
        # the accepted trial is the feasible Armijo trial with the lowest J
        best = min(t["J"] for t in rec["trials"] if t["feasible"] and t["armijo"])
        assert rec["J_next"] == pytest.approx(best)
    # the sail / fin axes do not enter the bare hull: exactly zero gradient, untouched values
    for name in ("sail_scale", "fin_scale", "sail_x_mult"):
        assert hist[0]["grad_J_scaled"][name] == 0.0
        assert out["theta_final"][name] == theta0[name]
    # JSON round trip (the driver writes this record)
    json.loads(json.dumps(out))
    assert out["reference"]["lam"] > 0.0


def test_audit_fp64_state_matches_central_difference(tmp_path):
    ev = _evaluator(tmp_path, dtype="float64")
    g = ev("geometry")
    ref = {"V0": g["volume"], "S_ref": g["wetted_area"], "lam": 0.0}
    res = run_audit(ev, g["theta"], [2], [{"params": list(HULL_PARAMS), "rel_steps": [1e-3]}], ref)
    row = res["windows"][0]
    for name in HULL_PARAMS:
        cell = row["fd"][name]["0.001"]
        assert cell["rel_err"] < 1e-4, (name, cell)
        assert cell["g_ad"] == pytest.approx(cell["g_fd"], rel=1e-4)
    # the sail axis is not part of the bare hull
    assert row["grads"]["sail_scale"] == 0.0
    assert len(row["fx"]) == 2


def test_audit_fp32_state_matches_central_difference(tmp_path):
    ev = _evaluator(tmp_path)
    g = ev("geometry")
    ref = {"V0": g["volume"], "S_ref": g["wetted_area"], "lam": 0.0}
    res = run_audit(ev, g["theta"], [2], [{"params": list(HULL_PARAMS), "rel_steps": [1e-3]}], ref)
    row = res["windows"][0]
    # fp32 round-off of the difference quotient of the weak axes (predeclared 5e-3)
    for name in HULL_PARAMS:
        assert row["fd"][name]["0.001"]["rel_err"] < 5e-3, (name, row["fd"][name]["0.001"])
    assert row["fd"]["r_over_l"]["0.001"]["rel_err"] < 1e-3


def test_geometry_measures_against_the_revolved_hull(tmp_path):
    # L = 60: the hull radius is 3.5 cells, the soft weight resolves the hull
    cfg = {"L": 60.0, "n_steps": 1, "device": "cpu", "dtype": "float32", "init": "rest"}
    g = Evaluator(cfg, 1, str(tmp_path / "geom"), threads=4)("geometry")
    rv = revolved_hull_measure(None, 60.0)
    assert g["volume"] == pytest.approx(rv["volume"], rel=0.05)
    assert g["wetted_area"] == pytest.approx(rv["wetted_area"], rel=0.08)


def test_volume_gradient_is_the_gradient_of_the_volume(tmp_path):
    cfg = {"L": L, "n_steps": 1, "device": "cpu", "dtype": "float32", "init": "rest"}
    ev = Evaluator(cfg, 1, str(tmp_path / "geom"), threads=2)
    g = ev("geometry", theta={"r_over_l": 0.06}, grad=True)
    theta = g["theta"]
    h = 1e-3 * theta["r_over_l"]
    vp = ev("geometry", theta={**theta, "r_over_l": theta["r_over_l"] + h})["volume"]
    vm = ev("geometry", theta={**theta, "r_over_l": theta["r_over_l"] - h})["volume"]
    fd = (vp - vm) / (2.0 * h)
    assert g["grad_volume"]["r_over_l"] == pytest.approx(fd, rel=1e-3)
    assert g["grad_volume"]["sail_scale"] == 0.0
    assert torch.get_num_threads() >= 1


def test_two_ranks_reproduce_the_single_rank_gradient(tmp_path):
    """Two z slabs on two processes: the same gradient, the verified halo sequence, summed volume gradient."""
    cfg = {
        "L": L,
        "n_steps": 1,
        "device": "cpu",
        "dtype": "float32",
        "form": "split",
        "init": "rest",
        "checkpoint": True,
    }
    one = Evaluator(cfg, 1, str(tmp_path / "w1"), threads=2)
    two = Evaluator(cfg, 2, str(tmp_path / "w2"), threads=2)
    g1, g2 = one("geometry", grad=True), two("geometry", grad=True)
    assert g2["volume"] == pytest.approx(g1["volume"], rel=1e-6)
    assert g2["wetted_area"] == pytest.approx(g1["wetted_area"], rel=1e-6)
    # the per-rank volume gradient is a partial sum: the merged record must be the sum over the ranks
    assert g2["grad_volume"]["r_over_l"] == pytest.approx(g1["grad_volume"]["r_over_l"], rel=1e-6)
    assert g2["grad_volume"]["l_over_d_mult"] == pytest.approx(
        g1["grad_volume"]["l_over_d_mult"], rel=1e-6
    )
    ref = {"V0": g1["volume"], "S_ref": g1["wetted_area"], "lam": 0.0}
    groups = [{"params": list(HULL_PARAMS), "rel_steps": [1e-3]}]
    r1 = run_audit(one, g1["theta"], [2], groups, ref)["windows"][0]
    r2 = run_audit(two, g1["theta"], [2], groups, ref)["windows"][0]
    for name in HULL_PARAMS:
        assert r2["grads"][name] == pytest.approx(r1["grads"][name], rel=1e-5)
        assert r2["fd"][name]["0.001"]["rel_err"] < 5e-3
    assert r2["fx"] == pytest.approx(r1["fx"], rel=1e-5)
