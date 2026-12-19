"""Regression tests for the backward-facing step (Armaly caliber) at low tau.

Round 1 of the LBM-BACKWARD-STEP-ARMALY benchmark (Re=800 on a coarse lattice,
tau -> 0.5) produced NaN instead of a reattachment length.  Root causes fixed in
``tensorlbm.bfs_armaly``:

1. the bounce-back acted on the *pre-stream* distribution through a solid mask
   (``fc = where(solid, fp[opposite], fc); f = stream(fc)`` with a pull
   streaming kernel), so the wall returned a population that was one step stale;
2. the inlet/outlet were Zou/He conditions, whose corner modes grow at low
   viscosity (tau close to 1/2) and inject mass into the domain.

The solver now uses collide -> stream -> non-equilibrium-extrapolation (Guo,
Zheng & Shi 2002) BCs -> bounce-back on the streamed distribution.  These tests
pin both the boundary-condition primitives and the end-to-end low-tau run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensorlbm.bfs_armaly import ArmalyConfig, run_armaly_case
from tensorlbm.boundary.boundaries import (
    bounce_back_stream,
    nee_inlet_velocity,
    nee_outlet_pressure,
)
from tensorlbm.d2q9 import equilibrium, macroscopic


def test_nee_bcs_are_identity_on_uniform_equilibrium():
    """At rest (rho=1, u=0) both NEE conditions must leave the field untouched."""
    f = equilibrium(torch.ones((10, 12)), torch.zeros((10, 12)), torch.zeros((10, 12)))
    rho0, _, _ = macroscopic(f)
    f_in = nee_inlet_velocity(f, torch.zeros(10), 0.0)
    f_out = nee_outlet_pressure(f, 1.0)
    for g in (f_in, f_out):
        rho, ux, uy = macroscopic(g)
        assert torch.allclose(rho, rho0, atol=1e-6)
        assert float(ux.abs().max()) < 1e-6
        assert float(uy.abs().max()) < 1e-6


def test_bounce_back_reflects_the_population_that_arrives_in_the_same_step():
    """Halfway bounce-back must return the same-step post-collision population.

    A wall row sits below a fluid row.  Put a perturbation in the fluid node's
    direction *towards* the wall (4 = (0,-1)); after bounce-back streaming the
    same fluid node must carry it in the opposite direction (2 = (0,+1)) in
    that very step, with no stale/collided solid-cell content.
    """
    ny, nx = 5, 6
    solid = torch.zeros((ny, nx), dtype=torch.bool)
    solid[0, :] = True  # bottom wall row
    f_post = equilibrium(torch.ones((ny, nx)), torch.zeros((ny, nx)), torch.zeros((ny, nx)))
    f_post = f_post.clone()
    f_post[4, 1, 2] += 1.0e-2
    f_next = bounce_back_stream(f_post, solid)
    reflected = f_post[2, 1, 2].item() + 1.0e-2  # equilibrium + reversed perturbation
    assert f_next[2, 1, 2].item() == pytest.approx(reflected, rel=0, abs=1e-6)
    # a bulk node away from the wall is untouched
    assert f_next[4, 3, 2].item() == pytest.approx(f_post[4, 2, 2].item(), rel=0, abs=1e-6)


def test_low_tau_re800_run_is_finite_and_bounded():
    """End-to-end regression: Re=800 on a coarse Armaly lattice (tau ~ 0.506).

    Before the fix this configuration blew up to NaN within a few hundred steps
    (Zou/He corner modes + stale bounce-back); it must now stay finite with a
    physically bounded velocity (max |u| ~ 1.5 * u_bar) and near-unit density.
    """
    cfg = ArmalyConfig(
        re=800.0,
        hi=12,
        s=11,
        u_bar=0.1,
        l_over_h=14.0,
        up_over_hi=4.0,
        n_steps=1000,
        avg_from=0.5,
        avg_stride=100,
        check_interval=500,
        collision="bgk",
    )
    assert cfg.tau < 0.52  # the unstable regime of the previous implementation
    out = run_armaly_case(cfg)
    res = out["result"]
    assert all(
        math.isfinite(v)
        for v in (res["x1_over_s"], res["rho_min"], res["rho_max"], res["max_speed_final"])
    )
    assert 0.85 < res["rho_min"] and res["rho_max"] < 1.2
    assert res["max_speed_final"] < 3.0 * cfg.u_bar
    # the diagnostic must be a genuine speed, not sqrt(sum of u^2 over the grid)
    assert res["max_speed_final"] < 1.0


def test_checkpoint_resume_matches_continuous_run(tmp_path):
    """Checkpoint/resume must reproduce the continuous run (bit-level).

    Simulates a compute-job timeout: a 200-step run (checkpoint every 100
    steps) is "crashed" by clearing the ``completed`` flag, then resumed to
    400 steps.  The resumed measurement must equal a fresh 400-step run with
    the same averaging window (avg_from=0.5 -> window 200..400 in both), and
    re-running the finished command must return the stored result without
    re-running the loop.
    """
    base = dict(
        re=800.0,
        hi=12,
        s=11,
        u_bar=0.1,
        l_over_h=14.0,
        up_over_hi=4.0,
        avg_from=0.5,
        avg_stride=50,
        check_interval=100,
        collision="bgk",
    )
    ref = run_armaly_case(ArmalyConfig(n_steps=400, **base))

    out = tmp_path / "crashed"
    run_armaly_case(ArmalyConfig(n_steps=200, checkpoint_every=100, **base), out_dir=out)
    ck = np.load(out / "checkpoint.npz")
    np.savez(
        out / "checkpoint.npz",
        f=ck["f"],
        step=ck["step"],
        n_acc=ck["n_acc"],
        acc=ck["acc"],
        acc_field=ck["acc_field"],
        history=ck["history"],
        steady_at=ck["steady_at"],
        n_avg_start=ck["n_avg_start"],
        completed=np.bool_(False),
        nx=ck["nx"],
        ny=ck["ny"],
        re=ck["re"],
        n_steps=ck["n_steps"],
        u_bar=ck["u_bar"],
        collision=ck["collision"],
    )

    res = run_armaly_case(ArmalyConfig(n_steps=400, checkpoint_every=100, **base), out_dir=out)
    assert res["result"]["x1_over_s"] == pytest.approx(ref["result"]["x1_over_s"], rel=1e-6)

    again = run_armaly_case(ArmalyConfig(n_steps=400, checkpoint_every=100, **base), out_dir=out)
    assert again["result"]["x1_over_s"] == res["result"]["x1_over_s"]


def test_checkpoint_extension_beyond_completed_budget_continues(tmp_path):
    """Extending a *completed* checkpoint to a larger budget must keep running.

    A finished short run (checkpoint ``completed=True`` at step 200) resumed
    with n_steps=400 and an averaging window that opens after the resume step
    (avg_from=0.6 -> 240..400) must reproduce a fresh 400-step run bit-for-bit,
    while re-running the original 200-step budget returns the stored state.
    """
    base = dict(
        re=800.0,
        hi=12,
        s=11,
        u_bar=0.1,
        l_over_h=14.0,
        up_over_hi=4.0,
        avg_stride=50,
        check_interval=100,
        collision="bgk",
    )
    out = tmp_path / "extend"
    run_armaly_case(
        ArmalyConfig(n_steps=200, avg_from=0.5, checkpoint_every=100, **base),
        out_dir=out,
    )
    extended = run_armaly_case(
        ArmalyConfig(n_steps=400, avg_from=0.6, checkpoint_every=100, **base),
        out_dir=out,
    )
    fresh = run_armaly_case(ArmalyConfig(n_steps=400, avg_from=0.6, **base))
    assert extended["result"]["steps_run"] == 400
    assert extended["result"]["average_window_steps"] == fresh["result"]["average_window_steps"]
    assert extended["result"]["x1_over_s"] == pytest.approx(fresh["result"]["x1_over_s"], rel=1e-6)
    # re-running the same extended budget returns the stored state unchanged
    again = run_armaly_case(
        ArmalyConfig(n_steps=400, avg_from=0.6, checkpoint_every=100, **base),
        out_dir=out,
    )
    assert again["result"]["steps_run"] == 400
    assert again["result"]["x1_over_s"] == extended["result"]["x1_over_s"]
