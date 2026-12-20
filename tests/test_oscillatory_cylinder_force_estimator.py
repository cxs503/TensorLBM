"""Regression guards for the oscillatory-cylinder E1 momentum-exchange estimator."""

from __future__ import annotations

import math

import numpy as np
import torch

from tensorlbm.d2q9 import equilibrium
from tensorlbm.oscillatory_cylinder_inertia import (
    ArmCase,
    circle_mask,
    harmonic_decompose,
    inertia_coefficient,
    run_arm,
)


def test_run_arm_uses_wet_node_ladd_on_curved_staircase_body():
    """E1 must exclude solid-interior links; legacy sum is retained only as diagnostics."""
    case = ArmCase(
        name="estimator-regression",
        D=8,
        kc=1.0,
        beta=50.0,
        u0=0.04,
        box=4.0,
        transient=0.0,
        measure=1.0,
    )
    result, trace = run_arm(case, threads=1)

    assert result["force_estimator"]["E1"] == "wet_node_fluid_solid_links"
    assert "F_mem_legacy" in trace
    # The production loop zeroes solid-interior populations, so the two forms
    # coincide on this trajectory.  The independent synthetic-state test below
    # covers the curved-body case where the legacy form is biased.
    assert np.allclose(trace["F_mem"], trace["F_mem_legacy"], rtol=1e-6, atol=1e-12)

    dec = harmonic_decompose(
        trace["t"],
        trace["F_mem"],
        trace["omega"],
        t0=result["numerics"]["measure_start_step"],
        t1=result["numerics"]["measure_start_step"] + case.measure * result["numerics"]["T_steps"],
        nh=2,
    )
    expected = inertia_coefficient(
        dec["cos"], result["numerics"]["a0"], result["geometry"]["D_halfway"]
    )
    assert math.isclose(
        result["kpi"]["E1_mem_halfway"]["C_I"], expected, rel_tol=1e-12, abs_tol=1e-12
    )


def test_wet_node_helper_ignores_solid_interior_population():
    """A population on a solid->solid link must not contribute to wall force."""
    from tensorlbm.boundary.boundaries import compute_obstacle_forces
    from tensorlbm.momentum_exchange import momentum_exchange_wet_node_2d
    from tensorlbm.oscillatory_cylinder_inertia import _momentum_exchange_forces

    nx = 32
    mask = circle_mask(nx, nx, 8)
    rho = torch.ones((nx, nx), dtype=torch.float64)
    zero = torch.zeros_like(rho)
    f = equilibrium(rho, zero, zero)

    # Pick a solid cell whose upstream neighbour in direction +x is also solid.
    # Direction +x then carries momentum only along a solid-interior link.
    ys, xs = torch.where(mask & torch.roll(mask, shifts=1, dims=1))
    assert ys.numel() > 0
    y, x = int(ys[0]), int(xs[0])
    f[1, y, x] += 0.25

    wet, legacy = _momentum_exchange_forces(f, mask)
    wet_ref = momentum_exchange_wet_node_2d(f, mask)
    legacy_ref = compute_obstacle_forces(f, mask)
    assert wet == wet_ref
    assert legacy == legacy_ref
    assert not math.isclose(wet[0], legacy[0], rel_tol=1e-6, abs_tol=1e-12)
