"""Regression test for the LBM-SQUARE-CYL-RE100 benchmark pipeline.

Root cause fixed (m30627)
-------------------------
The benchmark pipeline paired ``collide_bgk2d`` -- which reads the populations
with the C2Q9 index ordering from ``tensorlbm.boundary.d2q9`` -- with the
top-level ``stream`` / ``far_field_bc_2d`` / ``compute_obstacle_forces`` /
``equilibrium`` operators, which all use the *different* top-level
``tensorlbm.d2q9.C`` ordering.  The two orderings differ by a 2<->3 and 7<->8
swap, so the collision step read the populations in the wrong ordering and
scrambled the velocity field every step.  The symptom was a grossly inflated
drag (Cd ~ 38 instead of ~ 1.5) and a suppressed Strouhal number.

The fix makes the whole pipeline use one consistent lattice (the top-level
``tensorlbm.d2q9.C``) by switching the collision to ``collide_bgk``.
``collide_bgk2d`` itself is left untouched because its other callers (e.g. the
ASBL verification) are self-consistent in the C2Q9 order.

Invariant pinned here
---------------------
A uniform free stream with no obstacle must be preserved by one pipeline step
(to round-off): the collision is self-consistent, streaming is periodic, the
momentum-exchange force is zero, and the far-field BC re-imposes the same
equilibrium.  This holds on the fixed pipeline and is violated by the pre-fix
one (the C2Q9 collision scrambles the velocity), so the test fails before the
fix and passes after.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorlbm.d2q9 import equilibrium, macroscopic


def _load_pipeline_step():
    """Import ``pipeline_step`` from the benchmark script (no side effects)."""
    run_path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "LBM-SQUARE-CYL-RE100"
        / "run.py"
    )
    spec = importlib.util.spec_from_file_location("_square_cyl_re100_run", run_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pipeline_step


def test_pipeline_preserves_uniform_freestream():
    """One pipeline step must preserve a uniform free stream (no obstacle)."""
    pipeline_step = _load_pipeline_step()

    ny = nx = 16
    u_in = 0.125  # matches case.json
    tau = 0.515  # matches case.json
    mask = torch.zeros((ny, nx), dtype=torch.bool)  # no obstacle

    f = equilibrium(
        torch.ones((ny, nx)),
        torch.full((ny, nx), u_in),
        torch.zeros((ny, nx)),
    )

    f_new, fx, fy = pipeline_step(f, tau, u_in, mask)
    rho, ux, uy = macroscopic(f_new)

    # No obstacle -> zero momentum-exchange force.
    assert fx.item() == pytest.approx(0.0, abs=1e-5)
    assert fy.item() == pytest.approx(0.0, abs=1e-5)

    # Uniform free stream preserved (the pre-fix C2Q9 collision scrambles this).
    assert rho.mean().item() == pytest.approx(1.0, abs=1e-4)
    assert ux.mean().item() == pytest.approx(u_in, abs=1e-4)
    assert uy.mean().item() == pytest.approx(0.0, abs=1e-4)


def test_collision_operator_is_lattice_consistent():
    """The collision used by the pipeline must agree with the top-level lattice.

    Directly pins the invariant that was violated: applying the pipeline's
    collision to a top-level equilibrium must preserve the top-level
    macroscopic state.  ``collide_bgk2d`` (C2Q9 order) fails this; the
    top-level ``collide_bgk`` passes it.
    """
    from tensorlbm.solver import collide_bgk

    ny = nx = 8
    u_in = 0.1
    f = equilibrium(
        torch.ones((ny, nx)),
        torch.full((ny, nx), u_in),
        torch.zeros((ny, nx)),
    )
    f_new = collide_bgk(f, 0.515)
    rho, ux, uy = macroscopic(f_new)
    assert rho.mean().item() == pytest.approx(1.0, abs=1e-5)
    assert ux.mean().item() == pytest.approx(u_in, abs=1e-5)
    assert uy.mean().item() == pytest.approx(0.0, abs=1e-5)
