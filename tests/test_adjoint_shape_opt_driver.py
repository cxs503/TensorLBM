"""Tests for the adjoint shape-optimisation driver (L3 integration evidence).

The driver (:mod:`benchmarks.adjoint_shape_opt_driver`) is the integration
caller for the flow-response adjoint: the main optimisation path consumes
``fixed_point_adjoint`` and the step must actually improve the objective, while
the frozen-field surrogate (negative control) moves the wrong way.

Two invariants are asserted:

* the integration call site ``fixed_point_adjoint(steady)`` is present in the
  driver source (the maturity gate re-verifies this by grep);
* a single adjoint-driven step on a tiny grid improves the converged lift, and
  the step is flagged ``optimization_path_eligible`` (the single gate of
  :func:`tensorlbm.adjoint.optimization_path_eligible`).

The grid is deliberately tiny so the test stays in CI time budget; the full
two-step trajectory is produced by the driver CLI / cluster run
(``artifacts/adjoint_shape_opt_driver.json``).
"""

from __future__ import annotations

import os

import pytest

from tensorlbm.adjoint import optimization_path_eligible

DRIVER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks",
    "adjoint_shape_opt_driver.py",
)


def test_integration_call_site_present():
    """The gate grep anchor: the driver genuinely calls the adjoint."""
    with open(DRIVER) as fh:
        src = fh.read()
    assert "fixed_point_adjoint(steady)" in src
    assert "from tensorlbm.fixed_point_adjoint import fixed_point_adjoint" in src


def test_gate_rejects_frozen_contract():
    """The frozen-field contract must stay out of the optimisation path."""
    assert (
        optimization_path_eligible({"shape_derivative_only": True, "includes_flow_response": False})
        is False
    )
    assert (
        optimization_path_eligible({"shape_derivative_only": False, "includes_flow_response": True})
        is True
    )


def test_one_adjoint_step_improves_lift():
    """One adjoint-driven step on a tiny grid improves the converged lift."""
    from benchmarks.adjoint_shape_opt_driver import run_optimisation

    cfg = dict(nx=16, ny=12, diameter=2.0, tau=0.6, u_bulk=0.05, epsilon=0.3, wall_thickness=2)
    solve = dict(max_steps=2500, min_steps=200, tol=1e-9, check_every=50)
    res = run_optimisation(cfg, solve, y_c0=6.0, step_size=1.5, n_steps=1)

    step = res["trajectory"][0]
    # the adjoint step is eligible and actually improves lift
    assert step["optimization_path_eligible"] is True
    assert step["shape_derivative_only"] is False
    assert step["includes_flow_response"] is True
    assert step["improved"] is True
    assert step["dC_L"] > 0.0
    # the flow response is carried by the adjoint (non-trivial decomposition)
    assert abs(step["flow_response_term"]) > 0.0
    # the frozen-field negative control moves the wrong way
    assert res["verdict"]["frozen_control_wrong_way"] is True
    assert res["verdict"]["pass"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
