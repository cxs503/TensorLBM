"""Independent manufactured pressure gradient, true residual and failure propagation."""

import numpy as np
import pytest

from tensorlbm.vof_free_surface.solver import VOFChannelFlow, VOFConfig


def manufactured(n, ratio, kind):
    cfg = VOFConfig(
        nx=n,
        ny=n,
        length_x=1.0,
        length_y=1.0,
        rho_liquid=ratio,
        pressure_tol=1e-12,
        max_pressure_iterations=1000,
    )
    h = 1 / n
    x, y = np.meshgrid((np.arange(n) + 0.5) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    if kind == "layer":
        fraction = (y < 0.5).astype(float)
    elif kind == "disk":
        fraction = ((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.22**2).astype(float)
    else:
        fraction = (np.indices((n, n)).sum(axis=0) % 2).astype(float)
    rho = 1 + (ratio - 1) * fraction
    ax = 0.02 / (rho + np.roll(rho, 1, axis=0))
    ay = np.zeros((n, n + 1))
    ay[:, 1:-1] = 0.02 / (rho[:, 1:] + rho[:, :-1])
    p = np.cos(2 * np.pi * x) * np.cos(np.pi * y)
    p -= p.mean()
    xf = np.arange(n)[:, None] * h
    yf = np.arange(1, n)[None, :] * h
    gx = -2 * np.sin(2 * np.pi * xf) * np.sin(np.pi * h) * np.cos(np.pi * y) / h
    gy = -2 * np.cos(2 * np.pi * x[:, :1]) * np.sin(np.pi * yf) * np.sin(np.pi * h / 2) / h
    u = ax * gx
    v = np.zeros((n, n + 1))
    v[:, 1:-1] = ay[:, 1:-1] * gy
    rhs = (np.roll(u, -1, axis=0) - u + v[:, 1:] - v[:, :-1]) / h
    return cfg, fraction, ax, ay, p, u, v, rhs


@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("ratio", [10, 1000])
@pytest.mark.parametrize("kind", ["layer", "disk", "checker"])
def test_pressure_true_residual(n, ratio, kind):
    cfg, fraction, ax, ay, p, u, v, rhs = manufactured(n, ratio, kind)
    solver = VOFChannelFlow(cfg, fraction)
    out = solver._solve_pressure(rhs, ax, ay)
    assert solver.pressure_stop_reason == "converged"
    assert solver.pressure_relative_residual <= cfg.pressure_tol
    assert np.max(np.abs(out - p)) < 1e-8
    uc = u - ax * (out - np.roll(out, 1, axis=0)) / cfg.dx
    vc = v.copy()
    vc[:, 1:-1] -= ay[:, 1:-1] * (out[:, 1:] - out[:, :-1]) / cfg.dy
    div = (np.roll(uc, -1, axis=0) - uc + vc[:, 1:] - vc[:, :-1]) / cfg.dx
    assert np.max(np.abs(div)) < 1e-8
    solver.p = out.copy()
    solver._solve_pressure(rhs, ax, ay)
    assert solver.pressure_iterations == 0
    assert not solver._solve_pressure(np.zeros_like(rhs), ax, ay).any()
    assert solver.pressure_iterations == 0


def test_iteration_limit_and_invalid_input():
    cfg, fraction, ax, ay, _, _, _, rhs = manufactured(32, 1000, "disk")
    cfg.max_pressure_iterations = 1
    solver = VOFChannelFlow(cfg, fraction)
    with pytest.raises(RuntimeError, match="iteration_limit"):
        solver._solve_pressure(rhs, ax, ay)
    assert solver.pressure_relative_residual > cfg.pressure_tol
    ax[0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid pressure"):
        solver._solve_pressure(rhs, ax, ay)
    assert solver.pressure_stop_reason == "invalid_input"


def test_step_rejects_before_transport():
    cfg, fraction, _, _, _, _, _, _ = manufactured(32, 1000, "disk")
    cfg.max_pressure_iterations = 1
    solver = VOFChannelFlow(cfg, fraction)
    old = [a.copy() for a in (solver.F, solver.u, solver.v, solver.p)]
    with pytest.raises(RuntimeError, match="pressure projection"):
        solver.step(0.001)
    for before, after in zip(old, (solver.F, solver.u, solver.v, solver.p), strict=True):
        np.testing.assert_array_equal(before, after)
    assert solver.t == 0.0
    assert solver.time_steps == 0
    assert solver.clipped_volume == 0.0
