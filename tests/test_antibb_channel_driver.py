"""Tests for the production ABB wet-node channel driver.

The driver (:mod:`tensorlbm.boundary.antibb_channel_driver`) composes the main
solver's production streaming kernel (:func:`tensorlbm.solver.stream`) with the
Inamuro anti-bounceback wet-node boundary condition.  These tests verify that
the *integrated* path (production kernel + ABB rule) reproduces the analytic
Couette and Poiseuille profiles to well within the 15 % acceptance tolerance,
and that the prescribed wall velocity is imposed on the boundary node.
"""

from __future__ import annotations

import pytest
import torch

from tensorlbm.boundary.antibb_channel_driver import (
    AntibbChannelConfig,
    AntibbChannelSolver,
)

NU = 0.1
TAU = 3 * NU + 0.5
UMAX = 0.02
UWALL = 0.05


def _l2_rel(numeric: torch.Tensor, exact: torch.Tensor) -> float:
    d = (numeric.double() - exact.double()).norm()
    return float(d / exact.double().norm().clamp_min(1e-300))


def test_driver_couette_matches_analytic():
    """Moving-wall Couette through the production kernel + ABB rule."""
    ny = 17
    cfg = AntibbChannelConfig(ny=ny, nx=8, tau=TAU, u_wall_bottom=UWALL)
    s = AntibbChannelSolver(cfg)
    for _ in range(30000):
        s.step()
    _, ux, _ = s.macroscopic()
    H = cfg.hydraulic_width
    y = torch.arange(ny, dtype=torch.float64)
    exact = UWALL * (1.0 - y / H)  # ub=UWALL, ut=0
    prof = ux[:, 4].double()
    err = _l2_rel(prof[1:-1], exact[1:-1])
    assert err < 0.15, f"Couette driver error {err*100:.2f}% exceeds 15%"
    # the Dirichlet value is imposed on the boundary node itself
    assert float(ux[0, 4]) == pytest.approx(UWALL, rel=0.01)
    assert abs(s.mass_drift) < 1e-6


def test_driver_poiseuille_matches_analytic():
    """Pressure-driven Poiseuille (Guo force) through the production path."""
    ny = 17
    H = ny - 1
    force = 8.0 * NU * UMAX / H**2
    cfg = AntibbChannelConfig(ny=ny, nx=8, tau=TAU, force=force)
    s = AntibbChannelSolver(cfg)
    for _ in range(60000):
        s.step()
    _, ux, _ = s.macroscopic()
    y = torch.arange(ny, dtype=torch.float64)
    exact = force * y * (H - y) / (2.0 * NU)
    prof = ux[:, 4].double()
    err = _l2_rel(prof[1:-1], exact[1:-1])
    assert err < 0.15, f"Poiseuille driver error {err*100:.2f}% exceeds 15%"
    assert abs(s.mass_drift) < 1e-6


def test_driver_uses_production_stream_kernel():
    """The driver must stream through tensorlbm.solver.stream (integration)."""
    import tensorlbm.boundary.antibb_channel_driver as drv

    calls = {"n": 0}
    original = drv._production_stream

    def counting(f):
        calls["n"] += 1
        return original(f)

    drv._production_stream = counting
    try:
        cfg = AntibbChannelConfig(ny=9, nx=8, tau=TAU, u_wall_bottom=UWALL)
        s = AntibbChannelSolver(cfg)
        for _ in range(5):
            s.step()
    finally:
        drv._production_stream = original
    assert calls["n"] == 5, "driver did not use the production stream kernel"


def test_driver_rejects_bad_config():
    with pytest.raises(ValueError):
        AntibbChannelSolver(AntibbChannelConfig(ny=3, nx=8, tau=TAU))
    with pytest.raises(ValueError):
        AntibbChannelSolver(AntibbChannelConfig(ny=9, nx=8, tau=0.5))
