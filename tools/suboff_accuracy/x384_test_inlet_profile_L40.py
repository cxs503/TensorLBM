#!/usr/bin/env python3
"""Tests for X384 inlet-profile L=40 two-arm tool (fast L=20 smokes + unit checks)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x384_inlet_profile_L40 as m  # noqa: E402

L20 = 20.0
FTT20 = L20 / m.U_IN


def test_profile_plane_bulk_matched():
    nz = ny = 84
    plane = m.build_profile_plane(nz, ny, m.DELTA_FRAC * 40.0)
    assert tuple(plane.shape) == (19, nz, ny, 1)
    from tensorlbm.d3q19 import macroscopic3d

    rho, vx, vy, vz = macroscopic3d(plane)
    assert abs(float(vx.mean()) - m.U_IN) <= 1e-12 * m.U_IN  # bulk-matched
    assert float(vx[:, 0].abs().max()) == 0.0  # no-slip at wall cells
    assert float(vx[:, ny - 1].abs().max()) == 0.0
    assert float(vx[nz // 2, ny // 2]) > m.U_IN  # centre boosted by bulk match
    assert abs(float(rho.mean()) - m.RHO0) <= 1e-12
    assert float(vy.abs().max()) == 0.0 and float(vz.abs().max()) == 0.0


def test_profile_plane_monotone_from_wall():
    nz = ny = 41
    plane = m.build_profile_plane(nz, ny, 2.0)
    from tensorlbm.d3q19 import macroscopic3d

    _, vx, _, _ = macroscopic3d(plane)
    col = vx[nz // 2, : ny // 2]
    diffs = col[1:] - col[:-1]
    assert bool((diffs >= -1e-15).all())  # non-decreasing from wall to centre


def _synthetic(n: int, drift_pct: float = 0.0, noise_pct: float = 0.0) -> list[float]:
    base = 0.003142
    rng = torch.Generator().manual_seed(7)
    out = []
    for i in range(n):
        v = base * (1.0 + drift_pct / 100.0 * i / max(1, n - 1))
        if noise_pct:
            v *= 1.0 + (torch.randn(1, generator=rng).item()) * noise_pct / 100.0
        out.append(v)
    return out


def test_stationarity_triad_stationary():
    ct = _synthetic(8 * 667, noise_pct=0.05)
    res = m.stationarity_triad(ct, 0, ftt_steps=667.0)
    assert res["stationary"] is True
    assert res["n_ftt_blocks"] >= 8
    assert res["ci95_pct"] <= 1.0


def test_stationarity_triad_drift_rejected():
    ct = _synthetic(8 * 667, drift_pct=2.0)  # 2% linear drift > 1% trend gate
    res = m.stationarity_triad(ct, 0, ftt_steps=667.0)
    assert res["stationary"] is False
    assert res["trend_pct"] > 1.0


def test_stationarity_triad_short_window():
    res = m.stationarity_triad([0.003, 0.0031], 0, ftt_steps=667.0)
    assert res["stationary"] is False


def test_stationarity_triad_warmup_excluded():
    ct = [1.0] * 1000 + _synthetic(8 * 667, noise_pct=0.05)
    res = m.stationarity_triad(ct, 1000, ftt_steps=667.0)
    assert res["stationary"] is True
    assert res["window_steps"] == 8 * 667


def _run_smoke(arm: str, steps: int = 20, L: float = L20):
    res = m.run_arm(arm, steps, None, L=L)
    return res


def test_smoke_armA_finite():
    res = _run_smoke("A")
    assert len(res["forces_fx"]) == 20
    assert all(math.isfinite(x) for x in res["forces_fx"])
    assert all(math.isfinite(x) for x in res["ct_series"])
    assert res["L"] == L20


def test_smoke_armB_finite_and_plane_applied():
    res = _run_smoke("B")
    assert all(math.isfinite(x) for x in res["forces_fx"])
    # direct check: one profile_step must leave the x=0 plane == profile plane
    cfg = m.build_config(1, L20)
    _, w = m.build_geometry(cfg)
    nz, ny, _nx = cfg.grid.nz, cfg.grid.ny, cfg.grid.nx
    f0 = m.initial_field(w, cfg)
    inlet, outlet, walls = cfg.specs
    plane = m.build_profile_plane(nz, ny, m.DELTA_FRAC * L20)
    f1 = m.profile_step(
        f0,
        float(cfg.tau),
        None,
        return_probe=False,
        outlet=outlet,
        walls=walls,
        weight=w,
        form="split",
        backward_precision="float64",
        profile_plane=plane,
    )
    assert torch.equal(f1[..., 0], plane[..., 0])  # bit-exact plane overwrite


def test_armA_determinism():
    r1 = _run_smoke("A", steps=20)
    r2 = _run_smoke("A", steps=20)
    assert r1["forces_fx"] == r2["forces_fx"]  # bit-identical


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
