"""Tests for X198 BC sensitivity micro-test."""
import torch
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tensorlbm.boundary.boundaries_d3q27 import far_field_bc_27
from tensorlbm.cumulant_smag import collide_cumulant_smag_d3q27
from tensorlbm.d3q27 import correct_mass27, equilibrium27, stream27
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_resistance import _voxel_wetted_area
from tensorlbm.wall_model import wall_function_d3q27


def zero_grad_bc(f, u_in):
    f = f.clone()
    f[:, :, :, 0] = f[:, :, :, 1]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, 0, :, :] = f[:, 1, :, :]
    f[:, -1, :, :] = f[:, -2, :, :]
    f[:, :, 0, :] = f[:, :, 1, :]
    f[:, :, -1, :] = f[:, :, -2, :]
    return f


def run_bc(bc_fn, nx, ny, nz, u_in, nu, tau, solid, dpS, n_steps, warmup):
    device = solid.device
    rho0 = torch.ones(nz, ny, nx, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, device=device)
    ux0[solid] = 0
    f = equilibrium27(rho0, ux0, torch.zeros_like(ux0), torch.zeros_like(ux0))
    initial_mass = float(rho0.sum().item())
    drag_fric, drag_pres = [], []
    for step in range(1, n_steps + 1):
        f = collide_cumulant_smag_d3q27(f, tau, C_s=0.0)
        f = stream27(f)
        f, df, dp = wall_function_d3q27(f, solid, nu, y_val=0.5)
        f = bc_fn(f, u_in)
        if step % 100 == 0:
            f = correct_mass27(f, initial_mass)
        if step > warmup and math.isfinite(df):
            drag_fric.append(df)
            drag_pres.append(dp)
    n = len(drag_fric)
    if n == 0:
        return None
    win = max(1, n // 5)
    total = [(drag_fric[i] + drag_pres[i]) / dpS for i in range(n)]
    late = total[-win:]
    return sum(late) / win


@pytest.fixture
def setup():
    nx = ny = nz = 20
    u_in = 0.05
    re = 1000
    nu = u_in * 20 / re
    tau = 3 * nu + 0.5
    solid, _ = build_suboff_mask(SuboffHullType.BARE_HULL, nx, ny, nz, 7.0, 10.0, 10.0, 20.0, device="cpu")
    S = _voxel_wetted_area(solid, 1.0)
    dpS = 0.5 * 1.0 * u_in**2 * S
    return nx, ny, nz, u_in, nu, tau, solid, dpS


def test_baseline_runs(setup):
    nx, ny, nz, u_in, nu, tau, solid, dpS = setup
    ct = run_bc(far_field_bc_27, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    assert ct is not None
    assert math.isfinite(ct)


def test_variant_runs(setup):
    nx, ny, nz, u_in, nu, tau, solid, dpS = setup
    ct = run_bc(zero_grad_bc, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    assert ct is not None
    assert math.isfinite(ct)


def test_bc_difference_significant(setup):
    nx, ny, nz, u_in, nu, tau, solid, dpS = setup
    ct_base = run_bc(far_field_bc_27, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    ct_var = run_bc(zero_grad_bc, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    rel_diff = abs(ct_var - ct_base) / max(abs(ct_base), 1e-12)
    # Micro test shows large difference due to coarse grid + BC mismatch
    assert rel_diff > 0.02  # Falsifies H4 at this resolution


def test_results_json_exists():
    p = Path("/tmp/x198_bc_test/X198_results.json")
    assert p.exists()
    data = json.loads(p.read_text())
    assert "baseline" in data
    assert "variant" in data
    assert "comparison" in data
    assert data["comparison"]["lt_1pct"] is False


def test_stationarity_not_achieved_micro():
    # Micro test (L=20, 300 steps) should not be stationary
    p = Path("/tmp/x198_bc_test/X198_results.json")
    data = json.loads(p.read_text())
    assert data["baseline"]["stationary"] is False
    assert data["variant"]["stationary"] is False
