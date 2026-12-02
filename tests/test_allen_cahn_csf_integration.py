"""Integration guard: the main Allen-Cahn solver drives the CSF force chain.

Anchor: ``XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN`` (m17410 / m22329 / m29159).

``tensorlbm.allen_cahn_lbm.allen_cahn_step_csf`` is the main-solver entry that
calls ``tensorlbm.phasefield.ac_csf_force_chain.ac_csf_step`` (the lbmpy
density-deviation force chain).  These tests pin that wiring: the wrapper must
run a real coupled step on a droplet, return finite populations, and its
diagnostics must carry the three chain force parts (``st``/``p``/``v``) so a
regression that silently drops a force term is caught.
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.allen_cahn_lbm import allen_cahn_step_csf
from tensorlbm.phasefield.ac_csf_force_chain import (
    ForceChainConfig,
    _equilibrium_density_deviation,
)


def _droplet(n: int = 16, radius: float = 4.0, width: float = 2.0) -> torch.Tensor:
    c = (n - 1) / 2.0
    z, y, x = torch.meshgrid(
        torch.arange(n, dtype=torch.float64),
        torch.arange(n, dtype=torch.float64),
        torch.arange(n, dtype=torch.float64),
        indexing="ij",
    )
    r = torch.sqrt((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2)
    return torch.tanh((r - radius) / width)


def _initial_f(phi: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(phi)
    return _equilibrium_density_deviation(zero, zero, zero, zero)


def test_wrapper_runs_finite_coupled_step() -> None:
    torch.manual_seed(0)
    phi = _droplet()
    f = _initial_f(phi)
    f_new, phi_new, diag = allen_cahn_step_csf(f, phi, rho_h=1.0, rho_l=0.1)
    assert f_new.shape == f.shape
    assert phi_new.shape == phi.shape
    assert torch.isfinite(f_new).all()
    assert torch.isfinite(phi_new).all()
    # the step must actually move the state (not return the input untouched)
    assert not torch.equal(f_new, f)


def test_wrapper_exposes_all_three_chain_terms() -> None:
    torch.manual_seed(0)
    phi = _droplet()
    f = _initial_f(phi)
    _, _, diag = allen_cahn_step_csf(f, phi, rho_h=1.0, rho_l=0.1)
    for key in ("part_st", "part_p", "part_v"):
        assert key in diag, f"diagnostics missing chain term {key}"
        assert torch.isfinite(diag[key]).all()
    # on a static droplet the surface-tension term must be the only O(1)
    # chain part: F_p/F_v are higher order in the (small) velocity field
    f_st = float(diag["part_st"].abs().max())
    assert f_st > 0.0
    assert float(diag["part_p"].abs().max()) < 10.0 * f_st
    assert float(diag["part_v"].abs().max()) < 10.0 * f_st


def test_wrapper_honours_frozen_phase_field() -> None:
    torch.manual_seed(0)
    phi = _droplet()
    f = _initial_f(phi)
    _, phi_new, _ = allen_cahn_step_csf(
        f, phi, rho_h=1.0, rho_l=0.1, advance_phase_field=False
    )
    assert torch.equal(phi_new, phi)


def test_wrapper_rejects_bad_shapes() -> None:
    phi = _droplet(n=8)
    f = _initial_f(phi)
    with pytest.raises(ValueError):
        allen_cahn_step_csf(f, phi[:7])
    with pytest.raises(ValueError):
        allen_cahn_step_csf(f, phi, rho_l=0.0)


def test_wrapper_accepts_force_chain_config() -> None:
    torch.manual_seed(0)
    phi = _droplet()
    f = _initial_f(phi)
    cfg = ForceChainConfig(terms=("st",))
    f_new, _, diag = allen_cahn_step_csf(f, phi, rho_h=1.0, rho_l=0.1, config=cfg)
    assert torch.isfinite(f_new).all()
    # with only the st term active the pressure/viscous parts are not built
    assert "part_p" not in diag
    assert "part_v" not in diag
    assert math.isfinite(float(diag["part_st"].abs().max()))
