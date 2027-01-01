"""Constraint-gate tests for ``differentiable_step_gemm``: three docstring-declared
but previously untested parameter interactions.

Task key: theme-adapp-1231-1400-01 (AD_APP T03 follow-up).

The ``differentiable_step_gemm`` docstring declares three constraints that had no
corresponding test:

1. ``force`` is supported only with ``collision="bgk"``; with ``"mrt"`` or
   ``"cumulant"`` it raises ``ValueError``.
2. ``form="packed"`` applies to the BGK collision only; with ``"mrt"`` or
   ``"cumulant"`` it raises ``ValueError``.
3. ``collision_rates`` is only accepted for ``"mrt"`` and ``"cumulant"``;
   with ``"bgk"`` it raises ``ValueError``.

All three are fail-closed gates: the function must reject the invalid combination
before any computation begins.
"""

from __future__ import annotations

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SHAPE = (4, 4, 4)
TAU = 0.8


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Non-equilibrium initial condition."""
    generator = torch.Generator().manual_seed(42)
    rho = torch.ones(SHAPE, dtype=dtype)
    ux = 0.01 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uy = 0.005 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uz = 0.002 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    return equilibrium3d(rho, ux, uy, uz)


# ---------------------------------------------------------------------------
# Gate 1: force is incompatible with MRT / cumulant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
def test_force_raises_for_non_bgk_collision(collision: str) -> None:
    """force parameter must raise ValueError for MRT and cumulant collisions."""
    f = _state().requires_grad_(True)
    force = torch.tensor([0.01, 0.0, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="force is supported only with the 'bgk' collision"):
        differentiable_step_gemm(f, TAU, collision=collision, force=force)


# ---------------------------------------------------------------------------
# Gate 2: form="packed" is incompatible with MRT / cumulant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
def test_form_packed_raises_for_non_bgk_collision(collision: str) -> None:
    """form='packed' must raise ValueError for MRT and cumulant collisions."""
    f = _state().requires_grad_(True)
    with pytest.raises(ValueError, match="form='packed' selects the BGK GEMM form"):
        differentiable_step_gemm(f, TAU, collision=collision, form="packed")


# ---------------------------------------------------------------------------
# Gate 3: collision_rates is incompatible with BGK
# ---------------------------------------------------------------------------


def test_collision_rates_raises_for_bgk_collision() -> None:
    """collision_rates must raise ValueError for BGK collision."""
    f = _state().requires_grad_(True)
    with pytest.raises(ValueError, match="collision_rates is only accepted for the 'mrt' and 'cumulant' collisions"):
        differentiable_step_gemm(f, TAU, collision="bgk", collision_rates={"s_e": 1.19})


# ---------------------------------------------------------------------------
# Sanity: the valid combinations still work
# ---------------------------------------------------------------------------


def test_force_works_with_bgk() -> None:
    """force parameter works correctly with BGK collision."""
    f = _state().requires_grad_(True)
    force = torch.tensor([0.01, 0.0, 0.0], dtype=torch.float64)
    out = differentiable_step_gemm(f, TAU, collision="bgk", force=force)
    assert torch.isfinite(out).all()


def test_form_packed_works_with_bgk() -> None:
    """form='packed' works correctly with BGK collision."""
    f = _state().requires_grad_(True)
    out = differentiable_step_gemm(f, TAU, collision="bgk", form="packed")
    assert torch.isfinite(out).all()


def test_collision_rates_works_with_mrt() -> None:
    """collision_rates works correctly with MRT collision."""
    f = _state().requires_grad_(True)
    out = differentiable_step_gemm(f, TAU, collision="mrt", collision_rates={"s_e": 1.19})
    assert torch.isfinite(out).all()


def test_collision_rates_works_with_cumulant() -> None:
    """collision_rates works correctly with cumulant collision."""
    f = _state().requires_grad_(True)
    out = differentiable_step_gemm(f, TAU, collision="cumulant", collision_rates={"omega_b": 0.9})
    assert torch.isfinite(out).all()
