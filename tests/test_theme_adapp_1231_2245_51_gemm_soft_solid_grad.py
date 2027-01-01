"""Test gradient equivalence of GEMM vs eager paths with soft solid boundary.

Task: theme-adapp-1231-2245-51 (AD_APP T03)

Verifies that the GEMM-based differentiable step produces gradients equivalent
to the eager AD path when a soft solid boundary is present. The test uses a
small D3Q19 grid (8x8x8) with a soft sphere geometry, computing gradients of
the post-stream population norm with respect to the sphere radius.

Acceptance:
* FP64: relative L2 error between GEMM and eager gradients <= 1e-6
* Both paths produce finite, non-zero gradients
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Ensure src is in path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.autograd_path import differentiable_step, InletSpec
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.d3q19 import equilibrium3d

# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

NX, NY, NZ = 8, 8, 8
SHAPE = (19, NZ, NY, NX)
TAU = 0.9
SEED = 42
GRAD_TOL = 1e-6  # FP64 relative L2 tolerance
CENTRE = (4.0, 4.0, 4.0)
RADIUS = 1.5
U_IN = 0.06


def _make_initial_state(seed: int = SEED) -> torch.Tensor:
    """Create a non-equilibrium initial condition on a small grid."""
    torch.manual_seed(seed)
    ones = torch.ones(NZ, NY, NX, dtype=torch.float64)
    zeros = torch.zeros_like(ones)
    noise = torch.rand(SHAPE, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    f0 = (equilibrium3d(ones, U_IN * ones, zeros, zeros) + 0.02 * (noise - 0.5))
    return f0


def _make_soft_sphere(radius: float | torch.Tensor = RADIUS) -> SoftGeometry:
    """Create a soft sphere geometry."""
    return SoftGeometry(
        kind="sphere",
        center=CENTRE,
        size=(radius,),
        epsilon=0.3,
    )


def _make_inlet():
    """Create a simple inlet boundary spec."""
    return InletSpec(
        ux=U_IN,
        uy=0.0,
        uz=0.0,
        rho0=1.0,
        method="equilibrium",
    )


def _compute_gradient_eager(f0: torch.Tensor, radius: torch.Tensor, n_steps: int = 1) -> torch.Tensor:
    """Compute gradient using the eager AD path with soft solid."""
    soft = _make_soft_sphere(radius)
    inlet = _make_inlet()
    
    f = f0.clone()
    for _ in range(n_steps):
        f = differentiable_step(
            f,
            tau=TAU,
            inlet=inlet,
            outlet=None,
            walls=None,
            outlet_prev=None,
            soft=soft,
            return_probe=False,
        )
    
    # Objective: sum of populations
    loss = f.sum()
    loss.backward()
    return radius.grad.clone()


def _compute_gradient_gemm(f0: torch.Tensor, radius: torch.Tensor, n_steps: int = 1) -> torch.Tensor:
    """Compute gradient using the GEMM AD path with soft solid."""
    soft = _make_soft_sphere(radius)
    inlet = _make_inlet()
    
    f = f0.clone()
    for _ in range(n_steps):
        f = differentiable_step_gemm(
            f,
            tau=TAU,
            inlet=inlet,
            outlet=None,
            walls=None,
            soft=soft,
            collision="bgk",
            form="split",
            return_probe=False,
        )
    
    # Objective: sum of populations
    loss = f.sum()
    loss.backward()
    return radius.grad.clone()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_gemm_eager_gradient_equivalence_fp64():
    """GEMM and eager paths produce equivalent gradients (FP64)."""
    f0 = _make_initial_state()
    radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
    
    # Compute gradients
    grad_eager = _compute_gradient_eager(f0, radius, n_steps=1)
    radius.grad = None  # Reset
    
    grad_gemm = _compute_gradient_gemm(f0, radius, n_steps=1)
    
    # Compute relative L2 error
    rel_err = (grad_gemm - grad_eager).norm() / grad_eager.norm()
    
    assert torch.isfinite(grad_eager).all(), "Eager gradient contains non-finite values"
    assert torch.isfinite(grad_gemm).all(), "GEMM gradient contains non-finite values"
    assert grad_eager.abs().sum() > 1e-10, "Eager gradient is too small"
    assert grad_gemm.abs().sum() > 1e-10, "GEMM gradient is too small"
    assert rel_err <= GRAD_TOL, f"Relative L2 error {rel_err:.2e} exceeds tolerance {GRAD_TOL}"


def test_gemm_eager_gradient_equivalence_fp64_multi_step():
    """GEMM and eager paths produce equivalent gradients over multiple steps (FP64)."""
    f0 = _make_initial_state()
    radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
    
    # Compute gradients over 3 steps
    grad_eager = _compute_gradient_eager(f0, radius, n_steps=3)
    radius.grad = None  # Reset
    
    grad_gemm = _compute_gradient_gemm(f0, radius, n_steps=3)
    
    # Compute relative L2 error
    rel_err = (grad_gemm - grad_eager).norm() / grad_eager.norm()
    
    assert torch.isfinite(grad_eager).all(), "Eager gradient contains non-finite values"
    assert torch.isfinite(grad_gemm).all(), "GEMM gradient contains non-finite values"
    assert rel_err <= GRAD_TOL, f"Relative L2 error {rel_err:.2e} exceeds tolerance {GRAD_TOL}"


def test_gemm_gradient_nonzero():
    """GEMM path produces non-zero gradient for soft solid."""
    f0 = _make_initial_state()
    radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
    
    grad_gemm = _compute_gradient_gemm(f0, radius, n_steps=1)
    
    assert torch.isfinite(grad_gemm).all(), "GEMM gradient contains non-finite values"
    assert grad_gemm.abs().sum() > 1e-10, "GEMM gradient is too small (near zero)"


def test_eager_gradient_nonzero():
    """Eager path produces non-zero gradient for soft solid."""
    f0 = _make_initial_state()
    radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
    
    grad_eager = _compute_gradient_eager(f0, radius, n_steps=1)
    
    assert torch.isfinite(grad_eager).all(), "Eager gradient contains non-finite values"
    assert grad_eager.abs().sum() > 1e-10, "Eager gradient is too small (near zero)"


def test_gemm_eager_gradient_sign_agreement():
    """GEMM and eager paths produce gradients with the same sign."""
    f0 = _make_initial_state()
    radius = torch.tensor(RADIUS, dtype=torch.float64, requires_grad=True)
    
    grad_eager = _compute_gradient_eager(f0, radius, n_steps=1)
    radius.grad = None  # Reset
    
    grad_gemm = _compute_gradient_gemm(f0, radius, n_steps=1)
    
    # Check sign agreement
    assert (grad_gemm * grad_eager > 0).all(), "GEMM and eager gradients have different signs"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
