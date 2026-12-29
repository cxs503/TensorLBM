"""Test gradient equivalence of GEMM-based MRT/Cumulant vs eager AD.

Task: theme-adapp-1229-1527-20 (AD_APP T03)
Verify that the GEMM-based collision kernels produce gradients equivalent
to the eager AD implementations (relative error ≤1e-6).
"""

import torch
import pytest

from tensorlbm.gemm_collision import collide_mrt_gemm, collide_cumulant_gemm
from tensorlbm.solver3d import collide_mrt3d
from tensorlbm.collision_d3q19_advanced import collide_cumulant_d3q19


def _make_input(device="cpu", dtype=torch.float32):
    """Create a small random population tensor (19, 4, 4, 4)."""
    f = torch.randn(19, 4, 4, 4, device=device, dtype=dtype, requires_grad=True)
    # Ensure positive populations
    f = torch.abs(f) + 0.1
    return f


def _compute_gradient(f, collide_fn, **kwargs):
    """Compute gradient of sum(f_col) w.r.t. f."""
    f_col = collide_fn(f, **kwargs)
    loss = f_col.sum()
    loss.backward()
    return f.grad.clone()


class TestMRTGEMMGradient:
    """Test MRT GEMM gradient equivalence."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_gradient_equivalence(self, dtype):
        """MRT GEMM gradient vs eager MRT gradient."""
        device = "cpu"
        f = _make_input(device, dtype)
        
        # Eager gradient
        f_eager = f.clone().detach().requires_grad_(True)
        grad_eager = _compute_gradient(f_eager, collide_mrt3d, tau=1.0)
        
        # GEMM gradient
        f_gemm = f.clone().detach().requires_grad_(True)
        grad_gemm = _compute_gradient(f_gemm, collide_mrt_gemm, tau=1.0)
        
        # Compare
        rel_error = (grad_gemm - grad_eager).abs().max() / grad_eager.abs().max()
        assert rel_error < 1e-6, f"MRT gradient relative error {rel_error} > 1e-6"


class TestCumulantGEMMGradient:
    """Test Cumulant GEMM gradient equivalence."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_gradient_equivalence(self, dtype):
        """Cumulant GEMM gradient vs eager Cumulant gradient."""
        device = "cpu"
        f = _make_input(device, dtype)
        
        # Eager gradient
        f_eager = f.clone().detach().requires_grad_(True)
        grad_eager = _compute_gradient(f_eager, collide_cumulant_d3q19, tau=1.0)
        
        # GEMM gradient
        f_gemm = f.clone().detach().requires_grad_(True)
        grad_gemm = _compute_gradient(f_gemm, collide_cumulant_gemm, tau=1.0)
        
        # Compare
        rel_error = (grad_gemm - grad_eager).abs().max() / grad_eager.abs().max()
        assert rel_error < 1e-6, f"Cumulant gradient relative error {rel_error} > 1e-6"


if __name__ == "__main__":
    # Run tests manually
    pytest.main([__file__, "-v"])
