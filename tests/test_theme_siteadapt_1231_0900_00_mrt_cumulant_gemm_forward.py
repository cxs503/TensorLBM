"""Forward numerical consistency verification for MRT/Cumulant GEMM collision kernels.

Task: theme-siteadapt-1231-0900-00 (SITE_ADAPT T06)
Verify that the GEMM-based MRT/Cumulant collision kernels produce results
numerically identical to their eager counterparts (relative error ≤1e-6 for FP32,
≤1e-12 for FP64), and that gradients are also equivalent (relative error ≤1e-6).
"""

import pytest
import torch

from tensorlbm.collision_d3q19_advanced import collide_cumulant_d3q19
from tensorlbm.gemm_collision import collide_cumulant_gemm, collide_mrt_gemm
from tensorlbm.solver3d import collide_mrt3d


def _make_input(device="cpu", dtype=torch.float32):
    """Create a small random positive population tensor (19, 4, 4, 4)."""
    f = torch.randn(19, 4, 4, 4, device=device, dtype=dtype, requires_grad=True)
    # Ensure positive populations (physical constraint)
    f = torch.abs(f) + 0.1
    return f


def _compute_forward(f, collide_fn, **kwargs):
    """Compute forward collision result."""
    return collide_fn(f, **kwargs)


def _compute_gradient(f, collide_fn, **kwargs):
    """Compute gradient of sum(f_col) w.r.t. f."""
    f_col = collide_fn(f, **kwargs)
    loss = f_col.sum()
    loss.backward()
    return f.grad.clone()


class TestMRTGEMMForwardConsistency:
    """Test MRT GEMM forward numerical consistency vs eager MRT."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_consistency(self, dtype):
        """MRT GEMM forward result vs eager MRT forward result."""
        device = "cpu"
        f = _make_input(device, dtype)

        # Eager forward
        f_eager = f.clone().detach().requires_grad_(False)
        ref = _compute_forward(f_eager, collide_mrt3d, tau=1.0)

        # GEMM forward
        f_gemm = f.clone().detach().requires_grad_(False)
        got = _compute_forward(f_gemm, collide_mrt_gemm, tau=1.0)

        # Compare
        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_gradient_consistency(self, dtype):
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
        tol = 1e-6
        torch.testing.assert_close(grad_gemm, grad_eager, rtol=tol, atol=tol)


class TestCumulantGEMMForwardConsistency:
    """Test Cumulant GEMM forward numerical consistency vs eager Cumulant."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_consistency(self, dtype):
        """Cumulant GEMM forward result vs eager Cumulant forward result."""
        device = "cpu"
        f = _make_input(device, dtype)

        # Eager forward
        f_eager = f.clone().detach().requires_grad_(False)
        ref = _compute_forward(f_eager, collide_cumulant_d3q19, tau=1.0)

        # GEMM forward
        f_gemm = f.clone().detach().requires_grad_(False)
        got = _compute_forward(f_gemm, collide_cumulant_gemm, tau=1.0)

        # Compare
        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_gradient_consistency(self, dtype):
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
        tol = 1e-6
        torch.testing.assert_close(grad_gemm, grad_eager, rtol=tol, atol=tol)


if __name__ == "__main__":
    # Run tests manually
    pytest.main([__file__, "-v"])
