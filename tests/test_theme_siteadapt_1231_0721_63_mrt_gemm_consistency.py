"""Test forward numerical consistency of MRT GEMM vs eager MRT.

Task: theme-siteadapt-1231-0721-63 (SITE_ADAPT T10)
Verify that the GEMM-based MRT collision kernel produces field quantities
(f, rho, u) numerically identical to the eager implementation
(relative error ≤1e-12 for fp64, ≤1e-6 for fp32).
"""

import pytest
import torch

from tensorlbm.d3q19 import macroscopic3d
from tensorlbm.gemm_collision import collide_mrt_gemm
from tensorlbm.solver3d import collide_mrt3d


def _make_input(device="cpu", dtype=torch.float32):
    """Create a small random population tensor (19, 4, 4, 4)."""
    f = torch.randn(19, 4, 4, 4, device=device, dtype=dtype, requires_grad=True)
    # Ensure positive populations to avoid unphysical states
    f = torch.abs(f) + 0.1
    return f


class TestMRTGEMMForwardConsistency:
    """Test MRT GEMM forward consistency with eager MRT."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_f_consistency(self, dtype):
        """Population tensor f must match within tolerance."""
        device = "cpu"
        f = _make_input(device, dtype)
        tau = torch.tensor(0.8, dtype=dtype)

        f_eager = f.clone().detach().requires_grad_(True)
        f_gemm = f.clone().detach().requires_grad_(True)

        out_eager = collide_mrt3d(f_eager, tau=tau)
        out_gemm = collide_mrt_gemm(f_gemm, tau=tau)

        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(out_gemm, out_eager, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_rho_consistency(self, dtype):
        """Density rho must match within tolerance."""
        device = "cpu"
        f = _make_input(device, dtype)
        tau = torch.tensor(0.8, dtype=dtype)

        f_eager = f.clone().detach().requires_grad_(True)
        f_gemm = f.clone().detach().requires_grad_(True)

        out_eager = collide_mrt3d(f_eager, tau=tau)
        out_gemm = collide_mrt_gemm(f_gemm, tau=tau)

        rho_eager = out_eager.sum(0)
        rho_gemm = out_gemm.sum(0)

        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(rho_gemm, rho_eager, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_u_consistency(self, dtype):
        """Velocity u must match within tolerance."""
        device = "cpu"
        f = _make_input(device, dtype)
        tau = torch.tensor(0.8, dtype=dtype)

        f_eager = f.clone().detach().requires_grad_(True)
        f_gemm = f.clone().detach().requires_grad_(True)

        out_eager = collide_mrt3d(f_eager, tau=tau)
        out_gemm = collide_mrt_gemm(f_gemm, tau=tau)

        _, ux_eager, uy_eager, uz_eager = macroscopic3d(out_eager)
        _, ux_gemm, uy_gemm, uz_gemm = macroscopic3d(out_gemm)

        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(ux_gemm, ux_eager, rtol=tol, atol=tol)
        torch.testing.assert_close(uy_gemm, uy_eager, rtol=tol, atol=tol)
        torch.testing.assert_close(uz_gemm, uz_eager, rtol=tol, atol=tol)


class TestMRTGEMMGradientConsistency:
    """Test MRT GEMM gradient consistency with eager MRT."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_gradient_consistency(self, dtype):
        """Gradients dL/df must match within tolerance."""
        device = "cpu"
        f = _make_input(device, dtype)
        tau = torch.tensor(0.8, dtype=dtype)

        f_eager = f.clone().detach().requires_grad_(True)
        f_gemm = f.clone().detach().requires_grad_(True)

        out_eager = collide_mrt3d(f_eager, tau=tau)
        out_gemm = collide_mrt_gemm(f_gemm, tau=tau)

        probe = torch.randn_like(f_eager)
        grad_eager = torch.autograd.grad((out_eager * probe).sum(), f_eager, retain_graph=True)[0]
        grad_gemm = torch.autograd.grad((out_gemm * probe).sum(), f_gemm, retain_graph=True)[0]

        tol = 1e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(grad_gemm, grad_eager, rtol=tol, atol=tol)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
