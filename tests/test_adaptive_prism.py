"""Tests for adaptive prism-layer generator — adaptive_prism.py."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.adaptive_prism import (
    generate_adaptive_prism,
    prism_velocity_from_yplus,
)


class TestGenerateAdaptivePrism:
    """Tests for generate_adaptive_prism function."""

    def _make_cylinder_mask(
        self, nx: int = 20, ny: int = 10, nz: int = 4, D: float = 6.0
    ) -> torch.Tensor:
        """Create a simple cylinder solid mask."""
        solid = torch.zeros(nz, ny, nx, dtype=torch.bool)
        cy, cz = ny / 2, nz / 2
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if (j - cy) ** 2 + (k - cz) ** 2 < (D / 2) ** 2:
                        solid[k, j, i] = True
        return solid

    def test_basic_output_shape(self) -> None:
        """Test that the output dict has the expected keys and shapes."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)

        assert "layer_centres" in prism
        assert "layer_heights" in prism
        assert "layer_y_plus" in prism
        assert "n_surface" in prism
        assert "surface_centres" in prism
        assert "surface_normals" in prism
        assert "surface_indices" in prism
        assert "adaptive" in prism

        assert prism["layer_centres"].shape == (5, prism["n_surface"], 3)
        assert prism["layer_heights"].shape == (5, prism["n_surface"])
        assert prism["layer_y_plus"].shape == (5, prism["n_surface"])
        assert prism["surface_centres"].shape == (prism["n_surface"], 3)
        assert prism["surface_normals"].shape == (prism["n_surface"], 3)

    def test_y_plus_monotonicity(self) -> None:
        """Test that y+ values increase monotonically with layer index."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5, y_plus_first=1.0, growth=1.2)

        # y+ should increase with layer index
        for i in range(prism["n_surface"]):
            yp_values = prism["layer_y_plus"][:, i].tolist()
            for k in range(len(yp_values) - 1):
                assert yp_values[k + 1] >= yp_values[k], (
                    f"y+ not monotonic at surface cell {i}, layer {k}"
                )

    def test_normal_vector_normalization(self) -> None:
        """Test that surface normal vectors are normalized."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)

        normals = prism["surface_normals"]
        norms = normals.norm(dim=1)
        # Normals should be close to unit length
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), "Normals not normalized"

    def test_u_tau_zero_protection(self) -> None:
        """Test that u_tau=0 is handled gracefully (no division by zero)."""
        solid = self._make_cylinder_mask()
        u_tau = torch.zeros_like(solid.float())
        nu = 0.001
        # Should not raise an exception
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)
        assert prism["n_surface"] > 0
        # Heights should be finite
        assert torch.isfinite(prism["layer_heights"]).all()

    def test_layer_count_limit(self) -> None:
        """Test that the number of layers is respected."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        n_layers = 3
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=n_layers)

        assert prism["layer_centres"].shape[0] == n_layers
        assert prism["layer_heights"].shape[0] == n_layers
        assert prism["layer_y_plus"].shape[0] == n_layers

    def test_heights_positive(self) -> None:
        """Test that layer heights are positive."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)

        assert (prism["layer_heights"] > 0).all(), "Some layer heights are non-positive"

    def test_surface_indices_valid(self) -> None:
        """Test that surface indices are within bounds."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)

        idx = prism["surface_indices"]
        nz, ny, nx = solid.shape
        assert (idx[:, 0] >= 0).all() and (idx[:, 0] < nz).all()
        assert (idx[:, 1] >= 0).all() and (idx[:, 1] < ny).all()
        assert (idx[:, 2] >= 0).all() and (idx[:, 2] < nx).all()

    def test_adaptive_flag(self) -> None:
        """Test that the adaptive flag is True."""
        solid = self._make_cylinder_mask()
        u_tau = torch.full_like(solid.float(), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=5)

        assert prism["adaptive"] is True


class TestPrismVelocityFromYplus:
    """Tests for prism_velocity_from_yplus function."""

    def test_basic_output_shape(self) -> None:
        """Test that the output tensor has the expected shape."""
        solid = torch.zeros(4, 8, 16, dtype=torch.bool)
        solid[1:3, 2:6, 4:12] = True
        u_tau = torch.full((4, 8, 16), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=3)

        u_prism = prism_velocity_from_yplus(
            prism, u_tau, nu, n_layers=3, N_surface=prism["n_surface"]
        )

        assert u_prism.shape == (3, prism["n_surface"], 2)

    def test_velocity_non_negative(self) -> None:
        """Test that tangential velocities are non-negative."""
        solid = torch.zeros(4, 8, 16, dtype=torch.bool)
        solid[1:3, 2:6, 4:12] = True
        u_tau = torch.full((4, 8, 16), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=3)

        u_prism = prism_velocity_from_yplus(
            prism, u_tau, nu, n_layers=3, N_surface=prism["n_surface"]
        )

        assert (u_prism[:, :, 0] >= 0).all(), "Tangential velocities should be non-negative"

    def test_normal_velocity_zero(self) -> None:
        """Test that wall-normal velocities are zero."""
        solid = torch.zeros(4, 8, 16, dtype=torch.bool)
        solid[1:3, 2:6, 4:12] = True
        u_tau = torch.full((4, 8, 16), 0.01)
        nu = 0.001
        prism = generate_adaptive_prism(solid, u_tau, nu, n_layers=3)

        u_prism = prism_velocity_from_yplus(
            prism, u_tau, nu, n_layers=3, N_surface=prism["n_surface"]
        )

        assert (u_prism[:, :, 1] == 0).all(), "Wall-normal velocities should be zero"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
