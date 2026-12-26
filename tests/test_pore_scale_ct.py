"""
Tests for CT Voxel Pore-Scale Simulation.

Validates permeability calculation against analytical solutions and ensures
the CT-like geometry runs without error.
"""

import sys
from pathlib import Path

import pytest
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensorlbm.pore_scale_flow import (
    PoreFlowConfig3D,
    analytical_tube_permeability,
    compute_permeability,
    compute_porosity,
    make_cylindrical_tube_3d,
    run_pore_flow_3d,
)


class TestPoreScaleCT:
    """Test suite for CT voxel pore-scale simulation."""

    @pytest.fixture
    def device(self):
        return "cpu"

    def test_cylindrical_tube_permeability(self, device):
        """Validate permeability of cylindrical tube against analytical solution."""
        resolution = 16  # Reduced resolution for faster testing
        radius = resolution / 4.0

        solid = make_cylindrical_tube_3d(resolution, resolution, resolution, radius, device=device)
        config = PoreFlowConfig3D(
            nz=resolution,
            ny=resolution,
            nx=resolution,
            geometry="tube",
            radius=radius,
            n_steps=1000,
            seed=42,
            device=device,
        )

        result = run_pore_flow_3d(config)
        k_numerical = result["permeability"]
        k_analytical = analytical_tube_permeability(radius)

        # Check that permeability is positive
        assert k_numerical > 0, "Permeability should be positive"

        # Check relative error (allowing for discretization error)
        relative_error = abs(k_numerical - k_analytical) / k_analytical
        assert relative_error < 0.20, f"Relative error {relative_error:.4f} exceeds 20% threshold"

        # Check porosity is reasonable
        porosity = compute_porosity(solid)
        assert 0.0 < porosity < 1.0, "Porosity should be between 0 and 1"

        # Check mass conservation
        assert result["mass_drift"] < 1e-3, f"Mass drift {result['mass_drift']:.2e} is too large"

    def test_ct_like_geometry_runs(self, device):
        """Ensure CT-like geometry runs without error."""
        resolution = 16  # Reduced resolution for faster testing

        config = PoreFlowConfig3D(
            nz=resolution,
            ny=resolution,
            nx=resolution,
            geometry="ct_like",
            base_porosity=0.25,
            heterogeneity=0.1,
            n_steps=500,
            seed=42,
            device=device,
        )

        # Should not raise an exception
        result = run_pore_flow_3d(config)

        # Check that results are valid
        assert result["permeability"] > 0, "Permeability should be positive"
        assert 0.0 < result["porosity"] < 1.0, "Porosity should be between 0 and 1"
        assert result["mass_drift"] < 1e-3, f"Mass drift {result['mass_drift']:.2e} is too large"

    def test_permeability_formula(self):
        """Test the permeability calculation formula."""
        U_avg = 1e-4
        mu = 1e-5
        F = 1e-5

        k = compute_permeability(U_avg, mu, F)
        expected = mu * U_avg / F

        assert abs(k - expected) < 1e-15, f"Permeability formula error: {k} vs {expected}"

    def test_porosity_calculation(self, device):
        """Test porosity calculation."""
        resolution = 10

        # Create a simple solid block
        solid = torch.ones((resolution, resolution, resolution), dtype=torch.bool, device=device)
        # Make half of it fluid
        solid[: resolution // 2, :, :] = False

        porosity = compute_porosity(solid)
        expected = 0.5

        assert abs(porosity - expected) < 0.01, f"Porosity error: {porosity} vs {expected}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
