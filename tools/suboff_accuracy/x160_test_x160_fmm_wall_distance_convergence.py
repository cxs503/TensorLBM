"""Tests for X160 FMM wall-distance field convergence on flat plate.

These tests verify the invariant properties of the FMM implementation:
1. Zero error on flat plate geometry (analytical solution is exact)
2. Convergence with grid refinement
3. Solid cells always have zero distance
4. Distance is non-negative everywhere
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import x160_fmm_wall_distance_convergence as x160  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def results():
    """Load or run the convergence test results."""
    results_file = ROOT / "docs" / "suboff_accuracy" / "X160_fmm_convergence.json"
    if results_file.exists():
        with open(results_file) as f:
            return json.load(f)
    else:
        results, _ = x160.main()
        return results


class TestFlatPlateConvergence:
    """Test FMM wall-distance field on flat plate geometry."""

    def test_max_error_below_threshold(self, results):
        """Max error must be < 1 lattice unit for all grid sizes."""
        for gs in results["grid_sizes"]:
            assert gs["max_error"] < 1.0, (
                f"N={gs['N']}: max_error={gs['max_error']} >= 1.0"
            )

    def test_zero_error_flat_plate(self, results):
        """Flat plate geometry should have zero error (analytical solution is exact)."""
        for gs in results["grid_sizes"]:
            assert gs["max_error"] == 0.0, (
                f"N={gs['N']}: expected zero error, got {gs['max_error']}"
            )

    def test_mean_error_zero(self, results):
        """Mean error should be zero for flat plate."""
        for gs in results["grid_sizes"]:
            assert gs["mean_error"] == 0.0, (
                f"N={gs['N']}: expected zero mean error, got {gs['mean_error']}"
            )

    def test_rms_error_zero(self, results):
        """RMS error should be zero for flat plate."""
        for gs in results["grid_sizes"]:
            assert gs["rms_error"] == 0.0, (
                f"N={gs['N']}: expected zero RMS error, got {gs['rms_error']}"
            )

    def test_no_cells_above_threshold(self, results):
        """No cells should have error > 0.5."""
        for gs in results["grid_sizes"]:
            assert gs["cells_above_0.5"] == 0, (
                f"N={gs['N']}: {gs['cells_above_0.5']} cells with error > 0.5"
            )

    def test_convergence_order_positive(self, results):
        """Convergence order should be positive (error decreases with refinement)."""
        if results.get("convergence_order"):
            for order in results["convergence_order"]["orders"]:
                assert order > 0, f"Negative convergence order: {order}"

    def test_solid_cells_zero_distance(self):
        """Solid cells must have exactly zero distance."""
        for N in [30, 40, 50]:
            mask = x160.make_flat_plate_mask(N, N, N)
            dist = x160.compute_wall_distance_fmm(mask, max_iter=200, dx=1.0)
            assert (dist[mask] == 0.0).all(), f"N={N}: solid cells have non-zero distance"

    def test_distance_non_negative(self):
        """Distance must be non-negative everywhere."""
        for N in [30, 40, 50]:
            mask = x160.make_flat_plate_mask(N, N, N)
            dist = x160.compute_wall_distance_fmm(mask, max_iter=200, dx=1.0)
            assert (dist >= 0.0).all(), f"N={N}: negative distances found"

    def test_distance_matches_analytical(self):
        """FMM distance must match analytical solution exactly."""
        for N in [30, 40, 50]:
            mask = x160.make_flat_plate_mask(N, N, N)
            dist_fmm = x160.compute_wall_distance_fmm(mask, max_iter=200, dx=1.0)
            dist_exact = x160.analytical_flat_plate_distance(N, N, N)
            assert torch.allclose(dist_fmm, dist_exact, atol=1e-6), (
                f"N={N}: FMM distance does not match analytical solution"
            )

    def test_results_file_exists(self):
        """Results file must exist."""
        results_file = ROOT / "docs" / "suboff_accuracy" / "X160_fmm_convergence.json"
        assert results_file.exists(), "Results file not found"

    def test_results_valid_json(self):
        """Results file must be valid JSON."""
        results_file = ROOT / "docs" / "suboff_accuracy" / "X160_fmm_convergence.json"
        with open(results_file) as f:
            data = json.load(f)
        assert "grid_sizes" in data
        assert len(data["grid_sizes"]) > 0
