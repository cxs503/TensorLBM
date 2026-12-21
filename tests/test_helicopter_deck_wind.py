"""Tests for helicopter deck wind environment module (IN99-N06).

Validates:
* SFS2 geometry generation
* Cube benchmark evaluation
* Deck wind statistics extraction
* CAP 437 safety grading
* Grid convergence assessment
"""

import numpy as np
import pytest

from tensorlbm.helicopter_deck_wind import (
    SFS2Superstructure,
    sfs2_geometry,
    CubeBenchmark,
    DeckWindStatistics,
    CAP437Grading,
    extract_deck_statistics,
    grade_deck_location,
    safety_margin_matrix,
    assess_grid_convergence,
)


class TestSFS2Geometry:
    """Test SFS2 simplified frigate superstructure geometry."""

    def test_sfs2_full_scale(self):
        """Test full-scale SFS2 geometry."""
        sfs2 = sfs2_geometry(scale=1.0)
        assert isinstance(sfs2, SFS2Superstructure)
        assert len(sfs2.boxes) > 0
        assert sfs2.height > 0
        assert sfs2.breadth > 0

    def test_sfs2_model_scale(self):
        """Test model-scale SFS2 geometry (1:16)."""
        sfs2_full = sfs2_geometry(scale=1.0)
        sfs2_model = sfs2_geometry(scale=1.0/16.0)
        
        # Model scale should be 1/16 of full scale
        assert abs(sfs2_model.height - sfs2_full.height / 16.0) < 1e-6
        assert abs(sfs2_model.breadth - sfs2_full.breadth / 16.0) < 1e-6

    def test_sfs2_deck_location(self):
        """Test helicopter deck location is defined."""
        sfs2 = sfs2_geometry(scale=1.0)
        assert len(sfs2.deck_location) == 4
        x0, x1, y0, y1 = sfs2.deck_location
        assert x1 > x0
        assert y1 > y0

    def test_sfs2_to_dict(self):
        """Test geometry serialization."""
        sfs2 = sfs2_geometry(scale=1.0)
        d = sfs2.to_dict()
        assert "boxes" in d
        assert "deck_location" in d
        assert "extent_m" in d


class TestCubeBenchmark:
    """Test cube benchmark verification."""

    def test_cube_benchmark_creation(self):
        """Test cube benchmark initialization."""
        cube = CubeBenchmark(
            side_length_m=1.0,
            reynolds_number=20000.0,
            u_infinity_ms=15.0,
        )
        assert cube.side_length_m == 1.0
        assert cube.reynolds_number == 20000.0
        assert cube.cd_reference == 1.05

    def test_cube_benchmark_evaluate_pass(self):
        """Test cube benchmark evaluation with passing values."""
        cube = CubeBenchmark(
            side_length_m=1.0,
            reynolds_number=20000.0,
            u_infinity_ms=15.0,
        )
        result = cube.evaluate(
            cd_measured=1.03,  # within 10% of 1.05
            sep_bubble_measured=1.70,  # within 10% of 1.75
            reattach_measured=2.70,  # within 10% of 2.75
        )
        assert result["overall_pass"]
        assert result["cd_pass"]
        assert result["separation_bubble_pass"]
        assert result["reattachment_point_pass"]

    def test_cube_benchmark_evaluate_fail(self):
        """Test cube benchmark evaluation with failing values."""
        cube = CubeBenchmark(
            side_length_m=1.0,
            reynolds_number=20000.0,
            u_infinity_ms=15.0,
        )
        result = cube.evaluate(
            cd_measured=1.50,  # >10% error
            sep_bubble_measured=1.70,
            reattach_measured=2.70,
        )
        assert not result["overall_pass"]
        assert not result["cd_pass"]


class TestDeckWindStatistics:
    """Test deck wind statistics extraction."""

    def test_extract_statistics(self):
        """Test wind statistics extraction from synthetic field."""
        nx, ny = 10, 8
        x_coords = np.linspace(0, 6, nx)
        y_coords = np.linspace(-1.5, 1.5, ny)
        u_field = np.random.uniform(10, 20, (ny, nx))
        u_rms_field = 0.1 * u_field

        stats = extract_deck_statistics(
            u_field=u_field,
            x_coords=x_coords,
            y_coords=y_coords,
            wind_heading_deg=0.0,
            u_rms_field=u_rms_field,
        )

        assert isinstance(stats, DeckWindStatistics)
        assert stats.grid_shape == (ny, nx)
        assert stats.max_wind_speed() > 0
        assert stats.max_turbulence_intensity() > 0

    def test_extract_statistics_default_rms(self):
        """Test wind statistics with default RMS estimation."""
        nx, ny = 10, 8
        x_coords = np.linspace(0, 6, nx)
        y_coords = np.linspace(-1.5, 1.5, ny)
        u_field = np.ones((ny, nx)) * 15.0

        stats = extract_deck_statistics(
            u_field=u_field,
            x_coords=x_coords,
            y_coords=y_coords,
            wind_heading_deg=0.0,
            u_rms_field=None,  # Should estimate as 10% of mean
        )

        # TI should be approximately 10%
        assert abs(stats.mean_turbulence_intensity() - 10.0) < 1.0


class TestCAP437Grading:
    """Test CAP 437 safety grading."""

    def test_grade_deck_location_green(self):
        """Test Zone 1 (Green) grading."""
        zone = grade_deck_location(u_mean_ms=12.0, ti_percent=8.0)
        assert zone == 1

    def test_grade_deck_location_yellow(self):
        """Test Zone 2 (Yellow) grading."""
        zone = grade_deck_location(u_mean_ms=17.0, ti_percent=12.0)
        assert zone == 2

    def test_grade_deck_location_red(self):
        """Test Zone 3 (Red) grading."""
        zone = grade_deck_location(u_mean_ms=22.0, ti_percent=18.0)
        assert zone == 3

    def test_safety_margin_matrix(self):
        """Test safety margin matrix generation."""
        nx, ny = 10, 8
        x_coords = np.linspace(0, 6, nx)
        y_coords = np.linspace(-1.5, 1.5, ny)
        
        # Create synthetic field with mixed zones
        u_field = np.ones((ny, nx)) * 15.0
        u_field[0:3, :] = 22.0  # Red zone
        u_field[3:6, :] = 17.0  # Yellow zone
        u_field[6:8, :] = 12.0  # Green zone
        
        u_rms_field = 0.1 * u_field

        stats = extract_deck_statistics(
            u_field=u_field,
            x_coords=x_coords,
            y_coords=y_coords,
            wind_heading_deg=0.0,
            u_rms_field=u_rms_field,
        )

        grading = safety_margin_matrix(stats)

        assert isinstance(grading, CAP437Grading)
        assert grading.zone_matrix.shape == (ny, nx)
        assert 1 in grading.zone_counts or 2 in grading.zone_counts or 3 in grading.zone_counts

    def test_safety_margin_matrix_fail_closed(self):
        """Test fail-closed policy for invalid data."""
        nx, ny = 5, 5
        x_coords = np.linspace(0, 6, nx)
        y_coords = np.linspace(-1.5, 1.5, ny)
        
        u_field = np.ones((ny, nx)) * 15.0
        u_field[0, 0] = np.nan  # Invalid data
        
        u_rms_field = 0.1 * u_field

        stats = extract_deck_statistics(
            u_field=u_field,
            x_coords=x_coords,
            y_coords=y_coords,
            wind_heading_deg=0.0,
            u_rms_field=u_rms_field,
        )

        grading = safety_margin_matrix(stats, fail_closed=True)

        # Invalid point should be Zone 3 (Red) due to fail-closed
        assert grading.zone_matrix[0, 0] == 3


class TestGridConvergence:
    """Test grid convergence assessment."""

    def test_assess_grid_convergence(self):
        """Test GCI grid convergence assessment."""
        # Synthetic convergence study
        values = [1.10, 1.06, 1.05]  # coarse, medium, fine
        grid_spacings = [0.20, 0.10, 0.05]  # dx

        result = assess_grid_convergence(values, grid_spacings)

        assert "p_observed" in result
        assert "gci_fine_percent" in result
        assert "convergence_achieved" in result
        assert result["gci_fine_percent"] >= 0

    def test_assess_grid_convergence_insufficient(self):
        """Test GCI with insufficient grid levels."""
        with pytest.raises(ValueError, match="exactly three grid levels"):
            assess_grid_convergence([1.0, 1.1], [0.1, 0.05])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# P147-W2-N06: real TI statistics, fail-closed baselines, pointwise matrix
# ---------------------------------------------------------------------------

from tensorlbm.helicopter_deck_wind import (  # noqa: E402
    turbulence_intensity_from_series,
    ShipTypeBaseline,
    fail_closed_grade,
    pointwise_margin_matrix,
    CAP437_LIMITS,
)


class TestTurbulenceIntensityFromSeries:
    """Real TI computation from a time series (no placeholder)."""

    def test_constant_series_zero_ti(self):
        """A constant field has zero fluctuation -> TI = 0."""
        u = np.tile(15.0, (50, 4, 4))
        out = turbulence_intensity_from_series(u)
        assert np.allclose(out["u_mean"], 15.0)
        assert np.allclose(out["u_rms"], 0.0)
        assert np.allclose(out["ti_percent"], 0.0)
        assert out["n_samples"] == 50

    def test_known_amplitude(self):
        """A sinusoid of amplitude A has RMS = A/sqrt(2) over a period."""
        t = np.linspace(0.0, 4.0 * np.pi, 2000)
        A = 1.5
        u = 10.0 + A * np.sin(t)[:, None]      # (n_t, 1)
        out = turbulence_intensity_from_series(u)
        rms_expected = A / np.sqrt(2.0)
        assert abs(out["u_rms"][0] - rms_expected) < 0.05
        ti_expected = 100.0 * rms_expected / 10.0
        assert abs(out["ti_percent"][0] - ti_expected) < 0.5

    def test_requires_time_axis(self):
        with pytest.raises(ValueError):
            turbulence_intensity_from_series(np.ones(4))

    def test_explicit_mean(self):
        u = np.array([[10.0], [12.0], [10.0], [12.0]])
        out = turbulence_intensity_from_series(u, u_mean=np.array([11.0]))
        # fluctuation about 11: +/-1 -> rms = 1
        assert abs(out["u_rms"][0] - 1.0) < 1e-12
        assert abs(out["ti_percent"][0] - 100.0 / 11.0) < 1e-9


class TestShipTypeBaselineAndFailClosed:
    """C3 — fail-closed grading for ship types without baseline data."""

    def test_no_baseline_object_forces_red(self):
        b = ShipTypeBaseline(ship_type="X", has_baseline=False)
        zone, reason = fail_closed_grade(b, u_mean_ms=5.0, ti_percent=3.0)
        assert zone == 3
        assert reason == "no_baseline_fail_closed"

    def test_none_baseline_forces_red(self):
        zone, reason = fail_closed_grade(None, u_mean_ms=5.0, ti_percent=3.0)
        assert zone == 3
        assert reason == "no_baseline_fail_closed"

    def test_with_baseline_grades_normally(self):
        b = ShipTypeBaseline(ship_type="SFS2", has_baseline=True)
        zone, reason = fail_closed_grade(b, u_mean_ms=12.0, ti_percent=8.0)
        assert zone == 1
        assert reason == "graded"

    def test_invalid_data_fail_closed(self):
        b = ShipTypeBaseline(ship_type="SFS2", has_baseline=True)
        zone, reason = fail_closed_grade(b, u_mean_ms=float("nan"),
                                        ti_percent=8.0)
        assert zone == 3
        assert reason == "invalid_data_fail_closed"

    def test_baseline_to_dict(self):
        b = ShipTypeBaseline(ship_type="SFS2", has_baseline=True,
                             source="wind-tunnel", ti_reference_percent=10.0)
        d = b.to_dict()
        assert d["ship_type"] == "SFS2"
        assert d["has_baseline"] is True
        assert d["ti_reference_percent"] == 10.0


class TestPointwiseMarginMatrix:
    """C2 — point-by-point CAP 437 margin matrix."""

    def _stats(self, u, ti, nx, ny):
        x = np.linspace(0.0, 6.0, nx)
        y = np.linspace(-1.5, 1.5, ny)
        return extract_deck_statistics(
            u_field=u, x_coords=x, y_coords=y, wind_heading_deg=0.0,
            u_rms_field=ti / 100.0 * np.maximum(u, 1e-6))

    def test_every_point_emitted(self):
        ny, nx = 4, 6
        u = np.ones((ny, nx)) * 12.0
        ti = np.ones((ny, nx)) * 8.0
        stats = self._stats(u, ti, nx, ny)
        m = pointwise_margin_matrix(stats, fail_closed=True,
                                    baseline=ShipTypeBaseline("S", True))
        assert m["n_points"] == ny * nx
        assert len(m["points"]) == ny * nx
        for p in m["points"]:
            assert set(p) >= {"x_m", "y_m", "u_mean_ms", "ti_percent",
                              "zone", "reason"}
        assert m["zone_counts"][1] == ny * nx

    def test_no_baseline_all_red(self):
        ny, nx = 3, 4
        u = np.ones((ny, nx)) * 12.0
        ti = np.ones((ny, nx)) * 8.0
        stats = self._stats(u, ti, nx, ny)
        m = pointwise_margin_matrix(
            stats, fail_closed=True,
            baseline=ShipTypeBaseline("X", has_baseline=False))
        assert np.all(m["zone_matrix"] == 3)
        assert all(p["reason"] == "no_baseline_fail_closed"
                   for p in m["points"])

    def test_invalid_point_fail_closed(self):
        ny, nx = 2, 2
        u = np.ones((ny, nx)) * 12.0
        ti = np.ones((ny, nx)) * 8.0
        u[0, 0] = float("nan")
        stats = self._stats(u, ti, nx, ny)
        m = pointwise_margin_matrix(stats, fail_closed=True,
                                    baseline=ShipTypeBaseline("S", True))
        assert m["zone_matrix"][0, 0] == 3
        assert m["points"][0]["reason"] == "invalid_data_fail_closed"

    def test_shape_mismatch_raises(self):
        ny, nx = 2, 3
        u = np.ones((ny, nx)) * 12.0
        ti = np.ones((ny, nx + 1)) * 8.0
        x = np.linspace(0, 6, nx)
        y = np.linspace(-1.5, 1.5, ny)
        # construct the stats object directly with a genuine shape mismatch
        stats = DeckWindStatistics(
            x_coords_m=x, y_coords_m=y, u_mean_ms=u,
            u_rms_ms=0.08 * u, ti_percent=ti, wind_heading_deg=0.0)
        with pytest.raises(ValueError):
            pointwise_margin_matrix(stats)


class TestCAP437Limits:
    def test_limits_monotone(self):
        assert CAP437_LIMITS[1]["u_max_ms"] < CAP437_LIMITS[2]["u_max_ms"]
        assert (CAP437_LIMITS[1]["ti_max_percent"]
                < CAP437_LIMITS[2]["ti_max_percent"])
