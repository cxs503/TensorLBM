"""Tests for Color-Gradient two-phase LBM validation suite.

Covers C1-C7 acceptance criteria for campaign node p246w2b-n07.
"""

import json

import pytest

from tensorlbm.verification.color_gradient_validation import (
    DamBreakConfig,
    HydrostaticConfig,
    InterfaceThicknessConfig,
    LaplacePressureConfig,
    MassConservationConfig,
    WaveDispersionConfig,
    run_all_validations,
    run_dam_break,
    run_hydrostatic,
    run_interface_thickness,
    run_laplace_pressure,
    run_mass_conservation,
    run_wave_dispersion,
)


@pytest.fixture
def device():
    return "cpu"


class TestMassConservation:
    """C1: |ΔM|/M₀ ≤ 0.1%"""

    def test_mass_drift_within_tolerance(self, device):
        cfg = MassConservationConfig(device=device)
        result = run_mass_conservation(cfg)
        assert result["passed"], f"Mass drift {result['drift_pct']:.4f}% exceeds 0.1%"
        assert result["drift_pct"] <= 0.1


class TestDamBreak:
    """C2: Dam-break wave front vs Martin & Moyce ≤ 10%"""

    def test_front_error_within_tolerance(self, device):
        cfg = DamBreakConfig(device=device)
        result = run_dam_break(cfg)
        assert result["passed"], f"Front error {result['max_front_error_pct']:.2f}% exceeds 10%"
        assert result["max_front_error_pct"] <= 10.0


class TestHydrostatic:
    """C3: Hydrostatic pressure p(z) vs ρg(H-z) ≤ 2%"""

    def test_pressure_gradient_error(self, device):
        cfg = HydrostaticConfig(device=device)
        result = run_hydrostatic(cfg)
        assert result["passed"], (
            f"Pressure gradient error {result['pressure_gradient_error_pct']:.2f}% exceeds 2%"
        )
        assert result["pressure_gradient_error_pct"] <= 2.0


class TestWaveDispersion:
    """C4: Wave dispersion ω²=gk·tanh(kH) ≤ 3%"""

    def test_dispersion_error(self, device):
        cfg = WaveDispersionConfig(device=device)
        result = run_wave_dispersion(cfg)
        assert result["passed"], (
            f"Dispersion error {result['dispersion_error_pct']:.2f}% exceeds 3%"
        )
        assert result["dispersion_error_pct"] <= 3.0


class TestInterfaceThickness:
    """C5: Interface thickness ≤ 5Δx"""

    def test_thickness_within_limit(self, device):
        cfg = InterfaceThicknessConfig(device=device)
        result = run_interface_thickness(cfg)
        assert result["passed"], (
            f"Interface thickness {result['thickness_cells']:.2f}Δx exceeds 5Δx"
        )
        assert result["thickness_cells"] <= 5.0


class TestLaplacePressure:
    """C6: Laplace pressure Δp=σ/R ≤ 5%"""

    def test_laplace_error(self, device):
        cfg = LaplacePressureConfig(device=device)
        result = run_laplace_pressure(cfg)
        assert result["passed"], (
            f"Laplace pressure error {result['pressure_error_pct']:.2f}% exceeds 5%"
        )
        assert result["pressure_error_pct"] <= 5.0


class TestFullValidation:
    """Run all C1-C7 validations."""

    def test_all_criteria(self, tmp_path, device):
        results = run_all_validations(output_root=tmp_path)
        assert results["summary"]["all_passed"], f"Not all criteria passed: {results['summary']}"
        assert results["summary"]["passed_criteria"] == 7
        # Verify JSON was written
        assert (tmp_path / "results.json").exists()
        with open(tmp_path / "results.json") as f:
            saved = json.load(f)
        assert "C1_mass_conservation" in saved
        assert "C7_honesty_gate" in saved
