#!/usr/bin/env python3
"""
Tests for LBM-MCMP-POISEUILLE-M5 hard_qw36 analysis.

Tests:
1. Analytical solution derivation (sharp-interface)
2. Wall calibration (H=31 vs H=32)
3. Baseline reproduction (Q_mix ≈ 0.2703)
4. Coupling strategy comparison
"""

import os
import sys

import pytest

# Setup paths
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)


class TestAnalyticalSolution:
    """Test sharp-interface analytical solution."""

    def test_sharp_H32_mixture(self):
        """Sharp-interface H=32 with mixture viscosities."""
        G_x = 5e-5
        tau_lower = 1.0
        tau_upper = 3.0
        rho_heavy = 0.7
        rho_light = 0.3

        nu1 = (1.0 / 3.0) * (tau_lower - 0.5)  # 1/6
        nu2 = (1.0 / 3.0) * (tau_upper - 0.5)  # 5/6
        nu_L_mix = rho_heavy * nu1 + rho_light * nu2  # 11/30
        nu_U_mix = rho_light * nu1 + rho_heavy * nu2  # 19/30

        H, h = 32.0, 16.0
        a_low = -G_x / (2.0 * nu_L_mix)
        a_up = -G_x / (2.0 * nu_U_mix)
        k = nu_U_mix / nu_L_mix
        b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
        b_low = k * b_up
        c_up = -a_up * H**2 - b_up * H

        Q_L = a_low * h**3 / 3.0 + b_low * h**2 / 2.0
        Q_U = a_up * (H**3 - h**3) / 3.0 + b_up * (H**2 - h**2) / 2.0 + c_up * (H - h)
        Q_total = Q_L + Q_U
        u_ifc = a_low * h**2 + b_low * h

        # Stress continuity check
        du_low = 2.0 * a_low * h + b_low
        du_up = 2.0 * a_up * h + b_up
        s_low = nu_L_mix * du_low
        s_up = nu_U_mix * du_up
        stress_jump = abs(s_low - s_up) / max(abs(s_low), abs(s_up), 1e-300)

        assert abs(Q_total - 0.278293) < 1e-5, f"Q_total={Q_total}"
        assert abs(u_ifc - 0.012800) < 1e-5, f"u_ifc={u_ifc}"
        assert stress_jump < 1e-10, f"stress_jump={stress_jump}"

    def test_sharp_H31_mixture(self):
        """Sharp-interface H=31 with mixture viscosities (verified reference)."""
        G_x = 5e-5
        tau_lower = 1.0
        tau_upper = 3.0
        rho_heavy = 0.7
        rho_light = 0.3

        nu1 = (1.0 / 3.0) * (tau_lower - 0.5)
        nu2 = (1.0 / 3.0) * (tau_upper - 0.5)
        nu_L_mix = rho_heavy * nu1 + rho_light * nu2
        nu_U_mix = rho_light * nu1 + rho_heavy * nu2

        H, h = 31.0, 15.5
        a_low = -G_x / (2.0 * nu_L_mix)
        a_up = -G_x / (2.0 * nu_U_mix)
        k = nu_U_mix / nu_L_mix
        b_up = (a_up * (h**2 - H**2) - a_low * h**2) / (H - h + k * h)
        b_low = k * b_up
        c_up = -a_up * H**2 - b_up * H

        Q_L = a_low * h**3 / 3.0 + b_low * h**2 / 2.0
        Q_U = a_up * (H**3 - h**3) / 3.0 + b_up * (H**2 - h**2) / 2.0 + c_up * (H - h)
        Q_total = Q_L + Q_U
        u_ifc = a_low * h**2 + b_low * h

        assert abs(Q_total - 0.253010) < 1e-5, f"Q_total={Q_total}"
        assert abs(u_ifc - 0.012012) < 1e-5, f"u_ifc={u_ifc}"


class TestWallCalibration:
    """Test wall convention calibration."""

    def test_wall_calibration_halfway(self):
        """H=31 (halfway) should have <1% error for single-phase."""
        from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

        rec = run_case(
            ny=33,
            nx=4,
            half=16,
            tau_lower=1.0,
            tau_upper=3.0,
            G_x=5e-5,
            steps=15000,
            G_12=0.0,
            u_eq="self",
            force_scheme="guo",
            rho_heavy=0.7,
            rho_light=0.3,
            interface_width=3.0,
            mode="walls",
        )

        assert rec["steady"], "Single-phase should be steady"
        assert rec["finite"], "Single-phase should be finite"

        wall_cal = rec["wall_calibration"]
        h31 = wall_cal["H_ny_minus_2"]
        h32 = wall_cal["H_ny_minus_1"]

        # H=31 should have <1% error
        assert abs(h31["Q_error_rel"]) < 0.01, f"H=31 Q_error={h31['Q_error_rel'] * 100:.2f}%"
        # H=32 should have >5% error
        assert abs(h32["Q_error_rel"]) > 0.05, f"H=32 Q_error={h32['Q_error_rel'] * 100:.2f}%"


class TestBaselineReproduction:
    """Test baseline reproduction."""

    def test_baseline_q_mix(self):
        """Baseline Q_mix should be ≈ 0.2703."""
        from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

        rec = run_case(
            ny=33,
            nx=4,
            half=16,
            tau_lower=1.0,
            tau_upper=3.0,
            G_x=5e-5,
            steps=30000,
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="guo",
            rho_heavy=0.7,
            rho_light=0.3,
            interface_width=3.0,
            mode="two_phase",
        )

        assert rec["steady"], "Two-phase should be steady"
        assert rec["finite"], "Two-phase should be finite"
        assert rec["stratified"], "Should be stratified"

        # Q_mix should be ≈ 0.2703
        assert 0.265 < rec["Q_mix"] < 0.275, f"Q_mix={rec['Q_mix']}"

    def test_baseline_vs_verified_ref(self):
        """Baseline should have +6.84% error vs verified reference."""
        from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (
            layer_viscosities,
            layered_poiseuille,
        )
        from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

        rec = run_case(
            ny=33,
            nx=4,
            half=16,
            tau_lower=1.0,
            tau_upper=3.0,
            G_x=5e-5,
            steps=30000,
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="guo",
            rho_heavy=0.7,
            rho_light=0.3,
            interface_width=3.0,
            mode="two_phase",
        )

        # Compute verified reference
        nu_l_m, nu_u_m = layer_viscosities(1.0, 3.0, 0.7, 0.3, "mixture")
        ref = layered_poiseuille(33, 15.5, 5e-5, nu_l_m, nu_u_m, H=31.0)

        relerr_Q = (rec["Q_mix"] - ref["Q_total"]) / ref["Q_total"]

        # Should be ≈ +6.84%
        assert 0.06 < relerr_Q < 0.08, f"relerr_Q={relerr_Q * 100:.2f}%"


class TestCouplingStrategies:
    """Test different coupling strategies."""

    def test_viscous_vs_mixture(self):
        """'viscous' should give higher Q than 'mixture'."""
        from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

        rec_viscous = run_case(
            ny=33,
            nx=4,
            half=16,
            tau_lower=1.0,
            tau_upper=3.0,
            G_x=5e-5,
            steps=15000,
            G_12=-2.5,
            u_eq="viscous",
            force_scheme="guo",
            rho_heavy=0.7,
            rho_light=0.3,
            interface_width=3.0,
            mode="two_phase",
        )

        rec_mixture = run_case(
            ny=33,
            nx=4,
            half=16,
            tau_lower=1.0,
            tau_upper=3.0,
            G_x=5e-5,
            steps=15000,
            G_12=-2.5,
            u_eq="mixture",
            force_scheme="guo",
            rho_heavy=0.7,
            rho_light=0.3,
            interface_width=3.0,
            mode="two_phase",
        )

        assert rec_viscous["Q_mix"] > rec_mixture["Q_mix"], (
            f"viscous Q={rec_viscous['Q_mix']} should be > mixture Q={rec_mixture['Q_mix']}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
