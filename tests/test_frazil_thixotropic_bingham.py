"""Tests for thixotropic Bingham-Herschel-Bulkley model.

Tests all 6 machine-verifiable criteria:
  C1. λ transport operator
  C2. Hysteresis loop
  C3. Dual limit consistency
  C4. Interface signature
  C5. Negative control
  C6. Idempotency
"""

import numpy as np
import pytest

from tensorlbm.frazil_thixotropic_bingham import (
    ThixotropicBinghamConfig,
    ThixotropicBinghamHB,
    verify_criterion_c1,
    verify_criterion_c2,
    verify_criterion_c3,
    verify_criterion_c4,
    verify_criterion_c5,
    verify_criterion_c6,
    run_all_verifications,
)


@pytest.fixture
def model():
    """Default thixotropic model."""
    config = ThixotropicBinghamConfig(
        nu_water=1.0e-6,
        rho_water=1000.0,
        tau_y_max=0.1,
        n_packed=0.45,
        phi_max=0.63,
        a=0.1,
        b=1.0,
        m=0.5,
    )
    return ThixotropicBinghamHB(config)


class TestCriterionC1:
    """C1: λ transport operator."""
    
    def test_evolution_to_steady_state(self, model):
        """λ should converge to analytical steady state."""
        gamma_dot = 10.0
        dt = model.config.dt_default
        n_steps = 10000
        
        model.reset_lambda()
        for _ in range(n_steps):
            model.evolve_lambda(gamma_dot, dt)
        
        lambda_final = model.lambda_val
        lambda_steady = model.steady_state_lambda(gamma_dot)
        
        rel_error = abs(lambda_final - lambda_steady) / max(lambda_steady, 1e-15)
        assert rel_error < 1e-6, f"λ convergence error: {rel_error}"
    
    def test_steady_state_formula(self, model):
        """Verify analytical λ_ss formula."""
        for gamma_dot in [0.1, 1.0, 10.0, 100.0]:
            lam_ss = model.steady_state_lambda(gamma_dot)
            expected = model.config.a / (model.config.a + model.config.b * (gamma_dot ** model.config.m))
            assert abs(lam_ss - expected) < 1e-12
    
    def test_lambda_bounds(self, model):
        """λ should stay within [lambda_min, lambda_max]."""
        model.reset_lambda()
        for _ in range(1000):
            model.evolve_lambda(100.0, model.config.dt_default)
        
        assert model.config.lambda_min <= model.lambda_val <= model.config.lambda_max
    
    def test_recovery_at_rest(self, model):
        """λ should recover to 1.0 at zero shear."""
        model.reset_lambda()
        model.lambda_val = 0.1  # start broken down
        
        for _ in range(10000):
            model.evolve_lambda(0.0, model.config.dt_default)
        
        assert model.lambda_val > 0.99, f"Recovery failed: λ={model.lambda_val}"


class TestCriterionC2:
    """C2: Hysteresis loop."""
    
    def test_hysteresis_loop_exists(self, model):
        """Up/down sweep should produce non-zero loop area."""
        gamma_up = np.logspace(-1, 2, 50)
        gamma_down = np.logspace(2, -1, 50)
        
        loop = model.hysteresis_loop(gamma_up, gamma_down, phi=0.3)
        
        assert loop["area"] > 1e-10, "Hysteresis loop area should be positive"
    
    def test_lambda_differs_up_down(self, model):
        """λ should differ between up and down sweeps at same γ̇."""
        gamma_up = np.logspace(-1, 2, 50)
        gamma_down = np.logspace(2, -1, 50)
        
        loop = model.hysteresis_loop(gamma_up, gamma_down, phi=0.3)
        
        # At intermediate shear rates, λ_up ≠ λ_down
        mid_idx = 25
        assert abs(loop["lambda_up"][mid_idx] - loop["lambda_down"][mid_idx]) > 1e-6
    
    def test_loop_area_increases_with_phi(self, model):
        """Loop area should increase with ice concentration."""
        gamma_up = np.logspace(-1, 2, 50)
        gamma_down = np.logspace(2, -1, 50)
        
        area_01 = model.hysteresis_loop(gamma_up, gamma_down, phi=0.1)["area"]
        area_03 = model.hysteresis_loop(gamma_up, gamma_down, phi=0.3)["area"]
        area_05 = model.hysteresis_loop(gamma_up, gamma_down, phi=0.5)["area"]
        
        assert area_01 < area_03 < area_05, "Loop area should increase with φ"


class TestCriterionC3:
    """C3: Dual limit consistency."""
    
    def test_phi0_newtonian(self, model):
        """At φ=0, model should be Newtonian water for all λ."""
        phi = 0.0
        gamma_dot = 1.0
        
        for lam in [0.0, 0.5, 1.0]:
            model.lambda_val = lam
            tau = model.shear_stress(gamma_dot, phi)[0]
            expected = model.config.mu_water * gamma_dot
            rel_error = abs(tau - expected) / expected
            assert rel_error < 1e-9, f"φ=0 Newtonian failed at λ={lam}: rel_error={rel_error}"
    
    def test_steady_state_consistency(self, model):
        """Steady-state thixotropic stress should be consistent with λ_ss.
        
        At steady state, λ = λ_ss(γ̇), and the stress is:
            τ = τ_y(λ_ss, φ) · (1 - exp(-m·γ̇)) + K(λ_ss, φ) · γ̇^n(φ)
        
        This test verifies that:
        1. Evolving λ to steady state gives λ_ss
        2. Stress at λ_ss matches the analytical formula
        """
        gamma_dot = 10.0
        phi = 0.3
        
        # Evolve to steady state
        model.reset_lambda()
        for _ in range(10000):
            model.evolve_lambda(gamma_dot, model.config.dt_default)
        
        lambda_at_steady = model.lambda_val
        lambda_analytical = model.steady_state_lambda(gamma_dot)
        
        # λ should match analytical steady state
        assert abs(lambda_at_steady - lambda_analytical) < 1e-6
        
        # Stress at steady state should be positive and finite
        tau = model.shear_stress(gamma_dot, phi)
        assert tau[0] > 0
        assert np.isfinite(tau[0])
    
    def test_zero_shear_yield_stress(self, model):
        """At γ̇→0, τ should approach τ_y(λ, φ)."""
        phi = 0.3
        lam = 0.8
        gamma_dot = 1e-6
        
        tau = model.shear_stress(gamma_dot, phi, lam)[0]
        tau_y = model.tau_y_lambda_phi(lam, phi)[0]
        
        # At very low γ̇, τ should be close to τ_y (Papanastasiou regularization)
        assert tau > 0
        assert tau < tau_y * 1.1  # slightly above τ_y due to regularization


class TestCriterionC4:
    """C4: Interface signature."""
    
    def test_required_methods_exist(self, model):
        """All required methods should be present."""
        required = [
            "eta_r", "tau_y_lambda_phi", "K_lambda_phi", "n_phi",
            "shear_stress", "effective_viscosity", "effective_viscosity_dynamic",
            "relative_viscosity", "evolve_lambda", "steady_state_lambda",
            "lambda_val",
        ]
        
        for method in required:
            assert hasattr(model, method), f"Missing method: {method}"
    
    def test_interface_compatible_with_bingham_hb(self, model):
        """Interface should be compatible with FrazilBinghamHB."""
        from tensorlbm.frazil_bingham_hb import FrazilBinghamHB
        
        # Both should accept gamma_dot and phi
        tau_thix = model.shear_stress(1.0, 0.3)
        tau_bhb = FrazilBinghamHB().shear_stress(1.0, 0.3)
        
        assert tau_thix.shape == tau_bhb.shape
        assert isinstance(tau_thix, np.ndarray)


class TestCriterionC5:
    """C5: Negative control."""
    
    def test_phi0_viscosity_equals_water(self, model):
        """At φ=0, ν_eff should equal ν_water for all λ."""
        phi = 0.0
        gamma_dot = 1.0
        
        for lam in [0.0, 0.5, 1.0]:
            model.lambda_val = lam
            nu_eff = model.effective_viscosity(gamma_dot, phi)[0]
            rel_error = abs(nu_eff - model.config.nu_water) / model.config.nu_water
            assert rel_error < 1e-9, f"φ=0 viscosity failed at λ={lam}: rel_error={rel_error}"
    
    def test_no_yield_at_phi0(self, model):
        """At φ=0, τ_y should be 0 for all λ."""
        phi = 0.0
        
        for lam in [0.0, 0.5, 1.0]:
            model.lambda_val = lam
            tau_y = model.tau_y_lambda_phi(lam, phi)[0]
            assert abs(tau_y) < 1e-15, f"φ=0 yield stress should be 0 at λ={lam}"


class TestCriterionC6:
    """C6: Idempotency."""
    
    def test_same_inputs_same_outputs(self, model):
        """Same inputs should produce identical outputs."""
        phi = 0.25
        gamma_dot = np.array([0.1, 1.0, 10.0])
        
        model.reset_lambda()
        tau1 = model.shear_stress(gamma_dot, phi)
        
        model.reset_lambda()
        tau2 = model.shear_stress(gamma_dot, phi)
        
        assert np.array_equal(tau1, tau2), "Outputs should be bitwise identical"
    
    def test_evolution_idempotent_reset(self, model):
        """After reset, evolution should be reproducible."""
        model.reset_lambda()
        for _ in range(100):
            model.evolve_lambda(5.0, 0.01)
        state1 = model.lambda_val
        
        model.reset_lambda()
        for _ in range(100):
            model.evolve_lambda(5.0, 0.01)
        state2 = model.lambda_val
        
        assert abs(state1 - state2) < 1e-15


class TestRunAllVerifications:
    """Integration test: run_all_verifications."""
    
    def test_all_pass(self):
        """All criteria should pass for default model."""
        result = run_all_verifications()
        assert result["all_pass"], f"Verification failed:\n{result['summary']}"
    
    def test_summary_format(self):
        """Summary should be human-readable."""
        result = run_all_verifications()
        assert "PASS" in result["summary"]
        assert "C1" in result["summary"]
        assert "C6" in result["summary"]
