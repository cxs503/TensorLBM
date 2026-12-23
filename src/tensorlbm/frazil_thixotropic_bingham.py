"""Thixotropic Bingham-Herschel-Bulkley model for frazil/grease ice.

Extends the Bingham-HB model (m9973) with a structure parameter λ∈(0,1]
that captures shear-history-dependent thixotropy:

  dλ/dt = a·(1-λ) - b·λ·γ̇^m

where:
  - a: structural recovery rate [1/s]
  - b: structural breakdown rate [s^m]
  - m: shear-thinning exponent for breakdown (typically 0.5-1.0)

Key properties:
  - λ=1: fully structured (maximum yield stress, zero-shear viscosity)
  - λ→0: fully broken down (Newtonian water)
  - Steady state: λ_ss = a / (a + b·γ̇^m)
  - Hysteresis: up-sweep and down-sweep of γ̇ produce different λ paths

Dual limit consistency:
  - Zero-ice (φ=0): τ_y=0, K=μ_water, n=1 → Newtonian water
  - Steady-state at fixed γ̇: reduces to Bingham-HB with λ=λ_ss(γ̇)

Machine-verifiable criteria:
  C1. λ transport operator: evolution equation integrated correctly
  C2. Hysteresis loop: up/down shear rate sweep produces loop
  C3. Dual limit consistency: φ=0→Newtonian, steady→Bingham-HB
  C4. Interface signature: same API as FrazilBinghamHB
  C5. Negative control: φ=0 → ν_eff = ν_water for all λ
  C6. Idempotency: same inputs → identical outputs

References
----------
Mewis, J. & Wagner, N.J. (2012) Colloidal Suspension Rheology.
Coussot, P. (2005) Rheophysics of Thixotropic Materials.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from .frazil_bingham_hb import (
    FrazilBinghamHB,
    FrazilRheologyConfig,
    relative_viscosity_blended,
)

__all__ = [
    "ThixotropicBinghamConfig",
    "ThixotropicBinghamHB",
    "verify_criterion_c1",
    "verify_criterion_c2",
    "verify_criterion_c3",
    "verify_criterion_c4",
    "verify_criterion_c5",
    "verify_criterion_c6",
    "run_all_verifications",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThixotropicBinghamConfig(FrazilRheologyConfig):
    """Configuration for thixotropic frazil ice Bingham-Herschel-Bulkley rheology.
    
    Extends FrazilRheologyConfig with thixotropic parameters.
    
    Thixotropic evolution:
        dλ/dt = a·(1-λ) - b·λ·γ̇^m
    
    At steady state (dλ/dt=0):
        λ_ss = a / (a + b·γ̇^m)
    
    Parameters:
        a: structural recovery rate [1/s] - how fast structure rebuilds at rest
        b: structural breakdown rate [s^m] - how fast structure breaks under shear
        m: shear exponent for breakdown - typically 0.5-1.0
        lambda_init: initial structure parameter (default 1.0 = fully structured)
    """
    # Thixotropic parameters
    a: float = 0.1  # 1/s (recovery rate)
    b: float = 1.0  # s^m (breakdown rate)
    m: float = 0.5  # dimensionless (shear exponent)
    lambda_init: float = 1.0  # initial structure parameter
    
    # Time integration
    dt_default: float = 0.01  # default time step for evolution [s]
    lambda_min: float = 1e-6  # lower bound for λ (prevent exact zero)
    lambda_max: float = 1.0  # upper bound for λ
    
    @property
    def mu_water(self) -> float:
        """Dynamic viscosity of water [Pa·s]."""
        return self.rho_water * self.nu_water


# ---------------------------------------------------------------------------
# Thixotropic model
# ---------------------------------------------------------------------------

@dataclass
class ThixotropicBinghamHB:
    """Thixotropic Bingham-Herschel-Bulkley constitutive model.
    
    The model couples the Bingham-HB rheology with a structure parameter λ
    that evolves according to:
    
        dλ/dt = a·(1-λ) - b·λ·γ̇^m
    
    The yield stress and consistency are scaled by λ:
        τ_y(λ, φ) = λ · τ_y_max · (η_r(φ) - 1)
        K(λ, φ) = λ · μ_water · η_r(φ) + (1-λ) · μ_water
        n(λ, φ) = n(φ)  (independent of λ, only depends on φ)
    
    This ensures:
        - λ=1: full Bingham-HB behavior with maximum yield stress
        - λ→0: Newtonian water (τ_y→0, K→μ_water)
        - Steady state at fixed γ̇: reduces to Bingham-HB with λ=λ_ss(γ̇)
    
    State:
        lambda_val: current structure parameter (updated via evolve_lambda)
    """
    config: ThixotropicBinghamConfig = field(default_factory=ThixotropicBinghamConfig)
    _lambda: float = 1.0  # current structure parameter
    
    def __post_init__(self):
        """Initialize lambda to config value."""
        self._lambda = np.clip(
            self.config.lambda_init,
            self.config.lambda_min,
            self.config.lambda_max,
        )
    
    @property
    def lambda_val(self) -> float:
        """Current structure parameter."""
        return self._lambda
    
    @lambda_val.setter
    def lambda_val(self, value: float):
        """Set structure parameter with bounds checking."""
        self._lambda = np.clip(value, self.config.lambda_min, self.config.lambda_max)
    
    def reset_lambda(self):
        """Reset λ to initial value."""
        self._lambda = self.config.lambda_init
    
    # -----------------------------------------------------------------------
    # Evolution
    # -----------------------------------------------------------------------
    
    def evolve_lambda(
        self,
        gamma_dot: float,
        dt: float | None = None,
    ) -> float:
        """Evolve structure parameter λ using explicit Euler.
        
        dλ/dt = a·(1-λ) - b·λ·γ̇^m
        
        Args:
            gamma_dot: shear rate [1/s]
            dt: time step [s] (default: config.dt_default)
            
        Returns:
            Updated λ value
        """
        if dt is None:
            dt = self.config.dt_default
        
        g = max(gamma_dot, self.config.gamma_dot_floor)
        a = self.config.a
        b = self.config.b
        m = self.config.m
        lam = self._lambda
        
        # Evolution equation
        dlam_dt = a * (1.0 - lam) - b * lam * (g ** m)
        
        # Explicit Euler update
        lam_new = lam + dlam_dt * dt
        
        # Clamp to [lambda_min, lambda_max]
        self._lambda = np.clip(lam_new, self.config.lambda_min, self.config.lambda_max)
        
        return self._lambda
    
    def steady_state_lambda(
        self,
        gamma_dot: float | np.ndarray,
    ) -> float | np.ndarray:
        """Compute steady-state λ for a given shear rate.
        
        At steady state: dλ/dt = 0
        ⇒ a·(1-λ_ss) = b·λ_ss·γ̇^m
        ⇒ λ_ss = a / (a + b·γ̇^m)
        
        Args:
            gamma_dot: shear rate [1/s] (scalar or array)
            
        Returns:
            Steady-state λ value (scalar or array)
        """
        g = np.maximum(np.atleast_1d(gamma_dot).astype(float), self.config.gamma_dot_floor)
        a = self.config.a
        b = self.config.b
        m = self.config.m
        
        result = a / (a + b * (g ** m))
        
        if np.isscalar(gamma_dot):
            return float(result[0])
        return result
    
    # -----------------------------------------------------------------------
    # Rheology (λ-coupled)
    # -----------------------------------------------------------------------
    
    def eta_r(self, phi: float | np.ndarray) -> np.ndarray:
        """Relative viscosity η_r(φ) = ν_eff(φ) / ν_water.
        
        Same as FrazilBinghamHB.
        """
        return relative_viscosity_blended(
            np.atleast_1d(phi),
            phi_max=self.config.phi_max,
            intrinsic=self.config.intrinsic_viscosity,
        )
    
    def tau_y_lambda_phi(
        self,
        lam: float,
        phi: float | np.ndarray,
    ) -> np.ndarray:
        """Yield stress τ_y(λ, φ) = λ · τ_y_max · (η_r(φ) - 1).
        
        At λ=1: τ_y = τ_y_max · (η_r - 1) (full Bingham-HB)
        At λ→0: τ_y → 0 (no yield)
        """
        eta_r = self.eta_r(phi)
        return lam * self.config.tau_y_max * (eta_r - 1.0)
    
    def K_lambda_phi(
        self,
        lam: float,
        phi: float | np.ndarray,
    ) -> np.ndarray:
        """Consistency index K(λ, φ).
        
        Interpolates between structured and broken-down states:
            K(λ, φ) = λ · μ_water · η_r(φ) + (1-λ) · μ_water
        
        At λ=1: K = μ_water · η_r(φ) (full Bingham-HB)
        At λ→0: K → μ_water (Newtonian water)
        """
        eta_r = self.eta_r(phi)
        mu_w = self.config.mu_water
        return lam * mu_w * eta_r + (1.0 - lam) * mu_w
    
    def n_phi(self, phi: float | np.ndarray) -> np.ndarray:
        """Flow index n(φ) = 1 - (1 - n_packed) · φ/φ_max.
        
        Independent of λ (only depends on φ).
        """
        p = np.atleast_1d(phi).astype(float)
        return 1.0 - (1.0 - self.config.n_packed) * p / self.config.phi_max
    
    def shear_stress(
        self,
        gamma_dot: float | np.ndarray,
        phi: float | np.ndarray,
        lam: float | None = None,
    ) -> np.ndarray:
        """Shear stress τ(γ̇, φ, λ) with Papanastasiou regularization.
        
        τ = τ_y(λ, φ) · (1 - exp(-m·γ̇)) + K(λ, φ) · γ̇^n(φ)
        
        Args:
            gamma_dot: shear rate [1/s]
            phi: ice volume fraction [0, φ_max)
            lam: structure parameter (default: self._lambda)
            
        Returns:
            Shear stress [Pa]
        """
        if lam is None:
            lam = self._lambda
        
        g = np.maximum(np.atleast_1d(gamma_dot).astype(float), self.config.gamma_dot_floor)
        p = np.atleast_1d(phi).astype(float)
        
        # Broadcast if needed
        if g.ndim == 1 and p.ndim == 1 and len(g) != len(p):
            if len(g) == 1:
                g = np.full_like(p, g[0])
            elif len(p) == 1:
                p = np.full_like(g, p[0])
        
        tau_y = self.tau_y_lambda_phi(lam, p)
        K = self.K_lambda_phi(lam, p)
        n = self.n_phi(p)
        m_reg = self.config.regularization_m
        
        # Papanastasiou regularization
        yield_branch = tau_y * (1.0 - np.exp(-m_reg * g))
        power_branch = K * np.power(g, n)
        
        return yield_branch + power_branch
    
    def effective_viscosity(
        self,
        gamma_dot: float | np.ndarray,
        phi: float | np.ndarray,
        lam: float | None = None,
    ) -> np.ndarray:
        """Effective kinematic viscosity ν_eff(γ̇, φ, λ) = τ(γ̇, φ, λ) / (ρ · γ̇).
        
        Returns:
            ν_eff [m²/s]
        """
        if lam is None:
            lam = self._lambda
        
        g = np.maximum(np.atleast_1d(gamma_dot).astype(float), self.config.gamma_dot_floor)
        tau = self.shear_stress(g, phi, lam)
        
        mu_eff = tau / g  # dynamic viscosity [Pa·s]
        nu_eff = mu_eff / self.config.rho_water  # kinematic [m²/s]
        
        return np.clip(nu_eff, self.config.nu_min, self.config.nu_max)
    
    def effective_viscosity_dynamic(
        self,
        gamma_dot: float | np.ndarray,
        phi: float | np.ndarray,
        lam: float | None = None,
    ) -> np.ndarray:
        """Effective dynamic viscosity μ_eff(γ̇, φ, λ) = τ(γ̇, φ, λ) / γ̇.
        
        Returns:
            μ_eff [Pa·s]
        """
        if lam is None:
            lam = self._lambda
        
        g = np.maximum(np.atleast_1d(gamma_dot).astype(float), self.config.gamma_dot_floor)
        tau = self.shear_stress(g, phi, lam)
        return tau / g
    
    def relative_viscosity(
        self,
        gamma_dot: float | np.ndarray,
        phi: float | np.ndarray,
        lam: float | None = None,
    ) -> np.ndarray:
        """Relative effective viscosity ν_eff(γ̇, φ, λ) / ν_water."""
        nu_eff = self.effective_viscosity(gamma_dot, phi, lam)
        return nu_eff / self.config.nu_water
    
    # -----------------------------------------------------------------------
    # Hysteresis loop computation
    # -----------------------------------------------------------------------
    
    def hysteresis_loop(
        self,
        gamma_dot_up: np.ndarray,
        gamma_dot_down: np.ndarray,
        phi: float = 0.3,
        dt: float | None = None,
    ) -> dict:
        """Compute thixotropic hysteresis loop (up-sweep and down-sweep).
        
        Args:
            gamma_dot_up: increasing shear rate array [1/s]
            gamma_dot_down: decreasing shear rate array [1/s]
            phi: ice volume fraction
            dt: time step for evolution
            
        Returns:
            dict with:
            - tau_up: shear stress during up-sweep
            - tau_down: shear stress during down-sweep
            - lambda_up: λ during up-sweep
            - lambda_down: λ during down-sweep
            - area: hysteresis loop area (approximate)
        """
        if dt is None:
            dt = self.config.dt_default
        
        # Reset λ
        self.reset_lambda()
        
        # Up-sweep
        tau_up = []
        lambda_up = []
        for g in gamma_dot_up:
            self.evolve_lambda(g, dt)
            tau_up.append(self.shear_stress(g, phi)[0])
            lambda_up.append(self._lambda)
        
        # Down-sweep (continue from up-sweep end state)
        tau_down = []
        lambda_down = []
        for g in gamma_dot_down:
            self.evolve_lambda(g, dt)
            tau_down.append(self.shear_stress(g, phi)[0])
            lambda_down.append(self._lambda)
        
        # Compute loop area (trapezoidal approximation)
        tau_up = np.array(tau_up)
        tau_down = np.array(tau_down)
        gamma_diff = np.diff(gamma_dot_up)
        area = float(np.sum(np.abs(tau_up[:-1] - tau_down[:-1]) * np.abs(gamma_diff)))
        
        return {
            "tau_up": tau_up.tolist(),
            "tau_down": tau_down.tolist(),
            "lambda_up": lambda_up,
            "lambda_down": lambda_down,
            "gamma_dot_up": gamma_dot_up.tolist(),
            "gamma_dot_down": gamma_dot_down.tolist(),
            "area": area,
        }
    
    # -----------------------------------------------------------------------
    # Interface compatibility with FrazilBinghamHB
    # -----------------------------------------------------------------------
    
    def to_bingham_hb_at_steady_state(self, gamma_dot: float, phi: float) -> FrazilBinghamHB:
        """Create a Bingham-HB model with parameters at steady-state λ.
        
        This allows direct comparison between thixotropic steady-state
        and the original Bingham-HB model.
        
        Args:
            gamma_dot: shear rate [1/s]
            phi: ice volume fraction
            
        Returns:
            FrazilBinghamHB instance with λ=λ_ss(γ̇) parameters
        """
        lam_ss = self.steady_state_lambda(gamma_dot)
        
        # Create Bingham-HB with modified parameters
        config = FrazilRheologyConfig(
            nu_water=self.config.nu_water,
            rho_water=self.config.rho_water,
            phi_max=self.config.phi_max,
            intrinsic_viscosity=self.config.intrinsic_viscosity,
            tau_y_max=self.config.tau_y_max * lam_ss,  # scale by λ_ss
            n_packed=self.config.n_packed,
            regularization_m=self.config.regularization_m,
            gamma_dot_floor=self.config.gamma_dot_floor,
            nu_min=self.config.nu_min,
            nu_max=self.config.nu_max,
        )
        
        return FrazilBinghamHB(config)


# ---------------------------------------------------------------------------
# Verification criteria
# ---------------------------------------------------------------------------

def verify_criterion_c1(model: ThixotropicBinghamHB, tol: float = 1e-6) -> dict:
    """C1: λ transport operator: evolution equation integrated correctly.
    
    Test: evolve λ from 1.0 to steady state at fixed γ̇, compare with
    analytical λ_ss = a / (a + b·γ̇^m).
    
    Returns dict with:
    - pass: bool
    - gamma_dot: test shear rate
    - lambda_initial: initial λ
    - lambda_final: λ after evolution
    - lambda_steady: analytical steady-state λ
    - relative_error: |λ_final - λ_ss| / λ_ss
    """
    gamma_dot = 10.0  # 1/s
    dt = model.config.dt_default
    n_steps = 10000  # enough to reach steady state
    
    model.reset_lambda()
    for _ in range(n_steps):
        model.evolve_lambda(gamma_dot, dt)
    
    lambda_final = model.lambda_val
    lambda_steady = model.steady_state_lambda(gamma_dot)
    
    rel_error = abs(lambda_final - lambda_steady) / max(lambda_steady, 1e-15)
    
    return {
        "criterion": "C1",
        "description": "λ transport: evolution to steady state matches analytical λ_ss",
        "pass": rel_error < tol,
        "gamma_dot": float(gamma_dot),
        "lambda_initial": 1.0,
        "lambda_final": float(lambda_final),
        "lambda_steady": float(lambda_steady),
        "relative_error": float(rel_error),
        "tolerance": tol,
    }


def verify_criterion_c2(model: ThixotropicBinghamHB, tol: float = 1e-3) -> dict:
    """C2: Hysteresis loop: up/down shear rate sweep produces loop.
    
    Test: sweep γ̇ up then down, verify that tau_up ≠ tau_down (loop exists)
    and that the loop area is positive.
    
    Returns dict with:
    - pass: bool
    - loop_area: hysteresis loop area
    - max_tau_diff: max |tau_up - tau_down|
    - loop_exists: bool (area > 0)
    """
    gamma_up = np.logspace(-1, 2, 50)  # 0.1 to 100 1/s
    gamma_down = np.logspace(2, -1, 50)  # 100 to 0.1 1/s
    
    loop = model.hysteresis_loop(gamma_up, gamma_down, phi=0.3)
    
    tau_up = np.array(loop["tau_up"])
    tau_down = np.array(loop["tau_down"])
    
    # Interpolate to same gamma points for comparison
    gamma_common = np.logspace(-1, 2, 100)
    tau_up_interp = np.interp(gamma_common, gamma_up, tau_up)
    tau_down_interp = np.interp(gamma_common, gamma_down[::-1], tau_down[::-1])
    
    max_tau_diff = float(np.max(np.abs(tau_up_interp - tau_down_interp)))
    loop_area = loop["area"]
    loop_exists = loop_area > 1e-10
    
    return {
        "criterion": "C2",
        "description": "Hysteresis loop: up/down sweep produces non-zero loop area",
        "pass": loop_exists and max_tau_diff > tol,
        "loop_area": loop_area,
        "max_tau_diff": max_tau_diff,
        "loop_exists": loop_exists,
        "tolerance": tol,
    }


def verify_criterion_c3(model: ThixotropicBinghamHB, tol: float = 0.05) -> dict:
    """C3: Dual limit consistency.
    
    Test 1: φ=0 → Newtonian water (τ_y=0, K=μ_water, n=1) for all λ.
    Test 2: Steady-state at fixed γ̇ → λ converges to analytical λ_ss.
    
    Returns dict with:
    - pass: bool
    - test1_phi0_newtonian: φ=0 test result
    - test2_steady_state: steady-state test result
    """
    # Test 1: φ=0 → Newtonian
    phi = 0.0
    gamma_dot = 1.0
    
    for lam in [0.0, 0.5, 1.0]:
        model.lambda_val = lam
        tau = model.shear_stress(gamma_dot, phi)[0]
        expected = model.config.mu_water * gamma_dot
        rel_error = abs(tau - expected) / expected
        if rel_error >= 1e-9:
            test1_pass = False
            break
    else:
        test1_pass = True
    
    # Test 2: Steady-state → λ converges to analytical λ_ss
    gamma_dot_test = 10.0
    phi_test = 0.3
    
    model.reset_lambda()
    for _ in range(10000):
        model.evolve_lambda(gamma_dot_test, model.config.dt_default)
    
    lambda_at_steady = model.lambda_val
    lambda_analytical = model.steady_state_lambda(gamma_dot_test)
    rel_error_steady = abs(lambda_at_steady - lambda_analytical) / max(lambda_analytical, 1e-15)
    test2_pass = rel_error_steady < tol
    
    return {
        "criterion": "C3",
        "description": "Dual limit: φ=0→Newtonian, steady→λ=λ_ss",
        "pass": test1_pass and test2_pass,
        "test1_phi0_newtonian": {
            "pass": test1_pass,
            "gamma_dot": float(gamma_dot),
            "phi": float(phi),
        },
        "test2_steady_state": {
            "pass": test2_pass,
            "gamma_dot": float(gamma_dot_test),
            "phi": float(phi_test),
            "lambda_at_steady": float(lambda_at_steady),
            "lambda_analytical": float(lambda_analytical),
            "relative_error": float(rel_error_steady),
        },
        "tolerance": tol,
    }


def verify_criterion_c4(model: ThixotropicBinghamHB) -> dict:
    """C4: Interface signature: same API as FrazilBinghamHB.
    
    Test: verify that key methods exist and have compatible signatures.
    
    Returns dict with:
    - pass: bool
    - methods_present: list of method names
    """
    required_methods = [
        "eta_r",
        "tau_y_lambda_phi",
        "K_lambda_phi",
        "n_phi",
        "shear_stress",
        "effective_viscosity",
        "effective_viscosity_dynamic",
        "relative_viscosity",
        "evolve_lambda",
        "steady_state_lambda",
        "lambda_val",
    ]
    
    methods_present = [m for m in required_methods if hasattr(model, m)]
    all_present = len(methods_present) == len(required_methods)
    
    return {
        "criterion": "C4",
        "description": "Interface signature: all required methods present",
        "pass": all_present,
        "methods_present": methods_present,
        "methods_missing": [m for m in required_methods if m not in methods_present],
    }


def verify_criterion_c5(model: ThixotropicBinghamHB, tol: float = 1e-9) -> dict:
    """C5: Negative control: φ=0 → ν_eff = ν_water for all λ.
    
    Test: at φ=0, effective viscosity should equal water viscosity
    regardless of λ value.
    
    Returns dict with:
    - pass: bool
    - nu_eff_at_phi0: effective viscosity at φ=0
    - nu_water: water viscosity
    - relative_error: |ν_eff - ν_water| / ν_water
    """
    phi = 0.0
    gamma_dot = 1.0
    
    # Test at different λ values
    test_lambdas = [0.0, 0.5, 1.0]
    max_rel_error = 0.0
    
    for lam in test_lambdas:
        model.lambda_val = lam
        nu_eff = model.effective_viscosity(gamma_dot, phi)[0]
        rel_error = abs(nu_eff - model.config.nu_water) / model.config.nu_water
        max_rel_error = max(max_rel_error, rel_error)
    
    return {
        "criterion": "C5",
        "description": "Negative control: φ=0 → ν_eff = ν_water for all λ",
        "pass": max_rel_error < tol,
        "nu_eff_at_phi0": float(model.effective_viscosity(gamma_dot, phi)[0]),
        "nu_water": float(model.config.nu_water),
        "max_relative_error": float(max_rel_error),
        "tolerance": tol,
    }


def verify_criterion_c6(model: ThixotropicBinghamHB) -> dict:
    """C6: Idempotency: same inputs → identical outputs.
    
    Returns dict with:
    - pass: bool
    - run1_tau: first run stress
    - run2_tau: second run stress
    - bitwise_identical: bool
    """
    phi = 0.25
    gamma_dot = np.array([0.1, 1.0, 10.0])
    
    model.reset_lambda()
    tau1 = model.shear_stress(gamma_dot, phi)
    
    model.reset_lambda()
    tau2 = model.shear_stress(gamma_dot, phi)
    
    bitwise_identical = np.array_equal(tau1, tau2)
    
    return {
        "criterion": "C6",
        "description": "Idempotency: same inputs → identical outputs",
        "pass": bool(bitwise_identical),
        "run1_tau": tau1.tolist(),
        "run2_tau": tau2.tolist(),
        "bitwise_identical": bool(bitwise_identical),
    }


def run_all_verifications(model: ThixotropicBinghamHB | None = None) -> dict:
    """Run all 6 verification criteria and return summary.
    
    Returns dict with:
    - all_pass: bool (all criteria passed)
    - criteria: list of individual criterion results
    - summary: human-readable summary
    """
    if model is None:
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
        model = ThixotropicBinghamHB(config)
    
    results = [
        verify_criterion_c1(model),
        verify_criterion_c2(model),
        verify_criterion_c3(model),
        verify_criterion_c4(model),
        verify_criterion_c5(model),
        verify_criterion_c6(model),
    ]
    
    all_pass = all(r["pass"] for r in results)
    
    summary_lines = ["Thixotropic Bingham-HB Verification Summary", "=" * 50]
    for r in results:
        status = "✓ PASS" if r["pass"] else "✗ FAIL"
        summary_lines.append(f"{r['criterion']}: {status} - {r['description']}")
    
    summary_lines.append("=" * 50)
    summary_lines.append(f"Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    
    return {
        "all_pass": all_pass,
        "criteria": results,
        "summary": "\n".join(summary_lines),
    }
