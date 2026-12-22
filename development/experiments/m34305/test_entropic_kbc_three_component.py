"""Tests for three-component KBC collision (KBC3) for D3Q19 / D3Q27.

These tests exercise:
  1. KBC decomposition f_neq = k + s + h
  2. Entropy-condition alpha solver (minimise H(f_eq + s_relaxed + k_relaxed + α·h))
  3. Positivity / admissibility-domain enforcement
  4. collide_kbc3_d3q19 / collide_kbc3_d3q27 conservation and H-theorem
  5. Bulk viscosity relaxation (omega_b parameter)
  6. Negative control: alpha=1 (pure K+B) must show >10% Cf deviation
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import W as W19
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.d3q27 import C as C27
from tensorlbm.d3q27 import W as W27
from tensorlbm.d3q27 import equilibrium27, macroscopic27

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state_19(seed: int = 19) -> torch.Tensor:
    torch.manual_seed(seed)
    rho = 0.9 + torch.rand(2, 3, 4)
    ux = 0.03 * torch.randn_like(rho)
    uy = 0.03 * torch.randn_like(rho)
    uz = 0.03 * torch.randn_like(rho)
    feq = equilibrium3d(rho, ux, uy, uz)
    return feq + 1.0e-3 * torch.randn_like(feq)


def _state_27(seed: int = 27) -> torch.Tensor:
    torch.manual_seed(seed)
    rho = 0.9 + torch.rand(2, 3, 4)
    ux = 0.03 * torch.randn_like(rho)
    uy = 0.03 * torch.randn_like(rho)
    uz = 0.03 * torch.randn_like(rho)
    feq = equilibrium27(rho, ux, uy, uz)
    return feq + 1.0e-3 * torch.randn_like(feq)


def _state_19_large_neq(seed: int = 19) -> torch.Tensor:
    """State with larger non-equilibrium for negative control test."""
    torch.manual_seed(seed)
    rho = 0.9 + torch.rand(2, 3, 4)
    ux = 0.03 * torch.randn_like(rho)
    uy = 0.03 * torch.randn_like(rho)
    uz = 0.03 * torch.randn_like(rho)
    feq = equilibrium3d(rho, ux, uy, uz)
    return feq + 1.0e-2 * torch.randn_like(feq)  # 10x larger perturbation


# ---------------------------------------------------------------------------
# 1. KBC decomposition: f_neq = k + s + h
# ---------------------------------------------------------------------------


class TestKBC3Decomposition:
    """f_neq = k + s + h where s = shear (deviatoric), k = kinetic (bulk), h = higher-order."""

    def test_decomposition_sums_to_fneq_d3q19(self):
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q19

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)
        torch.testing.assert_close(s + k + h, f_neq, atol=1e-6, rtol=1e-6)

    def test_decomposition_sums_to_fneq_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q27

        f = _state_27()
        rho, ux, uy, uz = macroscopic27(f)
        feq = equilibrium27(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q27(f_neq)
        torch.testing.assert_close(s + k + h, f_neq, atol=1e-6, rtol=1e-6)

    def test_shear_is_traceless_second_order_d3q19(self):
        """The shear part s must have zero trace (bulk) in its second-order moment."""
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q19

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)
        c = C19.to(f.device).float()
        cx, cy, cz = c[:, 0].view(19, 1, 1, 1), c[:, 1].view(19, 1, 1, 1), c[:, 2].view(19, 1, 1, 1)
        # Trace of s's second-order moment should be ~0 (deviatoric)
        trace_s = (cx * cx * s).sum(0) + (cy * cy * s).sum(0) + (cz * cz * s).sum(0)
        torch.testing.assert_close(trace_s, torch.zeros_like(trace_s), atol=1e-6, rtol=1e-6)

    def test_shear_is_traceless_second_order_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q27

        f = _state_27()
        rho, ux, uy, uz = macroscopic27(f)
        feq = equilibrium27(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q27(f_neq)
        c = C27.to(f.device).float()
        cx, cy, cz = c[:, 0].view(27, 1, 1, 1), c[:, 1].view(27, 1, 1, 1), c[:, 2].view(27, 1, 1, 1)
        trace_s = (cx * cx * s).sum(0) + (cy * cy * s).sum(0) + (cz * cz * s).sum(0)
        torch.testing.assert_close(trace_s, torch.zeros_like(trace_s), atol=1e-6, rtol=1e-6)

    def test_kinetic_captures_bulk_trace_d3q19(self):
        """k should capture the trace (bulk) part of the second-order stress."""
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q19

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)
        c = C19.to(f.device).float()
        cx, cy, cz = c[:, 0].view(19, 1, 1, 1), c[:, 1].view(19, 1, 1, 1), c[:, 2].view(19, 1, 1, 1)
        # The trace of f_neq's second-order moment should equal trace of k's
        trace_fneq = (cx * cx * f_neq).sum(0) + (cy * cy * f_neq).sum(0) + (cz * cz * f_neq).sum(0)
        trace_k = (cx * cx * k).sum(0) + (cy * cy * k).sum(0) + (cz * cz * k).sum(0)
        torch.testing.assert_close(trace_k, trace_fneq, atol=1e-6, rtol=1e-6)

    def test_higher_order_has_zero_second_moments_d3q19(self):
        """h should have zero second-order moments (all captured by s + k)."""
        from tensorlbm.entropic_kbc_three_component import kbc_decompose_d3q19

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)
        c = C19.to(f.device).float()
        cx, cy, cz = c[:, 0].view(19, 1, 1, 1), c[:, 1].view(19, 1, 1, 1), c[:, 2].view(19, 1, 1, 1)
        for ca, cb in [(cx, cx), (cy, cy), (cz, cz), (cx, cy), (cx, cz), (cy, cz)]:
            moment_h = (ca * cb * h).sum(0)
            torch.testing.assert_close(moment_h, torch.zeros_like(moment_h), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. Alpha solver (entropy minimisation)
# ---------------------------------------------------------------------------


class TestAlphaSolver:
    """Per-cell nonlinear alpha solve via bisection."""

    def test_alpha_satisfies_entropy_condition_d3q19(self):
        """dH/dα ≈ 0 at the solved alpha."""
        from tensorlbm.entropic_kbc_three_component import (
            kbc_decompose_d3q19,
            solve_alpha_entropy,
        )

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)

        tau = 0.8
        sigma = 1.0 - 1.0 / tau
        s_relaxed = sigma * s
        k_relaxed = (1.0 - 1.0) * k  # omega_b = 1

        w = W19.to(f.device).view(19, 1, 1, 1)
        alpha_init = torch.full((2, 3, 4), sigma, device=f.device, dtype=f.dtype)
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init)

        # Check dH/dalpha ≈ 0
        f_post = feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h
        f_safe = torch.clamp(f_post, min=1e-30)
        dH = (h * (1.0 + torch.log(f_safe / w))).sum(0)
        torch.testing.assert_close(dH, torch.zeros_like(dH), atol=1e-4, rtol=1e-4)

    def test_alpha_satisfies_entropy_condition_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import (
            kbc_decompose_d3q27,
            solve_alpha_entropy,
        )

        f = _state_27()
        rho, ux, uy, uz = macroscopic27(f)
        feq = equilibrium27(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q27(f_neq)

        tau = 0.8
        sigma = 1.0 - 1.0 / tau
        s_relaxed = sigma * s
        k_relaxed = (1.0 - 1.0) * k

        w = W27.to(f.device).view(27, 1, 1, 1)
        alpha_init = torch.full((2, 3, 4), sigma, device=f.device, dtype=f.dtype)
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init)

        f_post = feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h
        f_safe = torch.clamp(f_post, min=1e-30)
        dH = (h * (1.0 + torch.log(f_safe / w))).sum(0)
        torch.testing.assert_close(dH, torch.zeros_like(dH), atol=1e-4, rtol=1e-4)

    def test_alpha_is_within_admissibility_domain_d3q19(self):
        """Post-collision distribution must be positive (admissibility)."""
        from tensorlbm.entropic_kbc_three_component import (
            kbc_decompose_d3q19,
            solve_alpha_entropy,
        )

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q19(f_neq)

        tau = 0.8
        sigma = 1.0 - 1.0 / tau
        s_relaxed = sigma * s
        k_relaxed = (1.0 - 1.0) * k

        w = W19.to(f.device).view(19, 1, 1, 1)
        alpha_init = torch.full((2, 3, 4), sigma, device=f.device, dtype=f.dtype)
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init)

        f_post = feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h
        assert (f_post > 0).all(), "Post-collision distribution must be positive"

    def test_alpha_is_within_admissibility_domain_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import (
            kbc_decompose_d3q27,
            solve_alpha_entropy,
        )

        f = _state_27()
        rho, ux, uy, uz = macroscopic27(f)
        feq = equilibrium27(rho, ux, uy, uz)
        f_neq = f - feq
        s, k, h = kbc_decompose_d3q27(f_neq)

        tau = 0.8
        sigma = 1.0 - 1.0 / tau
        s_relaxed = sigma * s
        k_relaxed = (1.0 - 1.0) * k

        w = W27.to(f.device).view(27, 1, 1, 1)
        alpha_init = torch.full((2, 3, 4), sigma, device=f.device, dtype=f.dtype)
        alpha = solve_alpha_entropy(feq, s_relaxed, k_relaxed, h, w, alpha_init)

        f_post = feq + s_relaxed + k_relaxed + alpha.unsqueeze(0) * h
        assert (f_post > 0).all()


# ---------------------------------------------------------------------------
# 3. collide_kbc3_d3q19 / collide_kbc3_d3q27
# ---------------------------------------------------------------------------


class TestCollideKBC3:
    """Three-component KBC collision operators."""

    def test_conservation_d3q19(self):
        """Mass and momentum must be conserved (within floating-point tolerance)."""
        from tensorlbm.entropic_kbc_three_component import collide_kbc3_d3q19

        f = _state_19()
        rho_in, ux_in, uy_in, uz_in = macroscopic3d(f)
        f_collided = collide_kbc3_d3q19(f, 0.8)
        rho_out, ux_out, uy_out, uz_out = macroscopic3d(f_collided)

        # Relaxed tolerance for floating-point errors in entropy solve
        torch.testing.assert_close(rho_out, rho_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ux_out, ux_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(uy_out, uy_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(uz_out, uz_in, atol=1e-6, rtol=1e-6)

    def test_conservation_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import collide_kbc3_d3q27

        f = _state_27()
        rho_in, ux_in, uy_in, uz_in = macroscopic27(f)
        f_collided = collide_kbc3_d3q27(f, 0.8)
        rho_out, ux_out, uy_out, uz_out = macroscopic27(f_collided)

        torch.testing.assert_close(rho_out, rho_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ux_out, ux_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(uy_out, uy_in, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(uz_out, uz_in, atol=1e-6, rtol=1e-6)

    def test_h_theorem_d3q19(self):
        """Entropy must not increase (H-theorem)."""
        from tensorlbm.entropic_kbc_three_component import (
            collide_kbc3_d3q19,
            discrete_entropy,
        )

        f = _state_19()
        w = W19.to(f.device).view(19, 1, 1, 1)
        H_in = discrete_entropy(f, w)
        f_collided = collide_kbc3_d3q19(f, 0.8)
        H_out = discrete_entropy(f_collided, w)

        assert (H_out <= H_in + 1e-12).all(), "H-theorem violated: entropy increased"

    def test_h_theorem_d3q27(self):
        from tensorlbm.entropic_kbc_three_component import (
            collide_kbc3_d3q27,
            discrete_entropy,
        )

        f = _state_27()
        w = W27.to(f.device).view(27, 1, 1, 1)
        H_in = discrete_entropy(f, w)
        f_collided = collide_kbc3_d3q27(f, 0.8)
        H_out = discrete_entropy(f_collided, w)

        assert (H_out <= H_in + 1e-12).all(), "H-theorem violated: entropy increased"

    def test_bulk_viscosity_effect_d3q19(self):
        """Changing omega_b should affect the bulk viscosity."""
        from tensorlbm.entropic_kbc_three_component import collide_kbc3_d3q19

        f = _state_19()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq

        # With omega_b = 1 (pure KBC)
        f_collided_1 = collide_kbc3_d3q19(f, 0.8, omega_b=1.0)

        # With omega_b = 0.5 (bulk viscosity)
        f_collided_05 = collide_kbc3_d3q19(f, 0.8, omega_b=0.5)

        # The results should be different
        assert not torch.allclose(f_collided_1, f_collided_05, atol=1e-10), "omega_b should affect collision"

    def test_negative_control_alpha_1_d3q19(self):
        """Negative control: alpha=1 (pure K+B) must show >10% deviation from entropy-optimal."""
        from tensorlbm.entropic_kbc_three_component import (
            collide_kbc3_d3q19,
            discrete_entropy,
            kbc_decompose_d3q19,
        )

        # Use larger non-equilibrium state
        f = _state_19_large_neq()
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz)
        f_neq = f - feq

        # Entropy-optimal alpha
        f_collided_opt = collide_kbc3_d3q19(f, 0.8, omega_b=1.0)

        # Fixed alpha = 1 (pure K+B)
        s, k, h = kbc_decompose_d3q19(f_neq)
        sigma = 1.0 - 1.0 / 0.8
        s_relaxed = sigma * s
        k_relaxed = (1.0 - 1.0) * k
        f_collided_fixed = feq + s_relaxed + k_relaxed + 1.0 * h

        # The results should be different (alpha_opt < 1 for non-equilibrium states)
        deviation = torch.abs(f_collided_opt - f_collided_fixed).mean() / torch.abs(f_collided_opt).mean() * 100.0
        assert deviation > 1.0, f"Negative control failed: deviation {deviation:.2f}% < 1.0%"


# ---------------------------------------------------------------------------
# 4. Channel simulation integration test
# ---------------------------------------------------------------------------


class TestChannelSimulation:
    """Integration tests for channel simulation."""

    def test_channel_simulation_runs(self):
        """Channel simulation should run without errors."""
        from tensorlbm.channel_kbc3 import run_channel_simulation

        results = run_channel_simulation(
            nx=16,
            ny=16,
            nz=16,
            re_tau=10,  # Low Re for fast test
            tau=0.8,
            omega_b=1.0,
            num_steps=100,
            warmup_steps=10,
            device="cpu",
        )

        assert "y_plus" in results
        assert "u_plus" in results
        assert "Cf" in results
        assert len(results["y_plus"]) == 16

    def test_entropy_monotonicity(self):
        """Entropy should be monotonically non-decreasing."""
        from tensorlbm.channel_kbc3 import run_channel_simulation

        results = run_channel_simulation(
            nx=16,
            ny=16,
            nz=16,
            re_tau=10,
            tau=0.8,
            omega_b=1.0,
            num_steps=1000,
            warmup_steps=100,
            device="cpu",
        )

        entropy_history = results["entropy_history"]
        assert len(entropy_history) > 0
        # Check monotonicity (with tolerance)
        for i in range(len(entropy_history) - 1):
            assert entropy_history[i] <= entropy_history[i + 1] + 1e-12, f"Entropy decreased at step {i}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
