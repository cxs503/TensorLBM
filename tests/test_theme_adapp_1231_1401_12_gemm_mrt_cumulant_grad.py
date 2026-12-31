"""Tests for MRT / cumulant gradient equivalence in differentiable GEMM step.

Extends the BGK-only gradient equivalence tests in ``test_suboff_ad.py`` to the
MRT and cumulant collision operators.  For each operator the GEMM-form backward
must reproduce the eager-form backward to within floating-point re-association
noise (≤ 1e-6 relative for float64).

Scenario: suboff (AD gradient reliability for non-BGK collision operators is a
prerequisite for trustworthy shape optimisation).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d
from tensorlbm.autograd_path import differentiable_step

# Small D3Q19 grid: fast enough for CI, large enough for non-trivial gradients.
NX, NY, NZ = 8, 8, 8
TAU = 0.9
SEED = 42

# Relative tolerance for GEMM-vs-eager gradient comparison (float64).
GRAD_TOL = 1e-6


def _make_non_eq_ic(seed: int = SEED) -> torch.Tensor:
    """Non-equilibrium initial condition: perturbed equilibrium."""
    torch.manual_seed(seed)
    rho = torch.full((NZ, NY, NX), 1.0, dtype=torch.float64)
    ux = torch.full((NZ, NY, NX), 0.1, dtype=torch.float64)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f_eq = equilibrium3d(rho, ux, uy, uz)
    return f_eq + 0.01 * torch.randn(19, NZ, NY, NX, dtype=torch.float64)


def _rel(a: float, b: float) -> float:
    """Relative difference, safe for near-zero values."""
    return abs(a - b) / max(abs(b), 1e-30)


def _run_gradient_comparison(
    collision: str,
    collide_fn,
    f0: torch.Tensor,
    tau_val: float = TAU,
) -> dict:
    """Run one GEMM step and one eager step, compare gradients w.r.t. tau."""
    # GEMM form
    f_g = f0.clone().detach().requires_grad_(True)
    tau_g = torch.tensor(tau_val, dtype=torch.float64, requires_grad=True)
    out_g = differentiable_step_gemm(f_g, tau_g, collision=collision)
    loss_g = (out_g ** 2).sum()
    loss_g.backward()
    g_gemm = tau_g.grad.item()

    # Eager form
    f_e = f0.clone().detach().requires_grad_(True)
    tau_e = torch.tensor(tau_val, dtype=torch.float64, requires_grad=True)
    out_e = differentiable_step(f_e, tau_e, collide=collide_fn)
    loss_e = (out_e ** 2).sum()
    loss_e.backward()
    g_eager = tau_e.grad.item()

    rel_err = _rel(g_gemm, g_eager)
    return {
        "collision": collision,
        "g_gemm": g_gemm,
        "g_eager": g_eager,
        "rel_err": rel_err,
        "pass": rel_err <= GRAD_TOL,
    }


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_gemm_mrt_gradient_matches_eager() -> None:
    """MRT GEMM backward reproduces eager MRT backward (rel_err ≤ 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison("mrt", collide_mrt3d, f0)
    assert result["pass"], (
        f"MRT gradient mismatch: g_gemm={result['g_gemm']:.6e}, "
        f"g_eager={result['g_eager']:.6e}, rel_err={result['rel_err']:.6e}"
    )


def test_gemm_cumulant_gradient_matches_eager() -> None:
    """Cumulant GEMM backward reproduces eager cumulant backward (rel_err ≤ 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison("cumulant", collide_cumulant_d3q19, f0)
    assert result["pass"], (
        f"Cumulant gradient mismatch: g_gemm={result['g_gemm']:.6e}, "
        f"g_eager={result['g_eager']:.6e}, rel_err={result['rel_err']:.6e}"
    )


def test_gemm_bgk_gradient_matches_eager() -> None:
    """BGK GEMM backward reproduces eager BGK backward (rel_err ≤ 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison("bgk", collide_bgk3d, f0)
    assert result["pass"], (
        f"BGK gradient mismatch: g_gemm={result['g_gemm']:.6e}, "
        f"g_eager={result['g_eager']:.6e}, rel_err={result['rel_err']:.6e}"
    )


def test_mrt_backward_precision_must_be_float64() -> None:
    """MRT collision requires backward_precision='float64'; other values raise."""
    f0 = _make_non_eq_ic()
    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="backward_precision must be 'float64'"):
        differentiable_step_gemm(f0, tau, collision="mrt", backward_precision="float32")


def test_cumulant_backward_precision_must_be_float64() -> None:
    """Cumulant collision requires backward_precision='float64'; other values raise."""
    f0 = _make_non_eq_ic()
    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="backward_precision must be 'float64'"):
        differentiable_step_gemm(f0, tau, collision="cumulant", backward_precision="bfloat16")


def test_mrt_gradient_nonzero() -> None:
    """MRT gradient w.r.t. tau is non-zero for non-equilibrium IC."""
    f0 = _make_non_eq_ic()
    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(f0, tau, collision="mrt")
    loss = (out ** 2).sum()
    loss.backward()
    assert tau.grad is not None
    assert abs(tau.grad.item()) > 1e-10, "MRT gradient should be non-zero for non-eq IC"


def test_cumulant_gradient_nonzero() -> None:
    """Cumulant gradient w.r.t. tau is non-zero for non-equilibrium IC."""
    f0 = _make_non_eq_ic()
    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(f0, tau, collision="cumulant")
    loss = (out ** 2).sum()
    loss.backward()
    assert tau.grad is not None
    assert abs(tau.grad.item()) > 1e-10, "Cumulant gradient should be non-zero for non-eq IC"


# ---------------------------------------------------------------------------
# Evidence generation (run with --evidence)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["bgk", "mrt", "cumulant"])
def test_gradient_equivalence_evidence(collision: str, tmp_path: Path) -> None:
    """Generate evidence JSON for GEMM-vs-eager gradient comparison."""
    f0 = _make_non_eq_ic()
    collide_fn = {
        "bgk": collide_bgk3d,
        "mrt": collide_mrt3d,
        "cumulant": collide_cumulant_d3q19,
    }[collision]
    result = _run_gradient_comparison(collision, collide_fn, f0)

    evidence_path = tmp_path / f"gemm_eager_grad_{collision}.json"
    with open(evidence_path, "w") as f:
        json.dump(result, f, indent=2)

    assert result["pass"], f"{collision} gradient mismatch: rel_err={result['rel_err']:.6e}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
