"""Multi-step rollout gradient equivalence for the differentiable GEMM step (MRT / cumulant).

Extends the single-step, tau-only gradient equivalence of
``test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py`` (T03, m37330) along the two axes the
production AD shape-optimisation chain actually uses but T03 never covered:

1. **multi-step rollout** — the production differentiable path (``suboff_ad`` /
   ``suboff_fast_cpu``) runs many steps, not one;
2. **gradient w.r.t. the initial population ``f0``** — the shape/parameter gradient flows
   primarily through ``f0 -> step -> step -> ...`` (the population is the main path; the tau
   gradient is only a side path).

For each collision operator (``mrt`` / ``cumulant`` target, ``bgk`` control) the GEMM-form
backward (:func:`tensorlbm.gemm_step.differentiable_step_gemm`) must reproduce the eager-form
backward (:func:`tensorlbm.autograd_path.differentiable_step`) for both ``dL/dtau`` (scalar) and
``dL/df0`` (full vector, relative L2) to within floating-point re-association noise
(<= 1e-6 relative for float64, same contract as T03).

Scenario: infra-for:suboff (AD gradient reliability for non-BGK collision operators is a
prerequisite for trustworthy SUBOFF shape optimisation of the main C_T anchor).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d

# Small D3Q19 grid: fast enough for CI, large enough for non-trivial gradients.
NX, NY, NZ = 8, 8, 8
TAU = 0.9
STEPS = 20
SEED = 42

# Relative tolerance for GEMM-vs-eager gradient comparison (float64), same contract as T03.
GRAD_TOL = 1e-6

_COLLIDE = {
    "bgk": collide_bgk3d,
    "mrt": collide_mrt3d,
    "cumulant": collide_cumulant_d3q19,
}


def _make_non_eq_ic(seed: int = SEED) -> torch.Tensor:
    """Non-equilibrium initial condition: perturbed equilibrium (direction-first (19, z, y, x))."""
    torch.manual_seed(seed)
    rho = torch.full((NZ, NY, NX), 1.0, dtype=torch.float64)
    ux = torch.full((NZ, NY, NX), 0.1, dtype=torch.float64)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f_eq = equilibrium3d(rho, ux, uy, uz)
    return f_eq + 0.01 * torch.randn(19, NZ, NY, NX, dtype=torch.float64)


def _rel_scalar(a: float, b: float) -> float:
    """Relative difference of two scalars, safe for near-zero values."""
    return abs(a - b) / max(abs(b), 1e-30)


def _rel_vec(g: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative L2 difference of two gradient vectors, safe for a near-zero reference."""
    denom = max(float(ref.norm()), 1e-30)
    return float((g - ref).norm()) / denom


def _rollout(step_fn, f0: torch.Tensor, tau: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Run ``n_steps`` differentiable steps from ``f0``; return the final population."""
    f = f0
    for _ in range(n_steps):
        f = step_fn(f, tau)
    return f


def _run_gradient_comparison(collision: str, f0_base: torch.Tensor, tau_val: float = TAU) -> dict:
    """Roll out both chains for ``n_steps`` and compare dL/dtau and dL/df0.

    The two chains are independent autograd graphs started from the *same* ``f0`` value and the
    *same* ``tau`` value; the loss is ``sum(f_T**2)`` on the final population of each chain.
    """
    collide_fn = _COLLIDE[collision]

    # GEMM-form chain.
    f0_g = f0_base.clone().detach().requires_grad_(True)
    tau_g = torch.tensor(tau_val, dtype=torch.float64, requires_grad=True)
    fT_g = _rollout(
        lambda f, t: differentiable_step_gemm(f, t, collision=collision),
        f0_g,
        tau_g,
        STEPS,
    )
    (fT_g ** 2).sum().backward()
    g_tau_g = tau_g.grad.item()
    g_f0_g = f0_g.grad

    # Eager-form chain.
    f0_e = f0_base.clone().detach().requires_grad_(True)
    tau_e = torch.tensor(tau_val, dtype=torch.float64, requires_grad=True)
    fT_e = _rollout(
        lambda f, t: differentiable_step(f, t, collide=collide_fn),
        f0_e,
        tau_e,
        STEPS,
    )
    (fT_e ** 2).sum().backward()
    g_tau_e = tau_e.grad.item()
    g_f0_e = f0_e.grad

    rel_tau = _rel_scalar(g_tau_g, g_tau_e)
    rel_f0 = _rel_vec(g_f0_g, g_f0_e)
    return {
        "collision": collision,
        "steps": STEPS,
        "grid": [NX, NY, NZ],
        "dtype": "float64",
        "g_tau_gemm": g_tau_g,
        "g_tau_eager": g_tau_e,
        "rel_err_tau": rel_tau,
        "rel_err_f0": rel_f0,
        "f0_grad_norm_eager": float(g_f0_e.norm()),
        "pass_tau": rel_tau <= GRAD_TOL,
        "pass_f0": rel_f0 <= GRAD_TOL,
    }


# ---------------------------------------------------------------------------
# Unit tests (hard tolerance, same contract as T03)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["mrt", "cumulant", "bgk"])
def test_multistep_tau_gradient_matches_eager(collision: str) -> None:
    """Multi-step dL/dtau: GEMM backward reproduces eager backward (rel_err <= 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison(collision, f0)
    assert result["pass_tau"], (
        f"{collision} multi-step tau gradient mismatch: "
        f"g_gemm={result['g_tau_gemm']:.6e}, g_eager={result['g_tau_eager']:.6e}, "
        f"rel_err={result['rel_err_tau']:.6e}"
    )


@pytest.mark.parametrize("collision", ["mrt", "cumulant", "bgk"])
def test_multistep_f0_gradient_matches_eager(collision: str) -> None:
    """Multi-step dL/df0: GEMM backward reproduces eager backward (rel L2 <= 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison(collision, f0)
    assert result["pass_f0"], (
        f"{collision} multi-step f0 gradient mismatch: "
        f"rel_err={result['rel_err_f0']:.6e}, "
        f"||g_f0_eager||={result['f0_grad_norm_eager']:.6e}"
    )


def test_multistep_f0_gradient_nonzero() -> None:
    """The multi-step f0 gradient is non-zero for a non-equilibrium IC (harness is live)."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison("mrt", f0)
    assert result["f0_grad_norm_eager"] > 1e-10, "f0 gradient should be non-zero for non-eq IC"


def test_negative_control_perturbed_tau_is_red() -> None:
    """Negative control: a GEMM chain run at a *different* tau must break the tau equivalence.

    Guards against a vacuous harness: if the comparison could not see a real parameter
    mismatch, this test would be red.
    """
    f0 = _make_non_eq_ic()
    # GEMM chain at tau + 1e-3, eager chain at tau -> the two chains are no longer the same map.
    f0_g = f0.clone().detach().requires_grad_(True)
    tau_g = torch.tensor(TAU + 1e-3, dtype=torch.float64, requires_grad=True)
    fT_g = _rollout(
        lambda f, t: differentiable_step_gemm(f, t, collision="mrt"), f0_g, tau_g, STEPS
    )
    (fT_g ** 2).sum().backward()
    g_tau_g = tau_g.grad.item()

    f0_e = f0.clone().detach().requires_grad_(True)
    tau_e = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    fT_e = _rollout(
        lambda f, t: differentiable_step(f, t, collide=collide_mrt3d), f0_e, tau_e, STEPS
    )
    (fT_e ** 2).sum().backward()
    g_tau_e = tau_e.grad.item()

    rel = _rel_scalar(g_tau_g, g_tau_e)
    assert rel > GRAD_TOL, (
        f"negative control failed to turn red: perturbed-tau rel_err={rel:.6e} <= {GRAD_TOL}"
    )


# ---------------------------------------------------------------------------
# Evidence generation (run with --evidence / collected by the parametrised test)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["bgk", "mrt", "cumulant"])
def test_multistep_gradient_equivalence_evidence(collision: str, tmp_path: Path) -> None:
    """Generate evidence JSON for the multi-step GEMM-vs-eager gradient comparison."""
    f0 = _make_non_eq_ic()
    result = _run_gradient_comparison(collision, f0)

    evidence_path = tmp_path / f"gemm_eager_multistep_grad_{collision}.json"
    with open(evidence_path, "w") as f:
        json.dump(result, f, indent=2)

    assert result["pass_tau"] and result["pass_f0"], (
        f"{collision} multi-step gradient mismatch: "
        f"rel_err_tau={result['rel_err_tau']:.6e}, rel_err_f0={result['rel_err_f0']:.6e}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
