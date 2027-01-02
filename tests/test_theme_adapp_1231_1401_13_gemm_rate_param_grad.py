"""Rate-parameter gradient equivalence for the differentiable GEMM step (MRT / cumulant).

Extends T03 (``test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py``, m37330) from
tau-only gradient equivalence to the **collision rate parameters** that the production
AD shape-optimisation chain actually differentiates through:

* MRT: ``s_e`` (even-rate relaxation)
* Cumulant: ``omega_b`` (bulk), ``omega_even`` (even-rate)

For each (collision, rate) pair the GEMM-form backward
(:func:`tensorlbm.gemm_step.differentiable_step_gemm`) must reproduce the eager-form
backward (:func:`tensorlbm.autograd_path.differentiable_step`) for the rate gradient
to within floating-point re-association noise (<= 1e-6 relative for float64, same
contract as T03).

Scenario: infra-for:suboff (MRT/cumulant rate-parameter gradient reliability is a
prerequisite for trustworthy SGS coefficient calibration in SUBOFF shape optimisation).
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
from tensorlbm.solver3d import collide_mrt3d

# Small D3Q19 grid: fast enough for CI, large enough for non-trivial gradients.
NX, NY, NZ = 8, 8, 8
TAU = 0.9
SEED = 42

# Relative tolerance for GEMM-vs-eager rate gradient comparison (float64),
# same contract as T03.
GRAD_TOL = 1e-6

# Rate parameters to test: (collision, rate_key, default_value)
RATE_PARAMS = [
    ("mrt", "s_e", 1.19),
    ("cumulant", "omega_b", 1.3),
    ("cumulant", "omega_even", 1.1),
]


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


def _eager_collide_with_rate(collision: str, rate_key: str, rate_val: torch.Tensor):
    """Build an eager collision callable that captures a differentiable rate tensor."""
    if collision == "mrt":
        return lambda f, tau: collide_mrt3d(f, tau, **{rate_key: rate_val})
    if collision == "cumulant":
        return lambda f, tau: collide_cumulant_d3q19(f, tau, **{rate_key: rate_val})
    raise ValueError(collision)


def _run_rate_gradient_comparison(
    collision: str,
    rate_key: str,
    rate_value: float,
    f0: torch.Tensor,
    tau_val: float = TAU,
) -> dict:
    """Run one GEMM step and one eager step, compare gradients w.r.t. the rate parameter.

    Both chains start from the same ``f0`` and ``tau``, and the rate parameter is
    a differentiable scalar tensor.  The loss is ``sum(f_T**2)`` on the final
    population of each chain.
    """
    # GEMM form
    f_g = f0.clone().detach().requires_grad_(True)
    rate_g = torch.tensor(rate_value, dtype=torch.float64, requires_grad=True)
    out_g = differentiable_step_gemm(
        f_g, tau_val, collision=collision, collision_rates={rate_key: rate_g}
    )
    loss_g = (out_g ** 2).sum()
    loss_g.backward()
    g_gemm = rate_g.grad.item() if rate_g.grad is not None else 0.0

    # Eager form: wrap the collision function to capture the rate tensor
    collide_fn = _eager_collide_with_rate(collision, rate_key, rate_g)
    f_e = f0.clone().detach().requires_grad_(True)
    rate_e = torch.tensor(rate_value, dtype=torch.float64, requires_grad=True)
    collide_fn_e = _eager_collide_with_rate(collision, rate_key, rate_e)
    out_e = differentiable_step(f_e, tau_val, collide=collide_fn_e)
    loss_e = (out_e ** 2).sum()
    loss_e.backward()
    g_eager = rate_e.grad.item() if rate_e.grad is not None else 0.0

    rel_err = _rel(g_gemm, g_eager)
    return {
        "collision": collision,
        "rate_key": rate_key,
        "rate_value": rate_value,
        "g_gemm": g_gemm,
        "g_eager": g_eager,
        "rel_err": rel_err,
        "pass": rel_err <= GRAD_TOL,
    }


# ---------------------------------------------------------------------------
# Unit tests (hard tolerance, same contract as T03)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision,rate_key,rate_value", RATE_PARAMS)
def test_rate_gradient_parity_gemm_vs_eager(
    collision: str, rate_key: str, rate_value: float
) -> None:
    """GEMM backward rate gradient reproduces eager backward (rel_err <= 1e-6)."""
    f0 = _make_non_eq_ic()
    result = _run_rate_gradient_comparison(collision, rate_key, rate_value, f0)
    assert result["pass"], (
        f"{collision}.{rate_key} rate gradient mismatch: "
        f"g_gemm={result['g_gemm']:.6e}, g_eager={result['g_eager']:.6e}, "
        f"rel_err={result['rel_err']:.6e}"
    )


@pytest.mark.parametrize("collision,rate_key,rate_value", RATE_PARAMS)
def test_rate_gradient_nonzero(collision: str, rate_key: str, rate_value: float) -> None:
    """Rate gradient is non-zero for a non-equilibrium IC (harness is live)."""
    f0 = _make_non_eq_ic()
    collide_fn = _eager_collide_with_rate(collision, rate_key, torch.tensor(rate_value, dtype=torch.float64))
    rate = torch.tensor(rate_value, dtype=torch.float64, requires_grad=True)
    collide_fn_rate = _eager_collide_with_rate(collision, rate_key, rate)
    out = differentiable_step(f0, TAU, collide=collide_fn_rate)
    loss = (out ** 2).sum()
    loss.backward()
    assert rate.grad is not None
    assert abs(rate.grad.item()) > 1e-10, (
        f"{collision}.{rate_key} gradient should be non-zero for non-eq IC"
    )


# ---------------------------------------------------------------------------
# Evidence generation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision,rate_key,rate_value", RATE_PARAMS)
def test_rate_gradient_equivalence_evidence(
    collision: str, rate_key: str, rate_value: float, tmp_path: Path
) -> None:
    """Generate evidence JSON for GEMM-vs-eager rate gradient comparison."""
    f0 = _make_non_eq_ic()
    result = _run_rate_gradient_comparison(collision, rate_key, rate_value, f0)

    evidence_path = tmp_path / f"gemm_eager_rate_grad_{collision}_{rate_key}.json"
    with open(evidence_path, "w") as f:
        json.dump(result, f, indent=2)

    assert result["pass"], (
        f"{collision}.{rate_key} rate gradient mismatch: "
        f"rel_err={result['rel_err']:.6e}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
