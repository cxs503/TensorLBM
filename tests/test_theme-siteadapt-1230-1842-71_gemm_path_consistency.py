"""Consistency between the two production GEMM collision paths (verification debt).

Two production paths compute the same D3Q19 BGK collision ``f_col = f - (f - feq)/tau``
with different matrix factorizations:

* ``tensorlbm.gemm_collision.collide_bgk_gemm`` -- used by ``solver.py``;
  ``feq = A @ [rho, J, J*u, J_i u_k]``.
* ``tensorlbm.gemm_step.collide_gemm`` with ``build_mats`` -- used by the
  ``suboff_fast_cpu`` production fast path;
  ``f_col = M @ [f; rho; J; K]`` with ``K = J_i J_k / rho``.

No test previously bounded their numerical difference.  This module runs both
paths on identical D3Q19 grids and step counts and asserts the maximum relative
difference stays at or below ``REL_TOL = 1e-10`` (fp64):

1. single-step collision on physical perturbed-equilibrium fields for
   ``tau in {0.6, 1.0, 2.0, 5.0}`` and three perturbation amplitudes;
2. a 50-step periodic 24^3 mini-simulation (uniform flow u0 = 0.05 along x,
   tau = 1.0) where both paths share the same ``torch.roll`` periodic
   streaming so only the collision operator differs.

The measured numbers are written, without manual transcription, to
``docs/theme-siteadapt-1230-1842-71_gemm_path_consistency_evidence.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tensorlbm import gemm_collision, gemm_step
from tensorlbm.d3q19 import C, W_EXACT64

TASK_KEY = "theme-siteadapt-1230-1842-71"
REL_TOL = 1e-10
EVIDENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / f"{TASK_KEY}_gemm_path_consistency_evidence.json"
)

_TAU_SWEEP = (0.6, 1.0, 2.0, 5.0)
_PERTURBATIONS = (0.01, 0.05, 0.10)
_GRID = (24, 24, 24)
_STEPS = 50
_U0 = (0.05, 0.0, 0.0)
_TAU_SIM = 1.0
_SEED = 20261230


def _feq_d3q19(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Standard-form D3Q19 equilibrium, ``feq = w [1 + 3(c.u) + 4.5(c.u)^2 - 1.5 u^2 + 9 (c_i u_i)(c_j u_j)]``.

    ``rho`` is ``(N,)`` and ``u`` is ``(3, N)``; the result is ``(19, N)``.
    This closed form is written independently of both production modules and
    serves only to build physical initial fields.
    """
    c = C.to(dtype=torch.float64)
    cu = c @ u
    u2 = (u * u).sum(0)
    cross = torch.zeros_like(cu)
    for i in range(3):
        for k in range(i + 1, 3):
            cross = cross + c[:, i, None] * c[:, k, None] * u[i][None, :] * u[k][None, :]
    return W_EXACT64[:, None] * (
        rho[None, :] + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :] + 9.0 * cross
    )


def _initial_field(
    grid: tuple[int, int, int], u0: tuple[float, float, float], amp: float
) -> torch.Tensor:
    """Perturbed-equilibrium D3Q19 populations, direction-first ``(19, nz, ny, nx)`` fp64."""
    nz, ny, nx = grid
    n = nz * ny * nx
    rho = torch.ones(n, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64).repeat_interleave(n)
    u = u.view(3, n)
    feq = _feq_d3q19(rho, u).view(19, nz, ny, nx)
    generator = torch.Generator().manual_seed(_SEED)
    noise = torch.randn(
        19, nz, ny, nx, generator=generator, dtype=torch.float64
    )
    return feq * (1.0 + amp * noise)


def _max_rel_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Return ``(max_abs_diff, max_rel_diff)`` with the relative scale from both operands."""
    abs_diff = float((a - b).abs().max().item())
    scale = max(float(a.abs().max().item()), float(b.abs().max().item()))
    return abs_diff, abs_diff / scale


def _moments(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(rho, J)`` with ``J`` shaped ``(3, nz, ny, nx)``."""
    c = C.to(dtype=torch.float64)
    rho = f.sum(0)
    j = torch.stack([torch.stack([c[q, i] * f[q] for q in range(19)]) for i in range(3)])
    return rho, j


def _roll_periodic(f: torch.Tensor) -> torch.Tensor:
    """Pull streaming on a fully periodic domain: ``out[q] = f[q]`` shifted by ``-c_q``."""
    out = torch.empty_like(f)
    for q in range(f.shape[0]):
        shifts = (-int(C[q, 0]), -int(C[q, 1]), -int(C[q, 2]))
        out[q] = torch.roll(f[q], shifts=shifts, dims=(0, 1, 2))
    return out


def _gemm_step_kernels(tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    p, m = gemm_step.build_mats(tau, np.float64)
    return torch.from_numpy(p), torch.from_numpy(m)


def run_collision_sweep() -> list[dict]:
    """Single-step collision comparison across tau and perturbation amplitude."""
    cases = []
    for tau in _TAU_SWEEP:
        p, m = _gemm_step_kernels(tau)
        for amp in _PERTURBATIONS:
            f = _initial_field(_GRID, _U0, amp)
            fa = gemm_collision.collide_bgk_gemm(f, tau, lattice="D3Q19")
            fb = gemm_step.collide_gemm(f, p, m)
            abs_diff, rel_diff = _max_rel_diff(fa, fb)
            cases.append(
                {
                    "tau": tau,
                    "perturbation": amp,
                    "max_abs_diff": abs_diff,
                    "max_rel_diff": rel_diff,
                    "pass": rel_diff <= REL_TOL,
                }
            )
    return cases


def run_fifty_step_simulation() -> dict:
    """50-step periodic mini-simulation; both paths share the same streaming."""
    f_a = _initial_field(_GRID, _U0, 0.01)
    f_b = f_a.clone()
    p, m = _gemm_step_kernels(_TAU_SIM)
    for _ in range(_STEPS):
        f_a = _roll_periodic(gemm_collision.collide_bgk_gemm(f_a, _TAU_SIM, lattice="D3Q19"))
        f_b = _roll_periodic(gemm_step.collide_gemm(f_b, p, m))

    pop_abs, pop_rel = _max_rel_diff(f_a, f_b)
    rho_a, j_a = _moments(f_a)
    rho_b, j_b = _moments(f_b)
    rho_abs, rho_rel = _max_rel_diff(rho_a, rho_b)
    j_abs, j_rel = _max_rel_diff(j_a, j_b)
    return {
        "grid": list(_GRID),
        "steps": _STEPS,
        "tau": _TAU_SIM,
        "u0": list(_U0),
        "max_abs_diff_population": pop_abs,
        "max_rel_diff_population": pop_rel,
        "max_rel_diff_rho": rho_rel,
        "max_rel_diff_J": j_rel,
        "pass": max(pop_rel, rho_rel, j_rel) <= REL_TOL,
    }


def collect_evidence() -> dict:
    """Run both comparisons and write the evidence JSON (zero manual transcription)."""
    collision_cases = run_collision_sweep()
    sim_case = run_fifty_step_simulation()
    verdict = "PASS" if all(c["pass"] for c in collision_cases) and sim_case["pass"] else "FAIL"
    evidence = {
        "task_key": TASK_KEY,
        "generated_by": Path(__file__).name,
        "rel_tol": REL_TOL,
        "paths": {
            "a": "tensorlbm.gemm_collision.collide_bgk_gemm (solver.py production path)",
            "b": "tensorlbm.gemm_step.collide_gemm + build_mats (suboff_fast_cpu fast path)",
        },
        "collision_cases": collision_cases,
        "fifty_step_case": sim_case,
        "verdict": verdict,
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


def test_collision_paths_agree_within_rel_tol():
    evidence = collect_evidence()
    for case in evidence["collision_cases"]:
        assert case["max_rel_diff"] <= REL_TOL, (
            f"collision paths diverge: tau={case['tau']} amp={case['perturbation']} "
            f"max_rel_diff={case['max_rel_diff']:.3e} > {REL_TOL:.1e}"
        )
    sim = evidence["fifty_step_case"]
    assert sim["max_rel_diff_population"] <= REL_TOL, (
        f"50-step population divergence {sim['max_rel_diff_population']:.3e} > {REL_TOL:.1e}"
    )
    assert sim["max_rel_diff_rho"] <= REL_TOL, (
        f"50-step rho divergence {sim['max_rel_diff_rho']:.3e} > {REL_TOL:.1e}"
    )
    assert sim["max_rel_diff_J"] <= REL_TOL, (
        f"50-step J divergence {sim['max_rel_diff_J']:.3e} > {REL_TOL:.1e}"
    )
    assert evidence["verdict"] == "PASS"


def test_evidence_file_written_and_consistent():
    evidence = collect_evidence()
    on_disk = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    assert on_disk["verdict"] == evidence["verdict"]
    assert on_disk["fifty_step_case"] == evidence["fifty_step_case"]
    assert len(on_disk["collision_cases"]) == len(_TAU_SWEEP) * len(_PERTURBATIONS)
