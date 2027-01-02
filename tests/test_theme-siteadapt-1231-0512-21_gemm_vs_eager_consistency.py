"""T10: numerical consistency between the GEMM common module and the eager path.

Two production collision routes compute the same D2Q9 BGK collision
``f_col = f - (f - feq)/tau`` with different arithmetic:

* eager path  -- ``tensorlbm.solver.collide_bgk``: elementwise macroscopic
  (``macroscopic``) + equilibrium (``equilibrium``) + relaxation.  This is the
  historical default reference route.
* GEMM path   -- ``tensorlbm.gemm_collision.collide_bgk_gemm``: two matrix
  products with exact rational lattice weights.  This is the production
  operator used by the suboff fast path.

The repo already bounds GEMM-vs-GEMM (``gemm_collision`` vs ``gemm_step``,
see ``test_theme-siteadapt-1230-1842-71_gemm_path_consistency.py``) and
fast-path GEMM equivalence, but the **GEMM-vs-eager** edge was unbounded.
This module closes that edge: on identical D2Q9 grids and step counts it
asserts the maximum relative difference stays at or below ``REL_TOL = 1e-10``
(fp64) for three quantities:

1. single-step collision on physical perturbed-equilibrium fields for
   ``tau in {0.6, 1.0, 2.0, 5.0}`` x three perturbation amplitudes;
2. a 50-step periodic uniform-flow mini-simulation (u0 = 0.05 along x,
   tau = 1.0, 24x24) where both arms share the same ``torch.roll`` periodic
   streaming so only the collision operator differs; final-state mass,
   momentum and kinetic energy are compared;
3. a cylinder drag micro-case (D2Q9, bounce-back solid, momentum-flux force
   through a downstream control surface): same grid, same steps, same force
   estimator on both arms; the drag coefficient C_D difference is bounded.

Measured numbers are written, without manual transcription, to
``docs/theme-siteadapt-1231-0512-21_gemm_vs_eager_evidence.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tensorlbm import gemm_collision
from tensorlbm.d2q9 import W_EXACT, C
from tensorlbm.solver import collide_bgk

TASK_KEY = "theme-siteadapt-1231-0512-21"
REL_TOL = 1e-10
EVIDENCE_PATH = (
    Path(__file__).resolve().parents[1] / "docs" / f"{TASK_KEY}_gemm_vs_eager_evidence.json"
)

_TAU_SWEEP = (0.6, 1.0, 2.0, 5.0)
_PERTURBATIONS = (0.01, 0.05, 0.10)
_GRID = (24, 24)
_STEPS = 50
_U0 = (0.05, 0.0)
_TAU_SIM = 1.0
_SEED = 20261231

# Cylinder micro-case.
_CYL_GRID = (40, 80)  # (ny, nx)
_CYL_CENTER = (20, 40)
_CYL_RADIUS = 4
_CYL_STEPS = 2000
_CYL_U0 = (0.05, 0.0)
_CYL_TAU = 1.0


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Max relative difference with a zero-safe denominator."""
    denom = torch.maximum(a.abs(), b.abs())
    denom = torch.clamp_min(denom, 1e-300)
    return float(((a - b).abs() / denom).max().item())


def _feq_d2q9(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Standard-form D2Q9 equilibrium, independent of both production modules.

    ``feq = w [1 + 3(c.u) + 4.5(c.u)^2 - 1.5 u^2]``.  ``rho`` is ``(N,)`` and
    ``u`` is ``(2, N)``; the result is ``(9, N)``.
    """
    c = C.to(dtype=torch.float64)
    w = torch.tensor(W_EXACT, dtype=torch.float64)
    cu = c @ u
    u2 = (u * u).sum(0)
    return w[:, None] * (rho[None, :] + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :])


def _initial_field(grid: tuple[int, int], u0: tuple[float, float], amp: float) -> torch.Tensor:
    """Perturbed-equilibrium D2Q9 populations, direction-first ``(9, ny, nx)`` fp64."""
    ny, nx = grid
    n = ny * nx
    g = torch.Generator().manual_seed(_SEED)
    rho = 1.0 + amp * torch.randn(n, generator=g, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64)[:, None].expand(2, n).contiguous()
    feq = _feq_d2q9(rho, u)
    # Small deterministic non-equilibrium perturbation so the collision is non-trivial.
    f = feq * (1.0 + amp * 0.1 * torch.randn(9, n, generator=g, dtype=torch.float64))
    return f.reshape(9, ny, nx)


def _stream_periodic(f: torch.Tensor) -> torch.Tensor:
    """D2Q9 periodic streaming: ``f_new[i] = roll(f[i], shift=(cy, cx))``."""
    out = torch.empty_like(f)
    for i in range(9):
        out[i] = torch.roll(f[i], shifts=(int(C[i, 1]), int(C[i, 0])), dims=(0, 1))
    return out


def _eager_collide(f: torch.Tensor, tau: float) -> torch.Tensor:
    return collide_bgk(f, tau)


def _gemm_collide(f: torch.Tensor, tau: float) -> torch.Tensor:
    return gemm_collision.collide_bgk_gemm(f, tau, lattice="D2Q9")


def _run_periodic(collide, grid, steps, u0, tau):
    f = _initial_field(grid, u0, 0.01)
    for _ in range(steps):
        f = collide(f, tau)
        f = _stream_periodic(f)
    return f


def _mass_mom_energy(f: torch.Tensor):
    c = C.to(dtype=f.dtype)
    cx = c[:, 0][:, None, None]  # (9, 1, 1)
    cy = c[:, 1][:, None, None]
    mass = f.sum()
    px = (f * cx).sum()
    py = (f * cy).sum()
    rho = f.sum(0)
    rho_safe = rho.clamp_min(1e-12)
    ux = (f * cx).sum(0) / rho_safe
    uy = (f * cy).sum(0) / rho_safe
    ke = 0.5 * (rho * (ux * ux + uy * uy)).sum()
    return float(mass), float(px), float(py), float(ke)


def _opposite_index() -> list[int]:
    opp = []
    for i in range(9):
        for j in range(9):
            if bool(torch.equal(C[i], -C[j])):
                opp.append(j)
                break
    return opp


def _solid_mask(grid, center, radius) -> torch.Tensor:
    ny, nx = grid
    yy, xx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    r2 = (yy - center[0]) ** 2 + (xx - center[1]) ** 2
    return r2 <= radius**2


def _bounce_back(f: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    """Simple bounce-back on a solid mask (direction-first ``f``)."""
    opp = _opposite_index()
    out = f.clone()
    for i in range(9):
        cx, cy = int(C[i, 0]), int(C[i, 1])
        if cx == 0 and cy == 0:
            continue
        # solid nodes whose neighbour in direction i is fluid
        neigh_solid = torch.roll(solid, shifts=(-cy, -cx), dims=(0, 1))
        mask = solid & ~neigh_solid
        if not bool(mask.any()):
            continue
        out[i][mask] = torch.roll(f[opp[i]], shifts=(-cy, -cx), dims=(0, 1))[mask]
    return out


def _cylinder_force_x(f: torch.Tensor, box: tuple[int, int, int, int]) -> float:
    """Drag on the solid via net x-momentum flux through a closed CV.

    ``box = (x_left, x_right, y_bottom, y_top)``.  The momentum-flux tensor is
    ``Pi[j, i] = sum_k c_jk c_ik f_k``; the net x-momentum leaving the CV is
    ``sum_right Pi_xx - sum_left Pi_xx + sum_top Pi_yx - sum_bottom Pi_yx``.
    At steady state the fluid-on-solid drag is the negative of that.
    """
    x0, x1, y0, y1 = box
    c = C.to(dtype=f.dtype)
    cx, cy = c[:, 0], c[:, 1]  # (9,)
    pixx = (f * cx[:, None, None] ** 2).sum(0)  # (ny, nx)
    pixy = (f * (cx * cy)[:, None, None]).sum(0)  # (ny, nx)
    right = pixx[y0 : y1 + 1, x1].sum()
    left = pixx[y0 : y1 + 1, x0].sum()
    top = pixy[y1, x0 : x1 + 1].sum()
    bot = pixy[y0, x0 : x1 + 1].sum()
    net_out = right - left + top - bot
    return float(-net_out)


def _run_cylinder(collide, grid, steps, u0, tau, center, radius):
    ny, nx = grid
    solid = _solid_mask(grid, center, radius)
    n = ny * nx
    g = torch.Generator().manual_seed(_SEED)
    rho = torch.ones(n, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64)[:, None].expand(2, n).contiguous()
    f = _feq_d2q9(rho, u).reshape(9, ny, nx)
    margin = radius + 4
    box = (center[1] - margin, center[1] + margin, center[0] - margin, center[0] + margin)
    for _ in range(steps):
        f = collide(f, tau)
        f = _stream_periodic(f)
        f = _bounce_back(f, solid)
    fx = _cylinder_force_x(f, box)
    d = 2.0 * radius
    cd = fx / (0.5 * 1.0 * u0[0] ** 2 * d)
    return float(cd), float(fx)


def _collect_evidence() -> dict:
    # 1) single-step collision consistency
    single = []
    for tau in _TAU_SWEEP:
        for amp in _PERTURBATIONS:
            f = _initial_field(_GRID, _U0, amp)
            fe = _eager_collide(f, tau)
            fg = _gemm_collide(f, tau)
            single.append(
                {
                    "tau": tau,
                    "amp": amp,
                    "max_rel_diff": _rel_diff(fg, fe),
                    "pass": _rel_diff(fg, fe) <= REL_TOL,
                }
            )
    single_max = max(r["max_rel_diff"] for r in single)

    # 2) 50-step periodic flow: mass / momentum / kinetic energy
    fe = _run_periodic(_eager_collide, _GRID, _STEPS, _U0, _TAU_SIM)
    fg = _run_periodic(_gemm_collide, _GRID, _STEPS, _U0, _TAU_SIM)
    me, px_e, py_e, ke_e = _mass_mom_energy(fe)
    mg, px_g, py_g, ke_g = _mass_mom_energy(fg)
    multi = {
        "mass": {
            "eager": me,
            "gemm": mg,
            "rel_diff": _rel_diff(torch.tensor(me), torch.tensor(mg)),
        },
        "px": {
            "eager": px_e,
            "gemm": px_g,
            "rel_diff": _rel_diff(torch.tensor(px_e), torch.tensor(px_g)),
        },
        "py": {
            "eager": py_e,
            "gemm": py_g,
            "rel_diff": _rel_diff(torch.tensor(py_e), torch.tensor(py_g)),
        },
        "ke": {
            "eager": ke_e,
            "gemm": ke_g,
            "rel_diff": _rel_diff(torch.tensor(ke_e), torch.tensor(ke_g)),
        },
    }
    multi_max = max(v["rel_diff"] for v in multi.values())

    # 3) cylinder C_D
    cd_e, fx_e = _run_cylinder(
        _eager_collide,
        _CYL_GRID,
        _CYL_STEPS,
        _CYL_U0,
        _CYL_TAU,
        _CYL_CENTER,
        _CYL_RADIUS,
    )
    cd_g, fx_g = _run_cylinder(
        _gemm_collide,
        _CYL_GRID,
        _CYL_STEPS,
        _CYL_U0,
        _CYL_TAU,
        _CYL_CENTER,
        _CYL_RADIUS,
    )
    cyl = {
        "cd_eager": cd_e,
        "cd_gemm": cd_g,
        "cd_abs_diff": abs(cd_g - cd_e),
        "fx_eager": fx_e,
        "fx_gemm": fx_g,
        "fx_rel_diff": _rel_diff(torch.tensor(fx_e), torch.tensor(fx_g)),
    }

    return {
        "task_key": TASK_KEY,
        "rel_tol": REL_TOL,
        "single_step": {"rows": single, "max_rel_diff": single_max},
        "periodic_flow": {
            "steps": _STEPS,
            "grid": list(_GRID),
            "metrics": multi,
            "max_rel_diff": multi_max,
        },
        "cylinder": {
            "grid": list(_CYL_GRID),
            "steps": _CYL_STEPS,
            "radius": _CYL_RADIUS,
            "u0": list(_CYL_U0),
            "tau": _CYL_TAU,
            **cyl,
        },
        "all_pass": (single_max <= REL_TOL)
        and (multi_max <= REL_TOL)
        and (cyl["cd_abs_diff"] <= REL_TOL),
    }


def test_single_step_gemm_vs_eager():
    ev = _collect_evidence()
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    assert ev["single_step"]["max_rel_diff"] <= REL_TOL, (
        f"single-step GEMM-vs-eager max rel diff {ev['single_step']['max_rel_diff']:.3e} > {REL_TOL:.1e}"
    )


def test_periodic_flow_gemm_vs_eager():
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    assert ev["periodic_flow"]["max_rel_diff"] <= REL_TOL, (
        f"periodic-flow GEMM-vs-eager max rel diff {ev['periodic_flow']['max_rel_diff']:.3e} > {REL_TOL:.1e}"
    )


def test_cylinder_cd_gemm_vs_eager():
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    assert ev["cylinder"]["cd_abs_diff"] <= REL_TOL, (
        f"cylinder C_D GEMM-vs-eager abs diff {ev['cylinder']['cd_abs_diff']:.3e} > {REL_TOL:.1e}"
    )
    assert ev["all_pass"], f"not all T10 consistency gates passed: {json.dumps(ev['all_pass'])}"
