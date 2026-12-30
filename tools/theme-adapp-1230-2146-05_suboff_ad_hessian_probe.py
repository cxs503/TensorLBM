#!/usr/bin/env python3
"""Second-order (Hessian) curvature probe of the differentiable SUBOFF bare-hull drag objective.

The objective is the production differentiable chain of :mod:`tensorlbm.suboff_ad`
(``SuboffAdGeometry`` -> rest initial field -> ``differentiable_step_gemm`` rollout ->
Ladd momentum-exchange window mean -> ``Cd`` normalised with the graph-connected ``r_over_l``)
parameterised by the four shape parameters that act on the bare hull, expressed as *relative*
variables ``x_i = theta_i / theta0_i`` (``theta0`` = the mother geometry defaults)::

    r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult

What is computed per case ``(L, n_steps, state dtype)``:

* ``J0`` and the gradient ``g`` in ``x``;
* the symmetric Hessian ``H`` in ``x`` by two independent routes:
  - ``hvp``: reverse-over-reverse AD (``create_graph=True`` then ``grad`` of each gradient
    component), exact derivative of the computational graph;
  - ``fd``: central difference of the AD gradient, ``(g(x + h e_j) - g(x - h e_j)) / 2h`` at
    ``h = 1e-4`` and ``h = 5e-5`` (fourth-order Richardson on the two steps);
* the dimensionless spectrum of ``H`` (eigenvalues, condition number, smallest-eigenvalue
  direction, reconstruction error);
* the volume constraint ``V(x) = sum(1 - w)`` second-order data (gradient + Hessian) and the
  spectrum of ``H`` restricted to the tangent space of ``V`` (the optimiser projects steps onto
  ``|V / V0 - 1| <= tol``, so the tangent spectrum is the one an optimiser actually sees);
* an FP32-state / FP64-state comparison of ``H`` (the state is FP32 in production, the SDF ->
  sigmoid map and its backward are FP64 by default) and an FP32 finite-difference step scan that
  locates the usable second-difference step;
* a quadratic-model descent closure for the steepest-descent direction ``d = -g / ||g||``: the
  vertex ``alpha* = ||g|| / (d^T H d)`` predicted by AD is compared with forward-only rollouts
  at several multiples of ``alpha*`` (linear model vs quadratic model vs measured ``J``).

Predeclared acceptance (frozen in this file and in the task registration):

* ``hvp`` vs ``fd`` (FP64 state, ``h = 1e-4``): relative difference ``<= 1e-3`` for every entry
  with ``|H_ij| >= 1e-2`` and absolute difference ``<= 1e-5`` for the smaller entries;
* symmetry ``max |H - H^T| <= 1e-6 * max |H|``;
* ``fp32`` state vs ``fp64`` state Hessian: relative difference ``<= 1e-3`` per entry;
* quadratic-model residual at ``alpha*``: ``|J_measured - J_quadratic| / |J_measured - J0| <= 0.05``.

These are discrete micro-rollout derivative checks on the container scale (``n_steps`` is far
below one flow-through time at the small ``L`` values), not converged drag predictions and not an
engineering acceptance.  Deviation is reported with its reference qualification; the executor
does not declare engineering usability.

Usage::

    PYTHONPATH=src python3 tools/theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py \
        --case-id L12ns32 --L 12 --n-steps 32 --stage all --json results.json
    PYTHONPATH=src python3 tools/theme-adapp-1230-2146-05_suboff_ad_hessian_probe.py \
        --check --json results.json --markdown report.md
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_cad import SuboffConfig

TASK_KEY = "theme-adapp-1230-2146-05"
SCHEMA = "tensorlbm.suboff_ad_hessian_probe/v1"

ACTIVE_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
_MOTHER = SuboffConfig()
THETA0 = tuple(float(getattr(_MOTHER, name)) for name in ACTIVE_PARAMS)

EPSILON = 0.5
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0

H64 = 1.0e-4
H64_HALF = 5.0e-5
FD32_STEPS = (3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2)
EIG_CHECK_STEPS = (2.0e-2, 4.0e-2)
EPS32 = float(torch.finfo(torch.float32).eps)
DESCENT_MULTIPLES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
BOX_MULTIPLES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
BOX_BOUND = 0.10  # relative parameter box bound of the shape-optimisation driver

TOL = {
    "hvp_fd_rel": 1.0e-3,
    "hvp_fd_abs_floor": 1.0e-2,
    "hvp_fd_abs": 1.0e-5,
    "symmetry_rel": 1.0e-6,
    "dtype_rel": 1.0e-3,
    "quadratic_residual": 5.0e-2,
    "eig_reconstruction_rel": 1.0e-10,
}


# --------------------------------------------------------------------------- #
# objective and derivatives
# --------------------------------------------------------------------------- #
def case_config(L: float, n_steps: int, state_dtype: str) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=float(L),
        n_steps=int(n_steps),
        re=RE,
        u_in=U_IN,
        rho0=RHO0,
        epsilon=EPSILON,
        probe_start=0,
        init="rest",
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=True,
        wall_method="free-slip",
        device="cpu",
        dtype=state_dtype,
        backward_precision="float64",
    )


def _mults(x: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: THETA0[i] * x[i] for i, name in enumerate(ACTIVE_PARAMS)}


def drag_objective(x: Sequence[torch.Tensor], cfg: SuboffAdConfig, n_steps: int) -> torch.Tensor:
    """``Cd`` of the bare hull as a function of the relative shape variables ``x``."""
    geom = SuboffAdGeometry(
        cfg.grid, _mults(x), epsilon=cfg.epsilon, device="cpu", dtype=torch.float64
    )
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=n_steps)
    return suboff_drag_loss(run, cfg)


def volume_objective(x: Sequence[torch.Tensor], cfg: SuboffAdConfig) -> torch.Tensor:
    """Displaced volume ``V = sum(1 - w)`` (cells) of the fluid weight the solver sees."""
    geom = SuboffAdGeometry(
        cfg.grid, _mults(x), epsilon=cfg.epsilon, device="cpu", dtype=torch.float64
    )
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device="cpu")
    return (1.0 - w).sum()


def _x0() -> torch.Tensor:
    return torch.ones(len(ACTIVE_PARAMS), dtype=torch.float64, requires_grad=True)


def grad_and_hessian(
    cfg: SuboffAdConfig, n_steps: int
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """``J0``, gradient ``g`` and Hessian ``H`` (both in ``x``) by reverse-over-reverse AD."""
    x = _x0()
    value = drag_objective(tuple(x[i] for i in range(len(ACTIVE_PARAMS))), cfg, n_steps)
    g, = torch.autograd.grad(value, x, create_graph=True)
    rows = []
    for j in range(len(ACTIVE_PARAMS)):
        row, = torch.autograd.grad(
            g[j], x, retain_graph=(j < len(ACTIVE_PARAMS) - 1), allow_unused=False
        )
        rows.append(row.detach().clone())
    hess = torch.stack(rows)
    return float(value.detach()), g.detach().clone(), hess


def grad_only(cfg: SuboffAdConfig, n_steps: int, shift: torch.Tensor | None = None) -> torch.Tensor:
    x = _x0()
    with torch.no_grad():
        if shift is not None:
            x = x + shift.to(dtype=x.dtype)
    x = x.detach().clone().requires_grad_(True)
    value = drag_objective(tuple(x[i] for i in range(len(ACTIVE_PARAMS))), cfg, n_steps)
    g, = torch.autograd.grad(value, x)
    return g.detach()


def forward_only(cfg: SuboffAdConfig, n_steps: int, shift: torch.Tensor) -> float:
    x = (_x0().detach() + shift).detach()
    with torch.no_grad():
        value = drag_objective(tuple(x[i] for i in range(len(ACTIVE_PARAMS))), cfg, n_steps)
    return float(value)


def fd_hessian(cfg: SuboffAdConfig, n_steps: int, h: float, base_grad: torch.Tensor | None = None) -> torch.Tensor:
    """Central difference of the AD gradient (the function differentiated stays differentiable)."""
    n = len(ACTIVE_PARAMS)
    hess = torch.zeros(n, n, dtype=torch.float64)
    for j in range(n):
        step = torch.zeros(n, dtype=torch.float64)
        step[j] = h
        hess[:, j] = (grad_only(cfg, n_steps, step) - grad_only(cfg, n_steps, -step)) / (2.0 * h)
    return hess


def richardson(fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
    """Fourth-order Richardson combination of two central differences (ratio 2)."""
    return (4.0 * fine - coarse) / 3.0


def volume_second_order(cfg: SuboffAdConfig) -> tuple[float, torch.Tensor, torch.Tensor]:
    """``V0``, ``dV/dx`` and ``d2V/dx2`` of the displaced volume (no rollout needed)."""
    x = _x0()
    value = volume_objective(tuple(x[i] for i in range(len(ACTIVE_PARAMS))), cfg)
    g, = torch.autograd.grad(value, x, create_graph=True)
    rows = []
    for j in range(len(ACTIVE_PARAMS)):
        row, = torch.autograd.grad(
            g[j], x, retain_graph=(j < len(ACTIVE_PARAMS) - 1), allow_unused=False
        )
        rows.append(row.detach().clone())
    return float(value.detach()), g.detach().clone(), torch.stack(rows)


# --------------------------------------------------------------------------- #
# derived quantities (recomputed by ``--check`` from the stored raw numbers)
# --------------------------------------------------------------------------- #
def spectrum(hess: torch.Tensor) -> dict[str, Any]:
    hess = torch.as_tensor(hess, dtype=torch.float64)
    sym = 0.5 * (hess + hess.T)
    values, vectors = torch.linalg.eigh(sym)
    ordered = vectors.flip(1)
    values = values.flip(0)
    recon = ordered @ torch.diag(values) @ ordered.T
    scale = max(float(hess.abs().max()), 1e-300)
    abs_values = values.abs()
    cond = float(abs_values.max() / abs_values.min()) if float(abs_values.min()) > 0.0 else float("inf")
    return {
        "eigenvalues": [float(v) for v in values],
        "eigenvectors": [[float(c) for c in col] for col in ordered.T],
        "condition_number": cond,
        "lambda_min": float(values[-1]),
        "lambda_max": float(values[0]),
        "min_eigenvector": [float(c) for c in ordered[:, -1]],
        "reconstruction_rel_fro": float(
            torch.linalg.norm(recon - sym) / max(float(torch.linalg.norm(sym)), 1e-300)
        ),
        "symmetry_rel": float((hess - hess.T).abs().max() / scale),
    }


def tangent_spectrum(hess: torch.Tensor, vol_grad: torch.Tensor) -> dict[str, Any]:
    """Spectrum of ``P H P`` with ``P`` the orthogonal projector off the volume normal.

    ``P H P`` has one zero eigenvalue along the volume normal; the remaining three are the
    curvatures an optimiser sees inside the linearised volume-preserving tangent space.
    """
    hess = torch.as_tensor(hess, dtype=torch.float64)
    n = torch.as_tensor(vol_grad, dtype=torch.float64)
    norm = float(torch.linalg.norm(n))
    if norm == 0.0:
        raise ValueError("volume gradient is zero; tangent space undefined")
    unit = n / norm
    proj = torch.eye(n.numel(), dtype=torch.float64) - torch.outer(unit, unit)
    restricted = proj @ (0.5 * (hess + hess.T)) @ proj
    values, vectors = torch.linalg.eigh(0.5 * (restricted + restricted.T))
    order = torch.argsort(values.abs(), descending=True)
    values = values[order]
    vectors = vectors[:, order]
    null_index = int(torch.argmin(values.abs()))
    tangent = [k for k in range(values.numel()) if k != null_index]
    tangent_values = [float(values[k]) for k in tangent]
    abs_tangent = [abs(v) for v in tangent_values]
    weakest = tangent[int(abs_tangent.index(min(abs_tangent)))] if tangent else None
    strongest = tangent[int(abs_tangent.index(max(abs_tangent)))] if tangent else None
    return {
        "projector_trace": float(proj.trace()),
        "restricted_eigenvalues": [float(v) for v in values],
        "restricted_eigenvectors": [[float(c) for c in vectors[:, k]] for k in range(values.numel())],
        "tangent_eigenvalues": tangent_values,
        "null_direction": [float(c) for c in vectors[:, null_index]],
        "condition_number_tangent": (
            max(abs_tangent) / min(abs_tangent) if abs_tangent and min(abs_tangent) > 0.0 else float("inf")
        ),
        "smallest_tangent_eigenvalue": float(values[weakest]) if weakest is not None else 0.0,
        "smallest_tangent_eigenvector": [float(c) for c in vectors[:, weakest]] if weakest is not None else None,
        "largest_tangent_eigenvector": [float(c) for c in vectors[:, strongest]] if strongest is not None else None,
        "diagonal_curvature_ratio": float(
            hess.diag().abs().max() / max(float(hess.diag().abs().min()), 1e-300)
        ),
    }


def descent_direction(grad: Sequence[float]) -> torch.Tensor:
    g = torch.as_tensor(grad, dtype=torch.float64)
    norm = float(torch.linalg.norm(g))
    if norm == 0.0:
        raise ValueError("gradient is zero; descent direction undefined")
    return -g / norm


def quadratic_vertex(grad: torch.Tensor, hess: torch.Tensor, direction: torch.Tensor) -> float:
    """``alpha* = -(g . d) / (d^T H d)`` of the quadratic model along *direction*."""
    gd = float(grad @ direction)
    dhd = float(direction @ hess @ direction)
    if dhd == 0.0 or gd == 0.0:
        raise ValueError("degenerate quadratic model (g.d or d^T H d is zero)")
    return -gd / dhd


def model_values(
    j0: float, grad: torch.Tensor, hess: torch.Tensor, direction: torch.Tensor, alpha: float
) -> dict[str, float]:
    gd = float(grad @ direction)
    dhd = float(direction @ hess @ direction)
    return {
        "linear": j0 + alpha * gd,
        "quadratic": j0 + alpha * gd + 0.5 * alpha * alpha * dhd,
    }


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def stage_grad_hess(case: dict[str, Any]) -> None:
    cfg = case_config(case["L"], case["n_steps"], case["state_dtype"])
    t0 = time.perf_counter()
    j0, g, hess = grad_and_hessian(cfg, case["n_steps"])
    case["J0"] = j0
    case["grad"] = [float(v) for v in g]
    case["hessian_hvp"] = [[float(v) for v in row] for row in hess]
    case["t_grad_hess_s"] = time.perf_counter() - t0
    case["theta0"] = {name: THETA0[i] for i, name in enumerate(ACTIVE_PARAMS)}


def stage_ref_fp64(case: dict[str, Any]) -> None:
    cfg64 = case_config(case["L"], case["n_steps"], "float64")
    ref: dict[str, Any] = {}
    t0 = time.perf_counter()
    coarse = fd_hessian(cfg64, case["n_steps"], H64)
    ref["h"] = H64
    ref["hessian_fd64"] = [[float(v) for v in row] for row in coarse]
    t1 = time.perf_counter()
    fine = fd_hessian(cfg64, case["n_steps"], H64_HALF)
    ref["h_half"] = H64_HALF
    ref["hessian_fd64_half"] = [[float(v) for v in row] for row in fine]
    ref["hessian_fd64_richardson"] = [[float(v) for v in row] for row in richardson(fine, coarse)]
    ref["t_fd_s"] = time.perf_counter() - t0
    ref["t_fd_half_s"] = time.perf_counter() - t1
    # reference-state HVP (fp64 state) so the dtype comparison has both routes in double
    t2 = time.perf_counter()
    j0, g, hess = grad_and_hessian(cfg64, case["n_steps"])
    ref["J0_fp64state"] = j0
    ref["grad_fp64state"] = [float(v) for v in g]
    ref["hessian_hvp_fp64state"] = [[float(v) for v in row] for row in hess]
    ref["t_hvp_fp64state_s"] = time.perf_counter() - t2
    case["ref64"] = ref


def stage_fd32_scan(case: dict[str, Any]) -> None:
    cfg = case_config(case["L"], case["n_steps"], case["state_dtype"])
    rows = []
    for h in FD32_STEPS:
        t0 = time.perf_counter()
        hess = fd_hessian(cfg, case["n_steps"], h)
        rows.append(
            {
                "h": h,
                "hessian": [[float(v) for v in row] for row in hess],
                "t_s": time.perf_counter() - t0,
            }
        )
    case["fd_scan"] = rows


def stage_constraint(case: dict[str, Any]) -> None:
    cfg = case_config(case["L"], case["n_steps"], case["state_dtype"])
    v0, gv, hv = volume_second_order(cfg)
    case["volume"] = {
        "V0": v0,
        "grad": [float(v) for v in gv],
        "hessian": [[float(v) for v in row] for row in hv],
    }


def stage_descent(case: dict[str, Any]) -> None:
    cfg = case_config(case["L"], case["n_steps"], case["state_dtype"])
    j0 = float(case["J0"])
    g = torch.as_tensor(case["grad"], dtype=torch.float64)
    hess = torch.as_tensor(case["hessian_hvp"], dtype=torch.float64)
    direction = descent_direction(g)
    alpha_star = quadratic_vertex(g, hess, direction)
    rows = []
    for mult in DESCENT_MULTIPLES:
        alpha = mult * alpha_star
        measured = forward_only(cfg, case["n_steps"], alpha * direction)
        model = model_values(j0, g, hess, direction, alpha)
        rows.append(
            {
                "multiple": mult,
                "alpha": alpha,
                "J_measured": measured,
                "J_linear_model": model["linear"],
                "J_quadratic_model": model["quadratic"],
                "measured_drop": measured - j0,
                "linear_drop": model["linear"] - j0,
                "quadratic_drop": model["quadratic"] - j0,
            }
        )
    alpha_box = BOX_BOUND / float(direction.abs().max())
    box_rows = []
    for mult in BOX_MULTIPLES:
        alpha = mult * alpha_box
        measured = forward_only(cfg, case["n_steps"], alpha * direction)
        model = model_values(j0, g, hess, direction, alpha)
        box_rows.append(
            {
                "multiple": mult,
                "alpha": alpha,
                "J_measured": measured,
                "J_linear_model": model["linear"],
                "J_quadratic_model": model["quadratic"],
                "measured_drop": measured - j0,
                "linear_drop": model["linear"] - j0,
                "quadratic_drop": model["quadratic"] - j0,
            }
        )
    case["descent"] = {
        "direction": [float(v) for v in direction],
        "alpha_star": alpha_star,
        "alpha_box": alpha_box,
        "box_bound": BOX_BOUND,
        "alpha_star_over_alpha_box": alpha_star / alpha_box,
        "g_dot_d": float(g @ direction),
        "dHd": float(direction @ hess @ direction),
        "grad_norm": float(torch.linalg.norm(g)),
        "rows": rows,
        "box_rows": box_rows,
    }


def stage_eig_check(case: dict[str, Any]) -> None:
    """Forward-only second differences along each Hessian eigenvector."""
    cfg = case_config(case["L"], case["n_steps"], case["state_dtype"])
    hess = torch.as_tensor(case["hessian_hvp"], dtype=torch.float64)
    spec = spectrum(hess)
    j0 = float(case["J0"])
    vectors = [torch.as_tensor(v, dtype=torch.float64) for v in spec["eigenvectors"]]
    rows = []
    for h in EIG_CHECK_STEPS:
        kappas = []
        for vec in vectors:
            plus = forward_only(cfg, case["n_steps"], h * vec)
            minus = forward_only(cfg, case["n_steps"], -h * vec)
            kappas.append((plus - 2.0 * j0 + minus) / (h * h))
        rows.append({"h": h, "second_differences": kappas})
    case["eig_check"] = {
        "eigenvalues_hvp": spec["eigenvalues"],
        "rows": rows,
        "noise_floor": {f"{h:g}": 8.0 * EPS32 * abs(j0) / (h * h) for h in EIG_CHECK_STEPS},
    }


def stage_eig_check_fp64(case: dict[str, Any]) -> None:
    """Same forward-only second differences with an FP64-state rollout (noise discrimination)."""
    cfg = case_config(case["L"], case["n_steps"], "float64")
    hess = torch.as_tensor(case["hessian_hvp"], dtype=torch.float64)
    spec = spectrum(hess)
    j0 = float(case["J0"])
    vectors = [torch.as_tensor(v, dtype=torch.float64) for v in spec["eigenvectors"]]
    rows = []
    for h in EIG_CHECK_STEPS:
        kappas = []
        for vec in vectors:
            plus = forward_only(cfg, case["n_steps"], h * vec)
            minus = forward_only(cfg, case["n_steps"], -h * vec)
            kappas.append((plus - 2.0 * j0 + minus) / (h * h))
        rows.append({"h": h, "second_differences": kappas})
    case["eig_check64"] = {"eigenvalues_hvp": spec["eigenvalues"], "rows": rows}


def stage_dir_fd(case: dict[str, Any]) -> None:
    """Directional curvature along the smallest-eigenvalue direction from central FD of the grad."""
    hess = torch.as_tensor(case["hessian_hvp"], dtype=torch.float64)
    spec = spectrum(hess)
    direction = torch.as_tensor(spec["min_eigenvector"], dtype=torch.float64)
    out: dict[str, Any] = {
        "direction": [float(v) for v in direction],
        "lambda_min_hvp": spec["lambda_min"],
        "h": H64,
        "by_state": {},
    }
    for state in ("float64", "float32"):
        cfg = case_config(case["L"], case["n_steps"], state)
        step = H64 * direction
        gp = grad_only(cfg, case["n_steps"], step)
        gm = grad_only(cfg, case["n_steps"], -step)
        out["by_state"][state] = float((gp - gm) @ direction / (2.0 * H64))
    case["dir_fd"] = out


STAGES = {
    "eig_check": stage_eig_check,
    "eig_check_fp64": stage_eig_check_fp64,
    "dir_fd": stage_dir_fd,
    "grad_hess": stage_grad_hess,
    "ref_fp64": stage_ref_fp64,
    "fd32_scan": stage_fd32_scan,
    "constraint": stage_constraint,
    "descent": stage_descent,
}


# --------------------------------------------------------------------------- #
# check / report
# --------------------------------------------------------------------------- #
PREDECLARED_KINDS = {
    "symmetry",
    "eig_reconstruction",
    "hvp_vs_fd",
    "state_dtype",
    "quadratic_residual_at_vertex",
}


def _check(case_id: str, name: str, value: float, threshold: float, passed: bool, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"{case_id}:{name}",
        "case_id": case_id,
        "name": name,
        "kind": "predeclared" if name in PREDECLARED_KINDS else "diagnostic",
        "value": value,
        "threshold": threshold,
        "passed": passed,
        **extra,
    }


def _rel_or_abs(actual: float, reference: float) -> tuple[float, bool]:
    diff = abs(actual - reference)
    if abs(reference) >= TOL["hvp_fd_abs_floor"]:
        rel = diff / abs(reference)
        return rel, rel <= TOL["hvp_fd_rel"]
    return diff, diff <= TOL["hvp_fd_abs"]


def _mat_max_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    diff = (a - b).abs()
    idx = int(diff.argmax())
    i, j = divmod(idx, diff.shape[1])
    return float(diff.max()), float(abs(float(b[i, j])))


def evaluate(json_payload: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    cases_out: dict[str, Any] = {}

    for case_id in sorted(json_payload.get("cases", {})):
        case = json_payload["cases"][case_id]
        out: dict[str, Any] = {"L": case.get("L"), "n_steps": case.get("n_steps")}
        hess = torch.as_tensor(case["hessian_hvp"], dtype=torch.float64)
        grad = torch.as_tensor(case["grad"], dtype=torch.float64)
        j0 = float(case["J0"])

        spec = spectrum(hess)
        out["J0"] = j0
        out["grad"] = [float(v) for v in grad]
        out["grad_l2"] = float(torch.linalg.norm(grad))
        out["hessian_diag"] = [float(hess[i, i]) for i in range(hess.shape[0])]
        out["hessian_max_abs"] = float(hess.abs().max())
        out["spectrum"] = spec

        checks.append(
            _check(
                case_id,
                "symmetry",
                spec["symmetry_rel"],
                TOL["symmetry_rel"],
                spec["symmetry_rel"] <= TOL["symmetry_rel"],
            )
        )
        checks.append(
            _check(
                case_id,
                "eig_reconstruction",
                spec["reconstruction_rel_fro"],
                TOL["eig_reconstruction_rel"],
                spec["reconstruction_rel_fro"] <= TOL["eig_reconstruction_rel"],
            )
        )

        ref = case.get("ref64")
        if ref:
            fd = torch.as_tensor(ref["hessian_fd64"], dtype=torch.float64)
            fd_half = torch.as_tensor(ref["hessian_fd64_half"], dtype=torch.float64)
            rich = richardson(fd_half, fd)
            entries = []
            worst = 0.0
            for i in range(hess.shape[0]):
                for j in range(hess.shape[1]):
                    ref_value = float(rich[i, j])
                    value, ok = _rel_or_abs(float(hess[i, j]), ref_value)
                    entries.append(
                        {
                            "i": i,
                            "j": j,
                            "hvp": float(hess[i, j]),
                            "fd_richardson": ref_value,
                            "fd_h": float(fd[i, j]),
                            "fd_half": float(fd_half[i, j]),
                            "error": value,
                            "compared_relative": abs(ref_value) >= TOL["hvp_fd_abs_floor"],
                            "passed": ok,
                        }
                    )
                    worst = max(worst, value if abs(ref_value) >= TOL["hvp_fd_abs_floor"] else 0.0)
            out["hvp_vs_fd"] = {"entries": entries, "worst_relative": worst}
            checks.append(
                _check(
                    case_id,
                    "hvp_vs_fd",
                    worst,
                    TOL["hvp_fd_rel"],
                    all(e["passed"] for e in entries),
                    relative_entries=sum(1 for e in entries if e["compared_relative"]),
                    absolute_entries=sum(1 for e in entries if not e["compared_relative"]),
                )
            )
            hess64 = torch.as_tensor(ref["hessian_hvp_fp64state"], dtype=torch.float64)
            max_diff, ref_abs = _mat_max_diff(hess64, hess)
            rel = max_diff / max(float(hess.abs().abs().max()), 1e-300)
            out["dtype_comparison"] = {
                "max_abs_diff": max_diff,
                "max_relative_to_max_abs_hvp": rel,
                "entrywise": [
                    {
                        "i": i,
                        "j": j,
                        "fp32state": float(hess[i, j]),
                        "fp64state": float(hess64[i, j]),
                        "rel": abs(float(hess[i, j] - hess64[i, j]))
                        / max(abs(float(hess64[i, j])), TOL["hvp_fd_abs_floor"]),
                    }
                    for i in range(hess.shape[0])
                    for j in range(hess.shape[1])
                ],
            }
            checks.append(
                _check(case_id, "state_dtype", rel, TOL["dtype_rel"], rel <= TOL["dtype_rel"])
            )

        scan = case.get("fd_scan")
        if scan:
            ref_hess = torch.as_tensor(
                (ref or {}).get("hessian_hvp_fp64state", case["hessian_hvp"]), dtype=torch.float64
            )
            rows = []
            for row in scan:
                cand = torch.as_tensor(row["hessian"], dtype=torch.float64)
                max_diff, _ = _mat_max_diff(cand, ref_hess)
                scale = max(float(ref_hess.abs().max()), 1e-300)
                rows.append({"h": row["h"], "max_abs_diff": max_diff, "relative": max_diff / scale})
            out["fd_scan"] = rows

        eig64 = case.get("eig_check64")
        if eig64:
            rows64 = []
            for row in eig64["rows"]:
                rows64.append(
                    {
                        "h": float(row["h"]),
                        "entries": [
                            {
                                "index": k,
                                "lambda_hvp": float(eig64["eigenvalues_hvp"][k]),
                                "second_difference": float(kappa),
                            }
                            for k, kappa in enumerate(row["second_differences"])
                        ],
                    }
                )
            out["eig_check64"] = rows64

        dir_fd = case.get("dir_fd")
        if dir_fd:
            lam = float(dir_fd["lambda_min_hvp"])
            value, ok = _rel_or_abs(float(dir_fd["by_state"]["float64"]), lam)
            out["dir_fd"] = {
                "lambda_min_hvp": lam,
                "k_fp64state": float(dir_fd["by_state"]["float64"]),
                "k_fp32state": float(dir_fd["by_state"]["float32"]),
                "error_fp64state": value,
                "h": float(dir_fd["h"]),
                "direction": dir_fd["direction"],
            }
            checks.append(
                _check(
                    case_id,
                    "dir_fd_lambda_min",
                    value,
                    TOL["hvp_fd_rel"] if abs(lam) >= TOL["hvp_fd_abs_floor"] else TOL["hvp_fd_abs"],
                    ok,
                )
            )

        eig_check = case.get("eig_check")
        if eig_check:
            lam = eig_check["eigenvalues_hvp"]
            rows_out = []
            for row in eig_check["rows"]:
                h = float(row["h"])
                floor = 8.0 * EPS32 * abs(j0) / (h * h)
                entries = []
                for k, kappa in enumerate(row["second_differences"]):
                    ref_value = float(lam[k])
                    tol_k = max(0.01 * abs(ref_value), 4.0 * floor)
                    entries.append(
                        {
                            "index": k,
                            "lambda_hvp": ref_value,
                            "second_difference": float(kappa),
                            "diff": abs(float(kappa) - ref_value),
                            "tolerance": tol_k,
                            "passed": abs(float(kappa) - ref_value) <= tol_k,
                        }
                    )
                rows_out.append({"h": h, "noise_floor": floor, "entries": entries})
            out["eig_check"] = rows_out
            for row in rows_out:
                checks.append(
                    _check(
                        case_id,
                        f"eig_check_h{row['h']:g}",
                        max(e["diff"] for e in row["entries"]),
                        min(e["tolerance"] for e in row["entries"]),
                        all(e["passed"] for e in row["entries"]),
                    )
                )

        vol = case.get("volume")
        if vol:
            hv = torch.as_tensor(vol["hessian"], dtype=torch.float64)
            gv = torch.as_tensor(vol["grad"], dtype=torch.float64)
            out["volume"] = {
                "V0": vol["V0"],
                "grad": [float(v) for v in gv],
                "grad_l2": float(torch.linalg.norm(gv)),
                "hessian_max_abs": float(hv.abs().max()),
                "tangent": tangent_spectrum(hess, gv),
            }

        descent = case.get("descent")
        if descent:
            direction = torch.as_tensor(descent["direction"], dtype=torch.float64)
            alpha_star = quadratic_vertex(grad, hess, direction)
            rows = []
            best = None
            for row in descent["rows"]:
                alpha = row["alpha"]
                model = model_values(j0, grad, hess, direction, alpha)
                measured = float(row["J_measured"])
                denom = abs(measured - j0)
                resid = abs(measured - model["quadratic"]) / denom if denom > 0 else float("inf")
                rows.append(
                    {
                        "multiple": row["multiple"],
                        "alpha": alpha,
                        "J_measured": measured,
                        "measured_drop": measured - j0,
                        "linear_drop": model["linear"] - j0,
                        "quadratic_drop": model["quadratic"] - j0,
                        "quadratic_residual": resid,
                        "linear_vs_measured_rel": abs(model["linear"] - measured) / denom
                        if denom > 0
                        else float("inf"),
                    }
                )
                if best is None or measured < best["J_measured"]:
                    best = rows[-1]
            star_row = next(
                (r for r in rows if abs(r["multiple"] - 1.0) < 1e-12), None
            )
            box_rows_out = []
            box_best = None
            for row in descent.get("box_rows", []):
                alpha = row["alpha"]
                model = model_values(j0, grad, hess, direction, alpha)
                measured = float(row["J_measured"])
                denom = abs(measured - j0)
                resid = abs(measured - model["quadratic"]) / denom if denom > 0 else float("inf")
                entry = {
                    "multiple": row["multiple"],
                    "alpha": alpha,
                    "J_measured": measured,
                    "measured_drop": measured - j0,
                    "linear_drop": model["linear"] - j0,
                    "quadratic_drop": model["quadratic"] - j0,
                    "quadratic_residual": resid,
                    "linear_vs_measured_rel": abs(model["linear"] - measured) / denom
                    if denom > 0
                    else float("inf"),
                }
                box_rows_out.append(entry)
                if box_best is None or measured < box_best["J_measured"]:
                    box_best = entry
            box_at_bound = next(
                (r for r in box_rows_out if abs(r["multiple"] - 1.0) < 1e-12), None
            )
            out["descent"] = {
                "alpha_box_recomputed": (
                    float(descent["box_bound"]) / float(direction.abs().max())
                    if "box_bound" in descent
                    else None
                ),
                "box_rows": box_rows_out,
                "box_best_row": box_best,
                "box_at_bound": box_at_bound,
                "alpha_star_recomputed": alpha_star,
                "alpha_star_stored": descent.get("alpha_star"),
                "grad_norm": float(torch.linalg.norm(grad)),
                "dHd": float(direction @ hess @ direction),
                "direction": [float(v) for v in direction],
                "rows": rows,
                "best_row": best,
                "at_alpha_star": star_row,
            }
            valid_mult = 0.0
            for row in box_rows_out:
                if row["quadratic_residual"] <= TOL["quadratic_residual"]:
                    valid_mult = row["multiple"]
            out["descent"]["largest_box_multiple_within_tolerance"] = valid_mult
            out["descent"]["box_bound_residual"] = (
                box_at_bound["quadratic_residual"] if box_at_bound is not None else None
            )
            if star_row is not None:
                checks.append(
                    _check(
                        case_id,
                        "quadratic_residual_at_vertex",
                        star_row["quadratic_residual"],
                        TOL["quadratic_residual"],
                        star_row["quadratic_residual"] <= TOL["quadratic_residual"],
                    )
                )
        cases_out[case_id] = out

    predeclared = [c for c in checks if c["kind"] == "predeclared"]
    diagnostic = [c for c in checks if c["kind"] == "diagnostic"]
    verdict = {
        "task_key": TASK_KEY,
        "schema": SCHEMA,
        "tolerances": TOL,
        "cases": cases_out,
        "checks": checks,
        "summary": {
            "checks_total": len(checks),
            "predeclared_total": len(predeclared),
            "predeclared_passed": sum(1 for c in predeclared if c["passed"]),
            "predeclared_failed": [c["id"] for c in predeclared if not c["passed"]],
            "diagnostic_total": len(diagnostic),
            "diagnostic_passed": sum(1 for c in diagnostic if c["passed"]),
            "diagnostic_failed": [c["id"] for c in diagnostic if not c["passed"]],
            "all_predeclared_passed": all(c["passed"] for c in predeclared) if predeclared else False,
        },
        "all_passed": all(c["passed"] for c in checks) if checks else False,
    }
    return verdict


def _fmt(value: Any, spec: str = ".6g") -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "inf" if value > 0 else "nan"
        return format(value, spec)
    return str(value)


def markdown_report(verdict: dict[str, Any], raw: dict[str, Any]) -> str:
    lines = [
        f"# SUBOFF differentiable drag objective: second-order curvature probe ({TASK_KEY})",
        "",
        "## 1. What was computed",
        "",
        "Objective: `tensorlbm.suboff_ad` bare-hull chain (SDF -> sigmoid weight, FP64 map and",
        "backward; rest initial field; `differentiable_step_gemm` rollout from the rest field;",
        "Ladd momentum-exchange window mean; `Cd = fx / (0.5 rho0 u_in^2 pi D L)` with the",
        f"graph-connected `r_over_l`).  Parameters: relative variables `x = theta / theta0` of",
        f"`{', '.join(ACTIVE_PARAMS)}` (mother defaults `theta0 = "
        + ", ".join(f"{n}={_fmt(THETA0[i], '.6g')}" for i, n in enumerate(ACTIVE_PARAMS))
        + "`).",
        "",
        "Hessian in `x` by two independent routes: reverse-over-reverse AD (HVP) and central",
        f"difference of the AD gradient at `h = {H64:g}` and `h = {H64_HALF:g}` (Richardson).",
        "These are discrete micro-rollout derivative checks (`n_steps` well below one flow-through",
        "time at these `L` values); the `J` values are transients, not converged drag coefficients.",
        "",
        "## 2. Predeclared tolerance and outcome",
        "",
        "| gate | kind | threshold | observed | result |",
        "|---|---|---:|---:|---|",
    ]
    for c in verdict["checks"]:
        lines.append(
            f"| `{c['id']}` | {c['kind']} | {_fmt(c['threshold'])} | {_fmt(c['value'])} | "
            f"{'PASS' if c['passed'] else 'FAIL'} |"
        )
    sm = verdict["summary"]
    lines += [
        "",
        f"predeclared gates: {sm['predeclared_passed']}/{sm['predeclared_total']} passed; "
        f"failed: {', '.join(sm['predeclared_failed']) or 'none'}.  "
        f"diagnostic probes: {sm['diagnostic_passed']}/{sm['diagnostic_total']} passed.",
    ]
    lines += ["", "## 3. Per-case results", ""]
    lines += [
        "| case | L | n_steps | J0 | ||g|| | max abs H | lambda_max | lambda_min | cond |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case_id, out in verdict["cases"].items():
        spec = out["spectrum"]
        lines.append(
            "| {cid} | {L} | {ns} | {j0} | {g} | {hm} | {lmax} | {lmin} | {cond} |".format(
                cid=case_id,
                L=_fmt(out["L"]),
                ns=out["n_steps"],
                j0=_fmt(out["J0"]),
                g=_fmt(out["grad_l2"]),
                hm=_fmt(out["hessian_max_abs"]),
                lmax=_fmt(spec["lambda_max"]),
                lmin=_fmt(spec["lambda_min"]),
                cond=_fmt(spec["condition_number"], ".4g"),
            )
        )
    lines += ["", "### Hessian (HVP, FP32 state)", ""]
    for case_id, out in verdict["cases"].items():
        raw_hess = raw["cases"][case_id]["hessian_hvp"]
        lines.append(f"`{case_id}` (diagonal {', '.join(_fmt(v, '.3f') for v in out['hessian_diag'])})")
        lines.append("")
        lines.append("```")
        for row in raw_hess:
            lines.append("  ".join(f"{v: .4f}" for v in row))
        lines.append("```")
        lines.append("")
    lines += ["## 4. HVP (AD) versus finite difference of the AD gradient", ""]
    for case_id, out in verdict["cases"].items():
        if "hvp_vs_fd" not in out:
            continue
        lines += [
            f"`{case_id}` worst relative difference {_fmt(out['hvp_vs_fd']['worst_relative'])} "
            f"({sum(1 for e in out['hvp_vs_fd']['entries'] if e['compared_relative'])} relative "
            f"entries, {sum(1 for e in out['hvp_vs_fd']['entries'] if not e['compared_relative'])} "
            "absolute entries)",
            "",
            "| i | j | HVP (fp32 state) | FD Richards (fp64 state) | FD h | FD h/2 | error | ok |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for e in out["hvp_vs_fd"]["entries"]:
            lines.append(
                "| {i} | {j} | {a} | {b} | {c} | {d} | {e} | {ok} |".format(
                    i=e["i"],
                    j=e["j"],
                    a=_fmt(e["hvp"]),
                    b=_fmt(e["fd_richardson"]),
                    c=_fmt(e["fd_h"]),
                    d=_fmt(e["fd_half"]),
                    e=_fmt(e["error"]),
                    ok="PASS" if e["passed"] else "FAIL",
                )
            )
        lines.append("")
        dc = out.get("dtype_comparison")
        if dc:
            lines.append(
                f"FP32-state vs FP64-state Hessian: max abs diff {_fmt(dc['max_abs_diff'])}, "
                f"relative to max |H| {_fmt(dc['max_relative_to_max_abs_hvp'])}."
            )
            lines.append("")
    lines += ["## 5. FP32 finite-difference step scan", ""]
    for case_id, out in verdict["cases"].items():
        if "fd_scan" not in out:
            continue
        lines += [f"`{case_id}` (reference: FP64-state Hessian)", "", "| h | max abs diff | relative |", "|---:|---:|---:|"]
        for row in out["fd_scan"]:
            lines.append(f"| {_fmt(row['h'])} | {_fmt(row['max_abs_diff'])} | {_fmt(row['relative'])} |")
        lines.append("")
    lines += ["## 5b. Eigenvalue check by forward-only second differences", ""]
    for case_id, out in verdict["cases"].items():
        rows_out = out.get("eig_check")
        if not rows_out:
            continue
        for row in rows_out:
            lines += [
                f"`{case_id}` h={_fmt(row['h'])} (roundoff floor {_fmt(row['noise_floor'], '.3g')}): "
                + "; ".join(
                    f"lambda[{e['index']}]={_fmt(e['lambda_hvp'], '.4g')} vs "
                    f"{_fmt(e['second_difference'], '.4g')} ({'ok' if e['passed'] else 'NO'})"
                    for e in row["entries"]
                ),
                "",
            ]
        lines.append("")
    for case_id, out in verdict["cases"].items():
        d = out.get("dir_fd")
        if d:
            lines += [
                f"`{case_id}` directional curvature along the smallest-eigenvalue direction "
                f"(`h = {_fmt(d['h'])}`): FD-of-grad FP64 state `{_fmt(d['k_fp64state'])}`, "
                f"FP32 state `{_fmt(d['k_fp32state'])}`, HVP `lambda_min = {_fmt(d['lambda_min_hvp'])}`.",
                "",
            ]
        rows64 = out.get("eig_check64")
        if rows64:
            for row in rows64:
                lines += [
                    f"`{case_id}` FP64-state second differences h={_fmt(row['h'])}: "
                    + "; ".join(
                        f"lambda[{e['index']}]={_fmt(e['lambda_hvp'], '.4g')} vs "
                        f"{_fmt(e['second_difference'], '.4g')}"
                        for e in row["entries"]
                    ),
                    "",
                ]
    lines += ["## 6. Volume constraint and tangent spectrum", ""]
    for case_id, out in verdict["cases"].items():
        vol = out.get("volume")
        if not vol:
            continue
        tan = vol["tangent"]
        lines += [
            f"`{case_id}`: `V0 = {_fmt(vol['V0'])}`, `||dV/dx|| = {_fmt(vol['grad_l2'])}`, "
            f"max |d2V/dx2| = {_fmt(vol['hessian_max_abs'])}.",
            "",
            f"tangent-space eigenvalues of `P H P`: "
            f"{', '.join(_fmt(v, '.4f') for v in tan['restricted_eigenvalues'])}; "
            f"condition number on the 3-dimensional tangent space "
            f"{_fmt(tan['condition_number_tangent'], '.4g')}.",
            "",
            f"volume normal unit vector: "
            f"{', '.join(_fmt(v, '.4f') for v in (torch.as_tensor(vol['grad']).double() / max(vol['grad_l2'], 1e-300)).tolist())}",
        ]
        if tan.get("smallest_tangent_eigenvector"):
            lines.append(
                "weakest tangent direction (eigenvalue "
                + _fmt(tan["smallest_tangent_eigenvalue"], ".4g")
                + "): "
                + ", ".join(_fmt(v, ".4f") for v in tan["smallest_tangent_eigenvector"])
            )
            lines.append("")
            lines.append(
                "diagonal curvature ratio max/min of the Hessian diagonal: "
                + _fmt(tan["diagonal_curvature_ratio"], ".4g")
            )
        lines.append("")
    lines += ["## 7. Quadratic-model descent closure", ""]
    for case_id, out in verdict["cases"].items():
        d = out.get("descent")
        if not d:
            continue
        lines += [
            f"`{case_id}`: steepest-descent direction `d = -g/||g||`, "
            f"`alpha* = {_fmt(d['alpha_star_recomputed'])}` (stored {_fmt(d['alpha_star_stored'])}), "
            f"`d^T H d = {_fmt(d['dHd'])}`.",
            "",
            "| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in d["rows"]:
            lines.append(
                "| {m} | {a} | {jm} | {dm} | {dl} | {dq} | {rq} | {rl} |".format(
                    m=_fmt(row["multiple"]),
                    a=_fmt(row["alpha"]),
                    jm=_fmt(row["J_measured"]),
                    dm=_fmt(row["measured_drop"]),
                    dl=_fmt(row["linear_drop"]),
                    dq=_fmt(row["quadratic_drop"]),
                    rq=_fmt(row["quadratic_residual"], ".4g"),
                    rl=_fmt(row["linear_vs_measured_rel"], ".4g"),
                )
            )
        if d.get("box_rows"):
            lines += [
                "",
                "box-scale steps (`alpha_box = "
                + _fmt(d["alpha_box_recomputed"])
                + "` from the `|x - 1| <= "
                + _fmt(raw["cases"][case_id]["descent"].get("box_bound", BOX_BOUND))
                + "` bound):",
                "",
                "| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for row in d["box_rows"]:
                lines.append(
                    "| {m} | {a} | {jm} | {dm} | {dl} | {dq} | {rq} | {rl} |".format(
                        m=_fmt(row["multiple"]),
                        a=_fmt(row["alpha"]),
                        jm=_fmt(row["J_measured"]),
                        dm=_fmt(row["measured_drop"]),
                        dl=_fmt(row["linear_drop"]),
                        dq=_fmt(row["quadratic_drop"]),
                        rq=_fmt(row["quadratic_residual"], ".4g"),
                        rl=_fmt(row["linear_vs_measured_rel"], ".4g"),
                    )
                )
        best = d["best_row"]
        star = d["at_alpha_star"]
        lines += [
            "",
            f"best measured multiple {_fmt(best['multiple'])} (drop {_fmt(best['measured_drop'])}); "
            f"at the predicted vertex the measured drop is {_fmt(star['measured_drop'])} "
            f"({_fmt(100.0 * star['measured_drop'] / out['J0'], '.4f')} % of J0).",
            "",
        ]
    lines += [
        "## 8. Scope and limitations",
        "",
        "* Container-scale micro-rollouts (small `L`, short windows): the objective is a transient",
        "  window mean, not a stationary drag; the numbers are local derivative data of that",
        "  discrete objective and must not be read as physical drag coefficients.",
        "* Deviation is reported against the internal references above (AD HVP vs finite",
        "  differences of the same AD gradient, FP32 vs FP64 state).  No experimental or",
        "  literature reference is involved; no engineering acceptance is claimed.",
        "* The executor does not declare engineering usability; independent verification is",
        "  left to a separate review.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _load(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"task_key": TASK_KEY, "schema": SCHEMA, "cases": {}}


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="results.json")
    ap.add_argument("--markdown", default="")
    ap.add_argument("--verdict", default="")
    ap.add_argument("--case-id", default="")
    ap.add_argument("--L", type=float, default=0.0)
    ap.add_argument("--n-steps", type=int, default=0)
    ap.add_argument("--state-dtype", default="float32")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    path = Path(args.json)
    payload = _load(path)

    if not args.check:
        if not args.case_id or args.L <= 0 or args.n_steps <= 0:
            ap.error("--case-id, --L and --n-steps are required unless --check")
        case = payload.setdefault("cases", {}).setdefault(
            args.case_id,
            {"L": float(args.L), "n_steps": int(args.n_steps), "state_dtype": args.state_dtype},
        )
        stages = list(STAGES) if args.stage == "all" else args.stage.split(",")
        for name in stages:
            if name not in STAGES:
                ap.error(f"unknown stage {name!r}")
            STAGES[name](case)
        case["config"] = {
            "epsilon": EPSILON,
            "re": RE,
            "u_in": U_IN,
            "rho0": RHO0,
            "sdf_dtype": "float64",
            "backward_precision": "float64",
            "solver": "gemm",
            "form": "split",
            "init": "rest",
        }
        _save(path, payload)
        print(f"[stage {args.stage}] {args.case_id}: saved {path}")

    if args.check:
        verdict = evaluate(payload)
        if args.verdict:
            _save(Path(args.verdict), verdict)
        if args.markdown:
            Path(args.markdown).write_text(markdown_report(verdict, payload), encoding="utf-8")
        for c in verdict["checks"]:
            print(f"{'PASS' if c['passed'] else 'FAIL'} {c['id']} {c['value']:.4g} (<= {c['threshold']:.4g})")
        print(f"all_passed={verdict['all_passed']} checks={len(verdict['checks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
