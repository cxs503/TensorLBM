"""T10 verification debt and coverage extension for the GEMM-vs-eager guard.

Registered as ``theme-siteadapt-1231-1057-30``.  The published guard
(``tests/test_theme-siteadapt-1231-0512-21_gemm_vs_eager_consistency.py``)
bounds the D2Q9 BGK GEMM collision against the eager reference on fp64,
contiguous, grad-free inputs only, and its two downstream tests assert on an
evidence file that only its first test regenerates.  This module

1. re-runs the published module in an isolated temporary tree (so the tracked
   evidence file is never rewritten) and records passed/failed counts;
2. re-derives the published headline numbers with an independent
   implementation of the same protocol and compares them with the published
   evidence;
3. extends the same comparison to four regimes the published claim leaves
   unbounded -- D3Q19, float32, non-contiguous inputs, grad-enabled inputs --
   plus a spatially varying relaxation time, using thresholds declared before
   measurement (``REL_TOL`` inherited unchanged for fp64, ``REL_TOL_FP32``
   predeclared for fp32);
4. probes that the two arms really are different operators, and reproduces the
   stale-evidence hazard of the published module.

Every number in ``docs/theme-siteadapt-1231-1057-30_gemm_vs_eager_regimes.json``
is written by this module; nothing is transcribed by hand.  All evidence is
collected by a single in-process call, so a partially selected run still
measures fresh data instead of reading a stale file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import torch

from tensorlbm import gemm_collision
from tensorlbm.d2q9 import C as C2
from tensorlbm.d3q19 import C as C3
from tensorlbm.d3q19 import W_EXACT64 as W3
from tensorlbm.solver import collide_bgk as eager_bgk2d
from tensorlbm.solver3d import collide_bgk3d as eager_bgk3d
from tensorlbm.solver3d import stream3d

TASK_KEY = "theme-siteadapt-1231-1057-30"
PUBLISHED_KEY = "theme-siteadapt-1231-0512-21"

# Thresholds.  REL_TOL is inherited from the published claim and is NOT
# relaxed.  REL_TOL_FP32 is predeclared before measurement: float32 machine
# epsilon is 1.19e-7, and a collision step accumulates a handful of roundings
# through the moment products, so 1e-5 leaves ~50x headroom without becoming a
# vacuous bound.
REL_TOL = 1e-10
REL_TOL_FP32 = 1e-5
# Agreement tolerances for the protocol reproduction against published values:
# absolute quantities must agree to 1e-9 relative, difference metrics to 1e-12
# absolute (three orders below REL_TOL, so the verdict cannot flip).
REPRO_REL_TOL = 1e-9
REPRO_DIFF_TOL = 1e-12
# Metrics the published module evaluates on float32 tensors (see
# ``_probe_published_metric_resolution``); their published values cannot
# resolve differences below the float32 spacing.
_FLOAT32_LIMITED = frozenset(
    {
        "periodic_flow.max_rel_diff",
        "periodic_flow.mass.rel_diff",
        "periodic_flow.px.rel_diff",
        "periodic_flow.py.rel_diff",
        "periodic_flow.ke.rel_diff",
        "cylinder.fx_rel_diff",
    }
)

REPO = Path(__file__).resolve().parents[1]
PUBLISHED_MODULE = REPO / "tests" / f"test_{PUBLISHED_KEY}_gemm_vs_eager_consistency.py"
PUBLISHED_EVIDENCE = REPO / "docs" / f"{PUBLISHED_KEY}_gemm_vs_eager_evidence.json"
EVIDENCE_PATH = REPO / "docs" / f"{TASK_KEY}_gemm_vs_eager_regimes.json"

# Published protocol constants (re-implemented, not imported).
_SEED = 20261231
_GRID = (24, 24)
_STEPS = 50
_U0 = (0.05, 0.0)
_TAU_SIM = 1.0
_TAU_SWEEP = (0.6, 1.0, 2.0, 5.0)
_PERTURBATIONS = (0.01, 0.05, 0.10)
_CYL_GRID = (40, 80)
_CYL_CENTER = (20, 40)
_CYL_RADIUS = 4
_CYL_STEPS = 2000

# Extension constants.
_GRID3D = (10, 12, 14)
_U0_3D = (0.05, 0.02, 0.01)
_STEPS3D = 30
_TAU_SWEEP3D = (0.6, 1.0, 2.0)


# --------------------------------------------------------------------------
# independent helpers
# --------------------------------------------------------------------------
def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Zero-safe maximum relative difference, evaluated in float64."""
    x = a.detach().to(torch.float64)
    y = b.detach().to(torch.float64)
    denom = torch.clamp_min(torch.maximum(x.abs(), y.abs()), 1e-300)
    return float(((x - y).abs() / denom).max())


def _weights_d2q9() -> torch.Tensor:
    norm = C2.to(torch.float64).square().sum(1).tolist()
    return torch.tensor(
        [4 / 9 if n == 0 else 1 / 9 if n == 1 else 1 / 36 for n in norm],
        dtype=torch.float64,
    )


def _pseudo_feq_d2q9(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Field construction of the published protocol, reproduced verbatim.

    The published helper documents this as the standard D2Q9 equilibrium but
    omits the ``rho`` factor on the velocity terms, i.e. it evaluates
    ``w (rho + 3 c.u + 4.5 (c.u)^2 - 1.5 u^2)`` instead of
    ``w rho (1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u^2)``.  Both arms of the published
    comparison start from the same field, so the comparison itself is
    unaffected; the construction is reproduced here only so that the numbers
    are comparable with the published evidence.
    """
    c = C2.to(torch.float64)
    w = _weights_d2q9()
    cu = c @ u
    u2 = (u * u).sum(0)
    return w[:, None] * (rho[None, :] + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :])


def _true_feq_d2q9(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    c = C2.to(torch.float64)
    w = _weights_d2q9()
    cu = c @ u
    u2 = (u * u).sum(0)
    return w[:, None] * rho[None, :] * (
        1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :]
    )


def _protocol_field(grid, u0, amp) -> torch.Tensor:
    ny, nx = grid
    n = ny * nx
    g = torch.Generator().manual_seed(_SEED)
    rho = 1.0 + amp * torch.randn(n, generator=g, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64).unsqueeze(1).repeat(1, n)
    feq = _pseudo_feq_d2q9(rho, u)
    f = feq * (1.0 + amp * 0.1 * torch.randn(9, n, generator=g, dtype=torch.float64))
    return f.reshape(9, ny, nx)


def _true_field_d2q9(grid, u0, amp, seed=_SEED) -> torch.Tensor:
    """Perturbed *true* equilibrium field, independent of the published one."""
    ny, nx = grid
    n = ny * nx
    g = torch.Generator().manual_seed(seed)
    rho = 1.0 + amp * torch.randn(n, generator=g, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64).unsqueeze(1).repeat(1, n)
    feq = _true_feq_d2q9(rho, u)
    f = feq * (1.0 + amp * 0.1 * torch.randn(9, n, generator=g, dtype=torch.float64))
    return f.reshape(9, ny, nx)


def _field_d3q19(grid, u0, amp, seed=_SEED) -> torch.Tensor:
    nz, ny, nx = grid
    n = nz * ny * nx
    g = torch.Generator().manual_seed(seed)
    rho = 1.0 + amp * torch.randn(n, generator=g, dtype=torch.float64)
    u = torch.tensor(u0, dtype=torch.float64).unsqueeze(1).repeat(1, n)
    c = C3.to(torch.float64)
    w = W3.to(torch.float64)
    cu = c @ u
    u2 = (u * u).sum(0)
    feq = w[:, None] * rho[None, :] * (
        1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :]
    )
    f = feq * (1.0 + amp * 0.1 * torch.randn(19, n, generator=g, dtype=torch.float64))
    return f.reshape(19, nz, ny, nx)


def _stream2d(f: torch.Tensor) -> torch.Tensor:
    c = C2.tolist()
    return torch.stack(
        [torch.roll(f[i], shifts=(c[i][1], c[i][0]), dims=(0, 1)) for i in range(9)]
    )


def _opposite_d2q9() -> list[int]:
    c = C2.tolist()
    return [
        next(j for j in range(9) if all(-c[i][k] == c[j][k] for k in range(2)))
        for i in range(9)
    ]


def _solid_mask(grid, center, radius) -> torch.Tensor:
    ny, nx = grid
    yy, xx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius**2


def _bounce_back(f: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    c = C2.tolist()
    opp = _opposite_d2q9()
    out = f.clone()
    for i in range(9):
        cx, cy = c[i][0], c[i][1]
        if cx == 0 and cy == 0:
            continue
        neighbour_solid = torch.roll(solid, shifts=(-cy, -cx), dims=(0, 1))
        mask = solid & ~neighbour_solid
        if not bool(mask.any()):
            continue
        src = torch.roll(f[opp[i]], shifts=(-cy, -cx), dims=(0, 1))
        out[i] = torch.where(mask, src, out[i])
    return out


def _moments2d(f: torch.Tensor):
    cx = C2[:, 0].to(f.dtype)[:, None, None]
    cy = C2[:, 1].to(f.dtype)[:, None, None]
    mass = f.sum()
    px = (f * cx).sum()
    py = (f * cy).sum()
    rho = f.sum(0).clamp_min(1e-12)
    ux = (f * cx).sum(0) / rho
    uy = (f * cy).sum(0) / rho
    ke = 0.5 * (rho * (ux * ux + uy * uy)).sum()
    return float(mass), float(px), float(py), float(ke)


def _moments3d(f: torch.Tensor):
    c = C3.to(f.dtype)
    comp = [c[:, k][:, None, None, None] for k in range(3)]
    mass = f.sum()
    mom = [(f * comp[k]).sum() for k in range(3)]
    rho = f.sum(0).clamp_min(1e-12)
    u = [(f * comp[k]).sum(0) / rho for k in range(3)]
    ke = 0.5 * (rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2])).sum()
    return float(mass), [float(m) for m in mom], float(ke)


def _cd_from_flux(f: torch.Tensor, box, radius: float, u0x: float):
    x0, x1, y0, y1 = box
    cx = C2[:, 0].to(f.dtype)[:, None, None]
    cy = C2[:, 1].to(f.dtype)[:, None, None]
    pixx = (f * cx * cx).sum(0)
    pixy = (f * cx * cy).sum(0)
    net = (
        pixx[y0 : y1 + 1, x1].sum()
        - pixx[y0 : y1 + 1, x0].sum()
        + pixy[y1, x0 : x1 + 1].sum()
        - pixy[y0, x0 : x1 + 1].sum()
    )
    fx = -float(net)
    return fx / (0.5 * 1.0 * u0x * u0x * 2.0 * radius), fx


def _gemm2d(f, tau):
    return gemm_collision.collide_bgk_gemm(f, tau, lattice="D2Q9")


def _gemm3d(f, tau):
    return gemm_collision.collide_bgk_gemm(f, tau, lattice="D3Q19")


# --------------------------------------------------------------------------
# 1) published protocol reproduction
# --------------------------------------------------------------------------
def _reproduce_protocol() -> dict:
    single = []
    for tau in _TAU_SWEEP:
        for amp in _PERTURBATIONS:
            f = _protocol_field(_GRID, _U0, amp)
            single.append(
                {
                    "tau": tau,
                    "amp": amp,
                    "max_rel_diff": _rel_diff(_gemm2d(f, tau), eager_bgk2d(f, tau)),
                }
            )
    single_max = max(r["max_rel_diff"] for r in single)

    def run_periodic(collide):
        f = _protocol_field(_GRID, _U0, 0.01)
        for _ in range(_STEPS):
            f = _stream2d(collide(f, _TAU_SIM))
        return f

    me = _moments2d(run_periodic(lambda f, t: eager_bgk2d(f, t)))
    mg = _moments2d(run_periodic(lambda f, t: _gemm2d(f, t)))
    names = ("mass", "px", "py", "ke")
    multi = {
        name: {
            "eager": me[k],
            "gemm": mg[k],
            "rel_diff": _rel_diff(
                torch.tensor(me[k], dtype=torch.float64),
                torch.tensor(mg[k], dtype=torch.float64),
            ),
        }
        for k, name in enumerate(names)
    }
    multi_max = max(v["rel_diff"] for v in multi.values())

    def run_cylinder(collide):
        ny, nx = _CYL_GRID
        solid = _solid_mask(_CYL_GRID, _CYL_CENTER, _CYL_RADIUS)
        n = ny * nx
        rho = torch.ones(n, dtype=torch.float64)
        u = torch.tensor(_U0, dtype=torch.float64).unsqueeze(1).repeat(1, n)
        f = _pseudo_feq_d2q9(rho, u).reshape(9, ny, nx)
        margin = _CYL_RADIUS + 4
        box = (
            _CYL_CENTER[1] - margin,
            _CYL_CENTER[1] + margin,
            _CYL_CENTER[0] - margin,
            _CYL_CENTER[0] + margin,
        )
        for _ in range(_CYL_STEPS):
            f = _stream2d(collide(f, _TAU_SIM))
            f = _bounce_back(f, solid)
        return _cd_from_flux(f, box, _CYL_RADIUS, _U0[0])

    cd_e, fx_e = run_cylinder(lambda f, t: eager_bgk2d(f, t))
    cd_g, fx_g = run_cylinder(lambda f, t: _gemm2d(f, t))
    return {
        "single_step": {"rows": single, "max_rel_diff": single_max},
        "periodic_flow": {"metrics": multi, "max_rel_diff": multi_max},
        "cylinder": {
            "cd_eager": cd_e,
            "cd_gemm": cd_g,
            "cd_abs_diff": abs(cd_g - cd_e),
            "fx_eager": fx_e,
            "fx_gemm": fx_g,
            "fx_rel_diff": _rel_diff(
                torch.tensor(fx_e, dtype=torch.float64),
                torch.tensor(fx_g, dtype=torch.float64),
            ),
        },
    }


def _agreement(mine: dict, published: dict) -> dict:
    """Compare reproduced numbers with the published evidence."""
    checks = []

    def add(name, mine_value, pub_value, kind):
        if kind == "abs":
            delta = abs(mine_value - pub_value)
            ok = delta <= REPRO_DIFF_TOL
        else:
            denom = max(abs(pub_value), 1e-300)
            delta = abs(mine_value - pub_value) / denom
            ok = delta <= REPRO_REL_TOL
        checks.append(
            {
                "metric": name,
                "mine": mine_value,
                "published": pub_value,
                "delta": delta,
                "kind": kind,
                "pass": bool(ok),
            }
        )

    add(
        "single_step.max_rel_diff",
        mine["single_step"]["max_rel_diff"],
        published["single_step"]["max_rel_diff"],
        "abs",
    )
    add(
        "periodic_flow.max_rel_diff",
        mine["periodic_flow"]["max_rel_diff"],
        published["periodic_flow"]["max_rel_diff"],
        "abs",
    )
    for name in ("mass", "px", "py", "ke"):
        add(
            f"periodic_flow.{name}.eager",
            mine["periodic_flow"]["metrics"][name]["eager"],
            published["periodic_flow"]["metrics"][name]["eager"],
            "rel",
        )
        add(
            f"periodic_flow.{name}.rel_diff",
            mine["periodic_flow"]["metrics"][name]["rel_diff"],
            published["periodic_flow"]["metrics"][name]["rel_diff"],
            "abs",
        )
    for name in ("cd_eager", "cd_gemm", "fx_eager", "fx_gemm"):
        add(f"cylinder.{name}", mine["cylinder"][name], published["cylinder"][name], "rel")
    add(
        "cylinder.cd_abs_diff",
        mine["cylinder"]["cd_abs_diff"],
        published["cylinder"]["cd_abs_diff"],
        "abs",
    )
    for row in checks:
        row["float32_limited"] = row["metric"] in _FLOAT32_LIMITED
    violations = [c for c in checks if not c["pass"]]
    return {
        "checks": checks,
        "all_pass": not violations,
        "violations": violations,
        "violations_all_float32_limited": all(c["float32_limited"] for c in violations),
        "max_abs_delta": max(c["delta"] for c in checks if c["kind"] == "abs"),
        "max_rel_delta": max(c["delta"] for c in checks if c["kind"] == "rel"),
    }


def _agreement_like_for_like(mine: dict, published: dict) -> dict:
    """Reproduce the published metric constructions and compare them exactly.

    The published module evaluates its scalar conserved-quantity and force
    metrics through ``torch.tensor(python_float)``, i.e. on float32 tensors.
    This block rebuilds those metrics from our own numbers with the same
    construction and requires exact equality, while the float64 metrics of the
    published module keep the predeclared absolute tolerance.
    """
    rows = []
    float32_values = []
    for name in ("mass", "px", "py", "ke"):
        eager_value = mine["periodic_flow"]["metrics"][name]["eager"]
        gemm_value = mine["periodic_flow"]["metrics"][name]["gemm"]
        value = _rel_diff(torch.tensor(eager_value), torch.tensor(gemm_value))
        float32_values.append(value)
        published_value = published["periodic_flow"]["metrics"][name]["rel_diff"]
        rows.append(
            {
                "metric": f"periodic_flow.{name}.rel_diff",
                "mine_same_construction": value,
                "published": published_value,
                "pass": value == published_value,
            }
        )
    aggregate = max(float32_values)
    rows.append(
        {
            "metric": "periodic_flow.max_rel_diff",
            "mine_same_construction": aggregate,
            "published": published["periodic_flow"]["max_rel_diff"],
            "pass": aggregate == published["periodic_flow"]["max_rel_diff"],
        }
    )
    fx = _rel_diff(
        torch.tensor(mine["cylinder"]["fx_eager"]), torch.tensor(mine["cylinder"]["fx_gemm"])
    )
    rows.append(
        {
            "metric": "cylinder.fx_rel_diff",
            "mine_same_construction": fx,
            "published": published["cylinder"]["fx_rel_diff"],
            "pass": fx == published["cylinder"]["fx_rel_diff"],
        }
    )
    for metric, mine_value, published_value in (
        (
            "single_step.max_rel_diff",
            mine["single_step"]["max_rel_diff"],
            published["single_step"]["max_rel_diff"],
        ),
        (
            "cylinder.cd_abs_diff",
            mine["cylinder"]["cd_abs_diff"],
            published["cylinder"]["cd_abs_diff"],
        ),
    ):
        rows.append(
            {
                "metric": metric,
                "mine_same_construction": mine_value,
                "published": published_value,
                "pass": abs(mine_value - published_value) <= REPRO_DIFF_TOL,
            }
        )
    return {"rows": rows, "all_pass": all(r["pass"] for r in rows)}


# --------------------------------------------------------------------------
# 2) extension regimes
# --------------------------------------------------------------------------
def _regime_d3q19() -> dict:
    f = _field_d3q19(_GRID3D, _U0_3D, 0.05)
    rows = []
    for tau in _TAU_SWEEP3D:
        rows.append(
            {
                "tau": tau,
                "max_rel_diff": _rel_diff(_gemm3d(f, tau), eager_bgk3d(f, tau)),
            }
        )
    fe, fg = f.clone(), f.clone()
    for _ in range(_STEPS3D):
        fe = stream3d(eager_bgk3d(fe, _TAU_SIM))
        fg = stream3d(_gemm3d(fg, _TAU_SIM))
    me, mome, kee = _moments3d(fe)
    mg, momg, keg = _moments3d(fg)
    def _scalar_rel(x: float, y: float) -> float:
        return _rel_diff(
            torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
        )

    metrics = {
        "mass": _scalar_rel(me, mg),
        "px": _scalar_rel(mome[0], momg[0]),
        "py": _scalar_rel(mome[1], momg[1]),
        "pz": _scalar_rel(mome[2], momg[2]),
        "ke": _scalar_rel(kee, keg),
    }
    max_rel = max([r["max_rel_diff"] for r in rows] + list(metrics.values()))
    return {
        "grid": list(_GRID3D),
        "steps": _STEPS3D,
        "single_step": rows,
        "periodic_metrics_rel_diff": metrics,
        "max_rel_diff": max_rel,
        "tolerance": REL_TOL,
        "pass": max_rel <= REL_TOL,
    }


def _regime_fp32() -> dict:
    rows = []
    for lattice, field, gemm, eager in (
        ("D2Q9", _protocol_field(_GRID, _U0, 0.05), _gemm2d, eager_bgk2d),
        ("D3Q19", _field_d3q19(_GRID3D, _U0_3D, 0.05), _gemm3d, eager_bgk3d),
    ):
        f32 = field.to(torch.float32)
        for tau in _TAU_SWEEP3D:
            rows.append(
                {
                    "lattice": lattice,
                    "tau": tau,
                    "max_rel_diff": _rel_diff(gemm(f32, tau), eager(f32, tau)),
                }
            )
    max_rel = max(r["max_rel_diff"] for r in rows)
    return {
        "rows": rows,
        "max_rel_diff": max_rel,
        "tolerance": REL_TOL_FP32,
        "pass": max_rel <= REL_TOL_FP32,
    }


def _regime_noncontiguous() -> dict:
    f = _protocol_field(_GRID, _U0, 0.05)
    permuted = f.permute(1, 2, 0).contiguous().permute(2, 0, 1)
    big = _protocol_field((2 * _GRID[0], 2 * _GRID[1]), _U0, 0.05)
    strided = big[:, ::2, ::2]
    rows = []
    for name, view in (("permuted_view", permuted), ("strided_slice", strided)):
        assert not view.is_contiguous(), name
        gemm_out = _gemm2d(view, _TAU_SIM)
        eager_out = eager_bgk2d(view, _TAU_SIM)
        rows.append(
            {
                "variant": name,
                "shape": list(view.shape),
                "is_contiguous": bool(view.is_contiguous()),
                "max_rel_diff": _rel_diff(gemm_out, eager_out),
                "max_rel_diff_vs_contiguous_gemm": _rel_diff(
                    gemm_out, _gemm2d(view.contiguous(), _TAU_SIM)
                ),
            }
        )
    max_rel = max(r["max_rel_diff"] for r in rows)
    return {
        "rows": rows,
        "max_rel_diff": max_rel,
        "tolerance": REL_TOL,
        "pass": max_rel <= REL_TOL,
    }


def _regime_grad() -> dict:
    f = _protocol_field(_GRID, _U0, 0.05)
    leaf_g = f.clone().requires_grad_(True)
    leaf_e = f.clone().requires_grad_(True)
    out_g = _gemm2d(leaf_g, _TAU_SIM)
    out_e = eager_bgk2d(leaf_e, _TAU_SIM)
    forward = _rel_diff(out_g, out_e)
    weights = torch.linspace(0.5, 1.5, out_g.numel(), dtype=torch.float64).reshape_as(out_g)
    (out_g * weights).sum().backward()
    (out_e * weights).sum().backward()
    grad_rel = _rel_diff(leaf_g.grad, leaf_e.grad)
    return {
        "forward_max_rel_diff": forward,
        "gemm_output_requires_grad": bool(out_g.requires_grad),
        "gemm_output_has_grad_fn": out_g.grad_fn is not None,
        "grad_finite": bool(torch.isfinite(leaf_g.grad).all()),
        "grad_max_rel_diff_informational": grad_rel,
        "tolerance": REL_TOL,
        "pass": forward <= REL_TOL
        and bool(out_g.requires_grad)
        and out_g.grad_fn is not None
        and bool(torch.isfinite(leaf_g.grad).all()),
    }


def _regime_spatial_tau() -> dict:
    f = _protocol_field(_GRID, _U0, 0.05)
    g = torch.Generator().manual_seed(_SEED)
    tau_field = 0.6 + 0.6 * torch.rand(_GRID, generator=g, dtype=torch.float64)
    gemm_out = _gemm2d(f, tau_field)
    eager_out = eager_bgk2d(f, _TAU_SIM, tau_field)
    max_rel = _rel_diff(gemm_out, eager_out)
    return {
        "tau_field_range": [float(tau_field.min()), float(tau_field.max())],
        "max_rel_diff": max_rel,
        "tolerance": REL_TOL,
        "pass": max_rel <= REL_TOL,
    }


# --------------------------------------------------------------------------
# 3) structural probes
# --------------------------------------------------------------------------
def _probe_arms_distinct() -> dict:
    f = _protocol_field(_GRID, _U0, 0.05)
    out_e = eager_bgk2d(f, _TAU_SIM)
    out_g = _gemm2d(f, _TAU_SIM)
    bitwise_identical = bool(torch.equal(out_e, out_g))
    # Structural probe: the GEMM arm must depend on the module's matmul helper,
    # the eager arm must not.
    real = gemm_collision._matmul

    def boom(*args, **kwargs):
        raise RuntimeError("matmul helper disabled by the audit probe")

    gemm_collision._matmul = boom
    try:
        try:
            _gemm2d(f, _TAU_SIM)
            gemm_needs_matmul = False
        except RuntimeError:
            gemm_needs_matmul = True
        try:
            eager_bgk2d(f, _TAU_SIM)
            eager_needs_matmul = False
        except RuntimeError:
            eager_needs_matmul = True
    finally:
        gemm_collision._matmul = real
    return {
        "bitwise_identical_outputs": bitwise_identical,
        "max_rel_diff": _rel_diff(out_g, out_e),
        "gemm_arm_uses_matmul_helper": gemm_needs_matmul,
        "eager_arm_uses_matmul_helper": eager_needs_matmul,
        "pass": (not bitwise_identical) and gemm_needs_matmul and (not eager_needs_matmul),
    }


def _parse_counts(text: str) -> dict:
    counts = {}
    for key in ("passed", "failed", "skipped", "deselected", "error", "errors"):
        for match in re.finditer(rf"(\d+) {key}\b", text):
            counts[key] = int(match.group(1))
    return counts


def _subprocess_pytest(args: list[str], cwd: Path, extra_path: Path) -> dict:
    env = dict(os.environ)
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join([src, str(extra_path)])
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--override-ini", "pythonpath=", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    out = proc.stdout + proc.stderr
    return {"rc": int(proc.returncode), "counts": _parse_counts(out)}


def _probe_published_module(tmp_root: Path) -> dict:
    """Re-run the published module in an isolated tree and probe its evidence flow."""
    tests_dir = tmp_root / "tests"
    docs_dir = tmp_root / "docs"
    tests_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    module_copy = tests_dir / PUBLISHED_MODULE.name
    shutil.copyfile(PUBLISHED_MODULE, module_copy)
    shutil.copyfile(PUBLISHED_EVIDENCE, docs_dir / PUBLISHED_EVIDENCE.name)

    full = _subprocess_pytest([str(module_copy)], tmp_root, tmp_root)
    fresh = (docs_dir / PUBLISHED_EVIDENCE.name).read_bytes()

    plugin = tmp_root / "gemm_sabotage_plugin.py"
    plugin.write_text(
        "from tensorlbm import gemm_collision\n"
        "\n"
        "def _sabotaged(*args, **kwargs):\n"
        "    raise RuntimeError('collision operator sabotaged by the audit harness')\n"
        "\n"
        "gemm_collision.collide_bgk_gemm = _sabotaged\n",
        encoding="utf-8",
    )
    stale = _subprocess_pytest(
        ["-p", "gemm_sabotage_plugin", "-k", "periodic_flow or cylinder", str(module_copy)],
        tmp_root,
        tmp_root,
    )
    after = (docs_dir / PUBLISHED_EVIDENCE.name).read_bytes()
    return {
        "full_rerun": full,
        "full_rerun_green": full["rc"] == 0 and full["counts"].get("failed", 0) == 0,
        "fresh_evidence": json.loads(fresh.decode("utf-8")),
        "stale_probe": {
            "deselected_run": stale,
            "evidence_bytes_unchanged": after == fresh,
            "hazard_confirmed": stale["rc"] == 0,
        },
    }



# --------------------------------------------------------------------------
# 4) metric-resolution probes
# --------------------------------------------------------------------------
def _probe_metric_sensitivity() -> dict:
    """Can the comparison metric resolve a 1e-12 relative perturbation?

    ``torch.tensor(python_float)`` yields a float32 tensor, so a scalar
    comparison built that way silently loses every difference below the float32
    spacing.  The probe injects a known 1e-12 relative perturbation and reports
    what each construction measures.
    """
    base = 575.8768674519885
    perturbed = base * (1.0 + 1e-12)
    float32_metric = _rel_diff(torch.tensor(base), torch.tensor(perturbed))
    float64_metric = _rel_diff(
        torch.tensor(base, dtype=torch.float64),
        torch.tensor(perturbed, dtype=torch.float64),
    )
    return {
        "injected_relative_perturbation": 1e-12,
        "default_dtype_for_python_float": str(torch.tensor(1.0).dtype),
        "float32_tensor_metric": float32_metric,
        "float64_tensor_metric": float64_metric,
        "float32_metric_detects": float32_metric > 0.0,
        "float64_metric_detects": float64_metric > 0.0,
        "float32_tensor_eps": float(torch.finfo(torch.float32).eps),
    }


def _probe_published_metric_resolution(published: dict, mine: dict) -> dict:
    """Compare the published scalar metrics with float64 recomputations."""
    rows = []
    for name in ("mass", "px", "py", "ke"):
        rows.append(
            {
                "metric": f"periodic_flow.{name}.rel_diff",
                "published_reported": published["periodic_flow"]["metrics"][name]["rel_diff"],
                "float64_recomputed": mine["periodic_flow"]["metrics"][name]["rel_diff"],
            }
        )
    rows.append(
        {
            "metric": "cylinder.fx_rel_diff",
            "published_reported": published["cylinder"]["fx_rel_diff"],
            "float64_recomputed": mine["cylinder"]["fx_rel_diff"],
        }
    )
    return {
        "rows": rows,
        "sensitivity_probe": _probe_metric_sensitivity(),
        "all_published_reports_are_zero": all(r["published_reported"] == 0.0 for r in rows),
    }


# --------------------------------------------------------------------------
# collection (single in-process call, no stale reads)
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _collect() -> dict:
    import tempfile

    published = json.loads(PUBLISHED_EVIDENCE.read_text(encoding="utf-8"))
    mine = _reproduce_protocol()
    agreement_published = _agreement(mine, published)

    with tempfile.TemporaryDirectory() as tmp:
        probe = _probe_published_module(Path(tmp))
    agreement_fresh = _agreement(mine, probe["fresh_evidence"])
    like_published = _agreement_like_for_like(mine, published)
    like_fresh = _agreement_like_for_like(mine, probe["fresh_evidence"])

    regimes = {
        "d3q19_fp64": _regime_d3q19(),
        "fp32": _regime_fp32(),
        "noncontiguous": _regime_noncontiguous(),
        "grad_enabled": _regime_grad(),
        "spatial_tau": _regime_spatial_tau(),
    }
    arms = _probe_arms_distinct()

    evidence = {
        "task_key": TASK_KEY,
        "thresholds": {
            "rel_tol_fp64": REL_TOL,
            "rel_tol_fp32": REL_TOL_FP32,
            "repro_rel_tol": REPRO_REL_TOL,
            "repro_diff_tol": REPRO_DIFF_TOL,
        },
        "published_module_rerun": probe["full_rerun"],
        "published_module_green": probe["full_rerun_green"],
        "stale_evidence_probe": probe["stale_probe"],
        "protocol_reproduction": {
            "mine": mine,
            "agreement_vs_published": agreement_published,
            "agreement_vs_fresh_rerun": agreement_fresh,
            "agreement_like_for_like": like_published,
            "agreement_like_for_like_vs_fresh": like_fresh,
        },
        "regimes": regimes,
        "arm_separation_probe": arms,
        "published_metric_resolution": _probe_published_metric_resolution(published, mine),
        "all_pass": bool(
            probe["full_rerun_green"]
            and agreement_published["violations_all_float32_limited"]
            and all(c["pass"] for c in agreement_published["checks"] if not c["float32_limited"])
            and agreement_fresh["violations_all_float32_limited"]
            and all(c["pass"] for c in agreement_fresh["checks"] if not c["float32_limited"])
            and like_published["all_pass"]
            and like_fresh["all_pass"]
            and all(r["pass"] for r in regimes.values())
            and arms["pass"]
            and _probe_metric_sensitivity()["float64_metric_detects"]
        ),
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------
def test_published_module_is_green_on_current_main():
    ev = _collect()
    assert ev["published_module_green"], ev["published_module_rerun"]


def test_protocol_reproduction_matches_published_evidence():
    ev = _collect()
    repro = ev["protocol_reproduction"]
    for block in (repro["agreement_vs_published"], repro["agreement_vs_fresh_rerun"]):
        # Absolute quantities and float64 difference metrics must agree inside
        # the predeclared tolerances.
        for row in block["checks"]:
            if row["float32_limited"]:
                continue
            assert row["pass"], row
        # Any violation of the predeclared absolute-agreement tolerance must be a
        # metric the published module evaluates on float32 tensors; this keeps the
        # metric-resolution finding visible instead of relaxing the tolerance.
        assert block["violations_all_float32_limited"], block["violations"]
    # The same metric constructions must reproduce the published values exactly.
    assert repro["agreement_like_for_like"]["all_pass"], repro["agreement_like_for_like"]["rows"]
    assert repro["agreement_like_for_like_vs_fresh"]["all_pass"], repro[
        "agreement_like_for_like_vs_fresh"
    ]["rows"]
    mine = repro["mine"]
    assert mine["single_step"]["max_rel_diff"] <= REL_TOL
    assert mine["periodic_flow"]["max_rel_diff"] <= REL_TOL
    assert mine["cylinder"]["cd_abs_diff"] <= REL_TOL


def test_deselected_run_does_not_regenerate_published_evidence():
    ev = _collect()
    probe = ev["stale_evidence_probe"]
    # Invariant: a partially selected run must not silently rewrite the evidence.
    assert probe["evidence_bytes_unchanged"], probe
    # The hazard itself is recorded, not asserted: if the published module is
    # later hardened, the downstream tests must start failing under sabotage.
    assert isinstance(probe["hazard_confirmed"], bool)


def test_extended_regimes_within_predeclared_tolerances():
    ev = _collect()
    regimes = ev["regimes"]
    assert regimes["d3q19_fp64"]["pass"], regimes["d3q19_fp64"]
    assert regimes["fp32"]["pass"], regimes["fp32"]
    assert regimes["noncontiguous"]["pass"], regimes["noncontiguous"]
    assert regimes["grad_enabled"]["pass"], regimes["grad_enabled"]
    assert regimes["spatial_tau"]["pass"], regimes["spatial_tau"]


def test_comparison_metric_resolves_sub_tolerance_differences():
    ev = _collect()
    probe = ev["published_metric_resolution"]["sensitivity_probe"]
    # Our own metric must resolve an injected 1e-12 relative perturbation.
    assert probe["float64_metric_detects"], probe
    assert probe["float64_tensor_metric"] > 0.0
    # The float32-tensor construction used by the published scalar metrics
    # cannot, which is why their periodic-flow gate reports exactly 0.0.
    assert not probe["float32_metric_detects"], probe
    assert probe["float32_tensor_eps"] > REL_TOL, probe
    assert probe["default_dtype_for_python_float"] == "torch.float32"


def test_published_scalar_metrics_are_recomputed_in_float64():
    ev = _collect()
    section = ev["published_metric_resolution"]
    assert section["all_published_reports_are_zero"], section["rows"]
    for row in section["rows"]:
        # A conserved quantity can legitimately be bitwise equal on both arms;
        # what must hold is that every float64 value stays inside the tolerance.
        assert row["float64_recomputed"] >= 0.0, row
        assert row["float64_recomputed"] <= REL_TOL, row
    # At least one of them must be strictly positive, otherwise the published
    # zeros would be indistinguishable from an exact agreement.
    assert any(row["float64_recomputed"] > 0.0 for row in section["rows"]), section["rows"]


def test_arms_are_distinct_operators():
    ev = _collect()
    arms = ev["arm_separation_probe"]
    assert arms["pass"], arms
    assert arms["max_rel_diff"] <= REL_TOL


if __name__ == "__main__":  # manual evidence generation (same collection path)
    _ev = _collect()
    print(
        json.dumps(
            {
                "all_pass": _ev["all_pass"],
                "published_module_rerun": _ev["published_module_rerun"],
                "stale_evidence_probe": _ev["stale_evidence_probe"],
                "repro_max_abs_delta": _ev["protocol_reproduction"]["agreement_vs_published"][
                    "max_abs_delta"
                ],
                "like_for_like": _ev["protocol_reproduction"]["agreement_like_for_like"][
                    "all_pass"
                ],
                "repro_max_rel_delta": _ev["protocol_reproduction"]["agreement_vs_published"][
                    "max_rel_delta"
                ],
                "regimes": {
                    key: {
                        "max_rel_diff": value.get(
                            "max_rel_diff", value.get("forward_max_rel_diff")
                        ),
                        "pass": value["pass"],
                    }
                    for key, value in _ev["regimes"].items()
                },
                "arms": _ev["arm_separation_probe"],
                "metric_resolution": _ev["published_metric_resolution"],
            },
            indent=1,
        )
    )
