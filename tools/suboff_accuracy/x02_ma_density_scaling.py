#!/usr/bin/env python3
"""X02 - Mach-ladder thermodynamic consistency of the SUBOFF bare-hull fast path.

Supplement to lane H3 (which measures the Mach sensitivity of the force coefficient on the
compute queue).  This tool asks the cheaper, purely thermodynamic question on a small grid:

    does the density field of the production chain obey the isothermal-LBM Bernoulli relation
    ``ln(rho/rho0) = a + s (u_in^2 - |u|^2) / (2 c_s^2)`` with ``s = 1`` in the inviscid region
    ahead of and beside the bow, and does the amplitude of the density fluctuation scale as
    ``Ma^2`` (exponent 2.00)?  The stagnation density rise of an isothermal LBM is
    ``u_in^2 / (2 c_s^2) = Ma^2 / 2``.

Chain: the production soft-geometry chain that ``tensorlbm.suboff_fast_cpu`` executes step by
step (``differentiable_step(..., soft=fixed weight)`` + ``obstacle_force(probe, 1 - w)``), in its
eager form, single process: BGK collision -> soft NoDynamics mix -> pull streaming -> free-slip
lateral walls -> equilibrium inlet -> copy outlet -> probe -> soft bounce-back.  The self-test
cross-checks the final density field against the fast executor ``tensorlbm.suboff_fast_cpu``.

Region: fluid cells whose production weight is ``w >= thr`` (the soft band ``w < 1`` is a
partially frozen / partially reflecting medium, so the equation of state is only tested outside
it) and ``x_lo <= x <= x_nose - delta * L`` (upstream of the bow).  The distance ``delta`` from
the bow matters: close to the band the rotational layer diffused out of the partially frozen
medium breaks the inviscid relation, far from it the Bernoulli signal is weak.  The tool reports
the slope for ``delta/L in {0.15, 0.25, 0.40, 0.60}``; ``delta/L = 0.40`` with ``thr = 0.999`` is
the pre-declared primary region and ``thr = 0.99`` a wider sensitivity region.

Why a window average and a Mach separation: the impulsive start radiates a start-up acoustic
wave of amplitude ``~0.1 Ma`` that does not decay on the time scale of a small run and is
*linear* in ``Ma``, while the hydrodynamic density response is *quadratic*.  The tool therefore

1. averages ``rho``, ``u`` and ``ln rho`` over a window of ``84 L / c_s`` steps (7 longitudinal
   and 20 transverse acoustic round trips of the grid) after an equally long warm-up;
2. regresses the window-averaged ``ln rho`` on ``(u_in^2 - |u|^2) / (2 c_s^2)`` (direct slope);
3. separates the two ``Ma`` components cell by cell over the ladder
   ``F(x; Ma) = c1(x) Ma + c2(x) Ma^2`` and regresses the quadratic coefficient of ``ln rho`` on
   the quadratic coefficient of the regressor (robust slope), which removes whatever linear
   acoustic residual survived the averaging.

The ladder keeps the lattice Reynolds number fixed (so that the hydrodynamic field is
Ma-independent and the two components separate) and therefore lets the viscosity follow ``Ma``;
``Re = 400`` keeps ``tau - 0.5 >= 1.7e-3`` at every ladder point.

Usage
-----
``--selftest``            synthetic positive/negative controls + fast-executor cross-check
``--single L MA``         one run, writes ``<outdir>/x02_L<L>_ma<Ma>.npz`` (+ ``.json`` sidecar)
``--aggregate``           all runs found in ``--outdir`` -> evidence JSON + markdown report
``--ladder``              run the whole ladder in-process, then aggregate

Only ``--selftest`` and short smoke runs are meant for a login/container session; the ladder
belongs on the compute queue.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

CS = 1.0 / math.sqrt(3.0)
SCHEMA = "suboff-accuracy-x02-ma-density/v1"
MA_LIST = (0.025, 0.05, 0.075, 0.1)
L_LIST = (16, 24)
PRIMARY_THR = 0.999
DELTA = (0.15, 0.25, 0.40, 0.60)
PRIMARY_DELTA = 0.40
THRESHOLDS = {
    "slope_min": 0.97,
    "slope_max": 1.03,
    "exponent_min": 1.90,
    "exponent_max": 2.10,
    "grid_rel_diff_max": 0.02,
    "c2_rel_err_max": 0.05,
    "crosscheck_rel_max": 1.0e-4,
    "reynolds": 1000.0,
    "eps": 0.5,
    "delta_list": [0.15, 0.25, 0.40, 0.60],
    "primary_delta": 0.40,
    "ma_list": list(MA_LIST),
    "L_list": list(L_LIST),
    "primary_thr": PRIMARY_THR,
    "window_formula": "84*L/c_s steps (7 longitudinal and 20 transverse acoustic round trips)",
}


class _FixedWeight:
    """Minimal SoftGeometry: the production step only calls ``fluid_weight(nz, ny, nx, ...)``."""

    def __init__(self, w: torch.Tensor) -> None:
        self._w = w

    def fluid_weight(self, nz: int, ny: int, nx: int, dtype=None, device=None) -> torch.Tensor:
        assert (nz, ny, nx) == tuple(self._w.shape)
        return self._w


# --------------------------------------------------------------------------- #
# case construction
# --------------------------------------------------------------------------- #
def window_steps(L: float, mult: int = 84) -> int:
    """Averaging window: ``mult * L / c_s`` steps (integer acoustic round trips)."""
    return int(round(mult * float(L) / CS))


def build_case(L: float, ma: float, re: float = 1000.0, eps: float = 0.5) -> dict:
    """Grid, production fluid weight, region masks and lattice parameters of one ladder point."""
    u_in = ma * CS
    grid = SuboffGrid.big(float(L))
    w_np, r_over_l = fluid_weight_slab(grid, BASE_MULTS, eps)
    w = torch.from_numpy(w_np)
    xs = torch.arange(grid.nx)
    x_lo = max(2, int(round(0.1 * L)))
    x_nose = float(grid.cx) - 0.5 * float(L)
    regions = {}
    for d in DELTA:
        x_hi = int(math.floor(x_nose - float(d) * float(L)))
        x_ok = (xs >= x_lo) & (xs <= x_hi)
        regions["%g" % float(d)] = (w >= PRIMARY_THR) & x_ok.view(1, 1, -1)
    x_ok0 = (xs >= x_lo) & (xs <= int(math.floor(x_nose - float(DELTA[0]) * float(L))))
    regions["wide"] = (w >= 0.99) & x_ok0.view(1, 1, -1)
    return {
        "L": float(L),
        "ma": float(ma),
        "re": float(re),
        "eps": float(eps),
        "u_in": u_in,
        "tau": 0.5 + 3.0 * u_in * float(L) / float(re),
        "shape": (grid.nz, grid.ny, grid.nx),
        "grid": grid,
        "w": w,
        "r_over_l": r_over_l,
        "regions": regions,
        "x_lo": x_lo,
        "x_nose": x_nose,
        "x_hi": int(math.floor(x_nose - PRIMARY_DELTA * float(L))),
        "region_cells": {str(t): int(v.sum().item()) for t, v in regions.items()},
    }


def run_case(
    case: dict,
    steps_warm: int,
    steps_window: int,
    sample_every: int = 2,
    drag_every: int = 10,
    verbose: bool = True,
    threads: int = 0,
) -> dict:
    """Run the production chain and accumulate window averages of rho, u and ln rho."""
    if threads:
        torch.set_num_threads(int(threads))
    nz, ny, nx = case["shape"]
    u_in = case["u_in"]
    w = case["w"]
    rho0 = torch.ones((nz, ny, nx))
    f = equilibrium3d(
        rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0), torch.zeros_like(rho0)
    )
    soft = _FixedWeight(w)
    inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
    outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
    s = 1.0 - w
    acc = torch.zeros((6, nz, ny, nx), dtype=torch.float64)
    n_acc = 0
    drag_hist: list[list[float]] = []
    rho_mean_series: list[float] = []
    rho_probe_series: list[float] = []
    probe = (nz // 2, ny // 2, max(1, int(round(case["grid"].cx - 0.75 * case["L"]))))
    region = case["regions"]["%g" % PRIMARY_DELTA]
    t0 = time.perf_counter()
    with torch.no_grad():
        for n in range(1, int(steps_warm) + int(steps_window) + 1):
            f, probe_f = differentiable_step(
                f, case["tau"], None, return_probe=True, inlet=inlet, outlet=outlet, walls=walls, soft=soft
            )
            if n % drag_every == 0 or n == 1:
                drag_hist.append([int(n), float(obstacle_force(probe_f, s)[0].item())])
            if n > steps_warm and (n - steps_warm) % sample_every == 0:
                rho, ux, uy, uz = macroscopic3d(f)
                acc[0] += rho
                acc[1] += ux
                acc[2] += uy
                acc[3] += uz
                acc[4] += torch.log(rho)
                acc[5] += rho * rho
                n_acc += 1
                rho_mean_series.append(float(rho[region].mean().item()))
                rho_probe_series.append(float(rho[probe].item()))
            if verbose and (n % 500 == 0):
                print(
                    "  step %6d  %.1f s" % (n, time.perf_counter() - t0),
                    flush=True,
                )
    wall_s = time.perf_counter() - t0
    acc /= float(n_acc)
    out = {
        "rho_bar": acc[0].numpy().astype(np.float32),
        "ux_bar": acc[1].numpy().astype(np.float32),
        "uy_bar": acc[2].numpy().astype(np.float32),
        "uz_bar": acc[3].numpy().astype(np.float32),
        "lnrho_bar": acc[4].numpy().astype(np.float32),
        "rho2_bar": acc[5].numpy().astype(np.float32),
    }
    for t, m in case["regions"].items():
        out["region_%s" % t] = m.numpy()
    finite = bool(np.isfinite(out["rho_bar"]).all() and np.isfinite(out["ux_bar"]).all())
    rm = np.asarray(rho_mean_series, dtype=np.float64)
    rp = np.asarray(rho_probe_series, dtype=np.float64)
    meta = {
        "L": case["L"],
        "ma": case["ma"],
        "re": case["re"],
        "eps": case["eps"],
        "u_in": case["u_in"],
        "tau": case["tau"],
        "grid": list(case["shape"]),
        "r_over_l": case["r_over_l"],
        "region_cells": case["region_cells"],
        "x_lo": case["x_lo"],
        "x_hi": case["x_hi"],
        "steps_warm": int(steps_warm),
        "steps_window": int(steps_window),
        "sample_every": int(sample_every),
        "samples": int(n_acc),
        "s_per_step": wall_s / max(1, int(steps_warm) + int(steps_window)),
        "wall_s": wall_s,
        "finite": finite,
        "rho_mean_region": float(rm.mean()),
        "rho_mean_region_std": float(rm.std()),
        "rho_probe_std": float(rp.std()),
        "rho_bar_min": float(out["rho_bar"][region.numpy()].min()),
        "rho_bar_max": float(out["rho_bar"][region.numpy()].max()),
        "drag_first": drag_hist[0][1],
        "drag_last": drag_hist[-1][1],
        "drag_mean_window": float(
            np.mean([d for st, d in drag_hist if st > steps_warm]) if drag_hist else float("nan")
        ),
        "drag_series": drag_hist[-40:],
        "threads": int(torch.get_num_threads()),
        "torch": torch.__version__,
    }
    return {"fields": out, "meta": meta}


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #
def _linfit(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x.mean(), y.mean()
    dx, dy = x - xm, y - ym
    sxx = float((dx * dx).sum())
    syy = float((dy * dy).sum())
    sxy = float((dx * dy).sum())
    slope = sxy / sxx if sxx > 0 else float("nan")
    r = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
    return {
        "slope": slope,
        "intercept": float(ym - slope * xm),
        "r": r,
        "std_x": float(x.std()),
        "std_y": float(y.std()),
        "rms_y": float(np.sqrt((y * y).mean())),
        "mean_x": float(xm),
        "mean_y": float(ym),
        "n": int(x.size),
    }


def _region_key(fields: dict, name: str) -> str:
    key = "region_%s" % name
    if key not in fields:
        raise KeyError("no region mask %r" % key)
    return key


def fields_to_xy(fields: dict, u_in: float, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Y, X, region)`` with ``Y = ln rho_bar`` and ``X = (u_in^2 - |u_bar|^2) / (2 c_s^2)``."""
    rho = fields["rho_bar"].astype(np.float64)
    u2 = (
        fields["ux_bar"].astype(np.float64) ** 2
        + fields["uy_bar"].astype(np.float64) ** 2
        + fields["uz_bar"].astype(np.float64) ** 2
    )
    Y = np.log(rho)
    X = (u_in * u_in - u2) / (2.0 * CS * CS)
    return Y, X, fields[_region_key(fields, name)]


REGION_NAMES = tuple("%g" % d for d in DELTA) + ("wide",)
PRIMARY_REGION = "%g" % PRIMARY_DELTA


def _shell_masks(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Inner / outer radial shells split at a quarter of the cross-stream width."""
    nz, ny, nx = shape
    z, y = np.meshgrid(np.arange(nz), np.arange(ny), indexing="ij")
    r = np.sqrt((y - ny / 2.0 + 0.5) ** 2 + (z - nz / 2.0 + 0.5) ** 2)
    inner = np.repeat((r <= ny / 4.0)[:, :, None], nx, axis=2)
    return inner, ~inner


def analyze_fields(fields: dict, u_in: float, names: tuple[str, ...] = REGION_NAMES) -> dict:
    """Direct per-run regressions over each region, plus the inner / outer radial shells of the
    primary region and the slope between the two shell centroids."""
    res = {}
    for nm in names:
        Y, X, m = fields_to_xy(fields, u_in, nm)
        res["region_%s" % nm] = _linfit(X[m], Y[m])
    Y, X, m = fields_to_xy(fields, u_in, PRIMARY_REGION)
    inner, outer = _shell_masks(Y.shape)
    a_in = _linfit(X[m & inner], Y[m & inner])
    a_out = _linfit(X[m & outer], Y[m & outer])
    res["shell_inner"] = a_in
    res["shell_outer"] = a_out
    dx = a_in["mean_x"] - a_out["mean_x"]
    dy = a_in["mean_y"] - a_out["mean_y"]
    res["shell_between"] = {
        "slope": dy / dx if dx != 0 else float("nan"),
        "delta_x": dx,
        "delta_y": dy,
        "offset_variation": dy - dx,
    }
    return res


def ma_separation(runs: list[dict], region: str = PRIMARY_REGION) -> dict:
    """Cell-by-cell two-component fit ``F(x; Ma) = c1(x) Ma + c2(x) Ma^2`` over the ladder.

    ``runs`` is a list of ``{"ma": ..., "fields": ...}`` with identical grids.  Returns the
    regression of the quadratic coefficient of ``ln rho`` on the quadratic coefficient of the
    regressor (predicted slope 1), the linear (acoustic) residual fraction, the two-component
    fit of the region fluctuation and the naive log-log exponents.
    """
    mas = np.array([r["ma"] for r in runs], dtype=np.float64)
    order = np.argsort(mas)
    runs = [runs[i] for i in order]
    mas = mas[order]
    A = np.stack([mas, mas * mas], axis=1)  # (n, 2)
    pinv = np.linalg.pinv(A)  # (2, n)
    Ys, Xs = [], []
    for r in runs:
        Y, X, m = fields_to_xy(r["fields"], r["ma"] * CS, region)
        Ys.append(Y[m])
        Xs.append(X[m])
    Ym = np.stack(Ys, axis=0)  # (n, cells)
    Xm = np.stack(Xs, axis=0)
    cY = pinv @ Ym  # (2, cells): [alpha, beta]
    cX = pinv @ Xm
    fit = _linfit(cX[1], cY[1])
    resid = Ym - A @ cY
    ma_ref = float(mas.max())
    lin_rms = float(np.sqrt(((cY[0] * ma_ref) ** 2).mean()))
    quad_rms = float(np.sqrt(((cY[1] * ma_ref * ma_ref) ** 2).mean()))
    std_series = Ym.std(axis=1)
    coef_std = np.linalg.lstsq(A, std_series, rcond=None)[0]
    logfit_std = _linfit(np.log(mas), np.log(std_series))
    rms_series = np.sqrt((Ym * Ym).mean(axis=1))
    logfit_rms = _linfit(np.log(mas), np.log(rms_series))
    return {
        "ma_list": [float(v) for v in mas],
        "region": region,
        "cells": int(Ym.shape[1]),
        "slope_quad": fit["slope"],
        "intercept_quad": fit["intercept"],
        "r_quad": fit["r"],
        "std_xi": fit["std_x"],
        "std_beta": fit["std_y"],
        "quad_fluct_rel_deviation": float(
            np.sqrt((((cY[1] - cY[1].mean()) - (cX[1] - cX[1].mean())) ** 2).mean())
            / max(float(cX[1].std()), 1e-30)
        ),
        "quad_mean_beta": float(cY[1].mean()),
        "quad_mean_xi": float(cX[1].mean()),
        "fit_residual_rms": float(np.sqrt((resid * resid).mean())),
        "fit_rel_residual_at_ma_ref": float(np.sqrt((resid * resid).mean()) / quad_rms)
        if quad_rms > 0
        else float("nan"),
        "linear_rms_at_ma_ref": lin_rms,
        "quadratic_rms_at_ma_ref": quad_rms,
        "linear_fraction_at_ma_ref": lin_rms / quad_rms if quad_rms > 0 else float("nan"),
        "x_linear_rms_at_ma_ref": float(np.sqrt(((cX[0] * ma_ref) ** 2).mean())),
        "std_y_series": [float(v) for v in std_series],
        "std_two_component": {"c1": float(coef_std[0]), "c2": float(coef_std[1])},
        "std_loglog_exponent": logfit_std["slope"],
        "std_loglog_r": logfit_std["r"],
        "rms_y_series": [float(v) for v in rms_series],
        "rms_loglog_exponent": logfit_rms["slope"],
        "rms_loglog_r": logfit_rms["r"],
    }


# --------------------------------------------------------------------------- #
# synthetic controls (no solver)
# --------------------------------------------------------------------------- #
def _synthetic_ladder(
    ma_list=MA_LIST,
    shape=(6, 8, 10),
    slope: float = 1.0,
    linear_frac: float = 0.0,
    seed: int = 7,
    response: str = "quadratic",
) -> list[dict]:
    """Synthetic window-averaged fields: potential-flow-like velocity, EOS-consistent density.

    ``slope`` scales the Bernoulli response, ``linear_frac`` adds a linear-in-Ma acoustic
    residual of that fraction (relative to the synthetic amplitude scale ``1.5 Ma_max^2``, not the
    physical ``Ma^2/2``) with a fixed spatial pattern, and
    ``response="linear"`` makes the density response itself linear in Ma.
    """
    nz, ny, nx = shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    r2 = (y - ny / 2.0) ** 2 + (z - nz / 2.0) ** 2
    uh = 1.0 - 0.6 * np.exp(-r2 / 4.0) * (x < nx / 2.0)  # decelerated core ahead of the bow
    uh = uh + 0.25 * np.exp(-((x - nx / 2.0) ** 2 + r2) / 6.0)  # accelerated shoulder
    pattern = np.cos(2.0 * np.pi * x / nx) * np.cos(np.pi * y / ny)  # acoustic residual pattern
    fields = []
    for ma in ma_list:
        u_in = ma * CS
        u = u_in * uh
        X = (u_in * u_in - u * u) / (2.0 * CS * CS)
        if response == "linear":
            Y = slope * X * (ma / max(ma_list))
        else:
            Y = slope * X
        Y = Y + linear_frac * 1.5 * max(ma_list) ** 2 * (ma / max(ma_list)) * pattern
        rho = np.exp(Y)
        d = {
            "rho_bar": rho.astype(np.float32),
            "ux_bar": u.astype(np.float32),
            "uy_bar": np.zeros(shape, dtype=np.float32),
            "uz_bar": np.zeros(shape, dtype=np.float32),
        }
        for nm in REGION_NAMES:
            d["region_%s" % nm] = np.ones(shape, dtype=bool)
        fields.append({"ma": ma, "fields": d})
    return fields


def selftest_synthetic() -> dict:
    """Positive and negative controls of the analysis functions."""
    out = {}
    pos = _synthetic_ladder(slope=1.0, linear_frac=0.0)
    direct = [analyze_fields(r["fields"], r["ma"] * CS)["region_%s" % PRIMARY_REGION]["slope"] for r in pos]
    sep = ma_separation(pos)
    ok = all(abs(d - 1.0) < 1e-3 for d in direct)
    ok = ok and abs(sep["slope_quad"] - 1.0) < 1e-3
    ok = ok and abs(sep["std_loglog_exponent"] - 2.0) < 1e-2
    out["positive_clean"] = {
        "direct_slopes": direct,
        "slope_quad": sep["slope_quad"],
        "exponent_std": sep["std_loglog_exponent"],
        "pass": bool(ok),
    }
    pos2 = _synthetic_ladder(slope=1.0, linear_frac=0.02)
    sep2 = ma_separation(pos2)
    out["positive_moderate_acoustic_residual"] = {
        "slope_quad": sep2["slope_quad"],
        "exponent_std": sep2["std_loglog_exponent"],
        "exponent_raw_rms": sep2["rms_loglog_exponent"],
        "linear_fraction": sep2["linear_fraction_at_ma_ref"],
        "pass": bool(abs(sep2["slope_quad"] - 1.0) < 1e-3),
        "note": "robust slope must stay 1; the naive exponent is reported, not gated",
    }
    pos3 = _synthetic_ladder(slope=1.0, linear_frac=0.3)
    sep2b = ma_separation(pos3)
    out["stress_strong_acoustic_residual"] = {
        "slope_quad": sep2b["slope_quad"],
        "exponent_std": sep2b["std_loglog_exponent"],
        "linear_fraction": sep2b["linear_fraction_at_ma_ref"],
        "pass": bool(abs(sep2b["slope_quad"] - 1.0) < 1e-3),
        "note": "robust slope must stay 1 even when the linear residual dominates at the top Ma",
    }
    for name, sl in (("negative_slope_half", 0.5), ("negative_slope_two", 2.0)):
        sepn = ma_separation(_synthetic_ladder(slope=sl))
        out[name] = {
            "slope_quad": sepn["slope_quad"],
            "pass": bool(
                not (THRESHOLDS["slope_min"] <= sepn["slope_quad"] <= THRESHOLDS["slope_max"])
            ),
        }
    sep5 = ma_separation(_synthetic_ladder(slope=1.0, response="linear"))
    out["negative_linear_response"] = {
        "exponent_std": sep5["std_loglog_exponent"],
        "pass": bool(
            not (THRESHOLDS["exponent_min"] <= sep5["std_loglog_exponent"] <= THRESHOLDS["exponent_max"])
        ),
    }
    out["all_pass"] = bool(all(v["pass"] for v in out.values() if isinstance(v, dict)))
    return out


# --------------------------------------------------------------------------- #
# fast-executor cross-check
# --------------------------------------------------------------------------- #
def _production_weight_written_out(grid: SuboffGrid, eps: float) -> torch.Tensor:
    """The production SDF -> weight mapping written out independently of ``fluid_weight_slab``."""
    from tensorlbm.diff_voxelize import _SUBOFF_L_FT, DiffParams, suboff_component_sdfs

    params = DiffParams.from_values(BASE_MULTS, requires_grad=False, device="cpu", dtype=torch.float32)
    phi = suboff_component_sdfs(grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32)["hull"]
    ratio = phi / (float(_SUBOFF_L_FT) / float(grid.length)) / eps
    w = torch.sigmoid(ratio)
    return torch.where(ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)).detach()


def selftest_fast_executor_crosscheck(L: float = 12.0, steps: int = 40, re: float = 1000.0) -> dict:
    """Compare the eager chain used here with ``tensorlbm.suboff_fast_cpu`` on a tiny case."""
    ma = 0.05
    u_in = ma * CS
    case = build_case(L, ma, re=re)
    nz, ny, nx = case["shape"]
    w = case["w"]
    rho0 = torch.ones((nz, ny, nx))
    f = equilibrium3d(
        rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0), torch.zeros_like(rho0)
    )
    soft = _FixedWeight(w)
    inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
    outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
    with torch.no_grad():
        for _ in range(steps):
            f = differentiable_step(
                f, case["tau"], None, inlet=inlet, outlet=outlet, walls=walls, soft=soft
            )
    rho_tool = f.sum(0).numpy().astype(np.float64)
    w_ref = _production_weight_written_out(case["grid"], case["eps"])
    w_diff = float(np.abs(w_ref.numpy().astype(np.float64) - w.numpy().astype(np.float64)).max())
    with tempfile.TemporaryDirectory() as tmp:
        f_file = os.path.join(tmp, "f.npy")
        env = dict(os.environ)
        pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = os.path.join(pkg_root, "src") + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [
            sys.executable, "-m", "tensorlbm.suboff_fast_cpu",
            "--L", str(L), "--P", "1", "--threads", "2", "--pin", "none",
            "--steps", str(steps), "--re", str(re), "--u-in", "%.12g" % u_in,
            "--dump-final", f_file,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0 or not os.path.exists(f_file):
            return {"pass": False, "error": (proc.stdout + proc.stderr)[-600:]}
        f_fast = np.load(f_file)
    rho_fast = f_fast.astype(np.float64).sum(axis=0)
    rho_diff = float(np.abs(rho_fast - rho_tool).max())
    res = {
        "grid": [nz, ny, nx],
        "steps": steps,
        "ma": ma,
        "re": re,
        "rho_max_abs_diff": rho_diff,
        "rho_rel_diff": rho_diff / float(np.abs(rho_fast).max()),
        "w_max_abs_diff": w_diff,
    }
    res["pass"] = bool(
        res["rho_rel_diff"] <= THRESHOLDS["crosscheck_rel_max"]
        and w_diff <= THRESHOLDS["crosscheck_rel_max"]
    )
    return res


# --------------------------------------------------------------------------- #
# io helpers
# --------------------------------------------------------------------------- #
def _tag(L: float, ma: float) -> str:
    return "x02_L%g_ma%g" % (float(L), float(ma))


def run_single(
    L: float,
    ma: float,
    outdir: str,
    re: float,
    eps: float,
    warm_mult: int,
    window_mult: int,
    steps_warm: int | None,
    steps_window: int | None,
    sample_every: int,
    threads: int,
    verbose: bool,
) -> dict:
    case = build_case(L, ma, re=re, eps=eps)
    sw = int(steps_window) if steps_window else window_steps(L, window_mult)
    if steps_warm is not None:
        st = int(steps_warm)
    else:
        st = sw if warm_mult <= 0 else window_steps(L, warm_mult)
    out = run_case(case, st, sw, sample_every=sample_every, verbose=verbose, threads=threads)
    os.makedirs(outdir, exist_ok=True)
    npz = os.path.join(outdir, _tag(L, ma) + ".npz")
    np.savez_compressed(npz, **out["fields"])
    meta = dict(out["meta"])
    meta["npz"] = os.path.basename(npz)
    meta["analysis"] = analyze_fields(out["fields"], case["u_in"])
    with open(os.path.join(outdir, _tag(L, ma) + ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return {"npz": npz, "meta": meta, "fields": out["fields"]}


def load_runs(outdir: str) -> list[dict]:
    runs = []
    for name in sorted(os.listdir(outdir)):
        if not (name.startswith("x02_L") and name.endswith(".npz")):
            continue
        d = np.load(os.path.join(outdir, name))
        fields = {k: d[k] for k in d.files}
        side = os.path.join(outdir, name[:-4] + ".json")
        meta = json.load(open(side, encoding="utf-8")) if os.path.exists(side) else {}
        runs.append({"npz": name, "meta": meta, "fields": fields, "ma": float(meta["ma"]), "L": float(meta["L"])})
    return runs


def _extra(path: str) -> dict | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def node_class() -> dict:
    try:
        kb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1])
    except Exception:  # pragma: no cover - non-Linux
        return {"mem_total_gb": None, "node_class": None}
    gb = kb / 1048576.0
    if 480.0 <= gb <= 700.0:
        cls = "fast" if gb < 560.0 else "slow"
    else:
        cls = "unclassified"  # outside the two documented memory classes of the campaign
    return {"mem_total_gb": round(gb, 1), "node_class": cls}


# --------------------------------------------------------------------------- #
# aggregate -> evidence
# --------------------------------------------------------------------------- #
def aggregate(runs: list[dict], out_json: str, out_md: str | None, extra: dict | None = None) -> dict:
    by_L: dict[float, list[dict]] = {}
    for r in runs:
        by_L.setdefault(float(r["meta"]["L"]), []).append(r)
    run_rows = []
    for L in sorted(by_L):
        for r in sorted(by_L[L], key=lambda q: q["meta"]["ma"]):
            m = r["meta"]
            row = {k: m[k] for k in (
                "L", "ma", "re", "eps", "u_in", "tau", "grid", "r_over_l", "region_cells",
                "x_lo", "x_nose", "x_hi", "steps_warm", "steps_window", "samples", "s_per_step",
                "wall_s", "finite", "rho_mean_region", "rho_mean_region_std", "rho_probe_std",
                "rho_bar_min", "rho_bar_max", "drag_first", "drag_last", "drag_mean_window",
                "threads", "torch",
            ) if k in m}
            row["analysis"] = analyze_fields(r["fields"], m["u_in"])  # always recomputed from the fields
            run_rows.append(row)
    sep: dict[str, dict[str, dict]] = {}
    prim: dict[float, dict] = {}
    for L in sorted(by_L):
        if len(by_L[L]) >= 3:  # the two-component fit needs at least one redundant Mach number
            sep["%g" % L] = {nm: ma_separation(by_L[L], nm) for nm in REGION_NAMES}
            prim[L] = sep["%g" % L][PRIMARY_REGION]
    c2_rows = []
    for L in sorted(prim):
        c2 = prim[L]["std_beta"]
        pred = prim[L]["std_xi"]
        c2_rows.append({"L": L, "c2": c2, "prediction": pred, "rel_err": abs(c2 - pred) / max(abs(pred), 1e-30)})
    grid = {}
    Ls = sorted(by_L)
    if len(Ls) >= 2:
        common = sorted({r["meta"]["ma"] for r in by_L[Ls[0]]} & {r["meta"]["ma"] for r in by_L[Ls[1]]})
        d_a = float(np.mean([row["analysis"]["region_%s" % PRIMARY_REGION]["slope"] for row in run_rows
                             if row["L"] == Ls[0] and row["ma"] in common]))
        d_b = float(np.mean([row["analysis"]["region_%s" % PRIMARY_REGION]["slope"] for row in run_rows
                             if row["L"] == Ls[1] and row["ma"] in common]))
        grid = {
            "L_pair": [Ls[0], Ls[1]],
            "common_ma": common,
            "direct_slope_mean": [d_a, d_b],
            "direct_rel_diff": abs(d_a - d_b) / max(abs(d_b), 1e-30),
        }
        if Ls[0] in prim and Ls[1] in prim:
            s_a, s_b = prim[Ls[0]]["slope_quad"], prim[Ls[1]]["slope_quad"]
            grid.update({"slope_quad": [s_a, s_b], "rel_diff": abs(s_a - s_b) / max(abs(s_b), 1e-30)})
    direct_primary = [
        (row["L"], row["ma"], row["analysis"]["region_%s" % PRIMARY_REGION]["slope"]) for row in run_rows
    ]
    # the registered naive-exponent criterion needs a ladder with at least three Mach numbers
    naive_ok = bool(prim) and all(
        THRESHOLDS["exponent_min"] <= v["std_loglog_exponent"] <= THRESHOLDS["exponent_max"]
        for v in prim.values()
    )
    registered = {
        "direct_slope_in_band": all(
            THRESHOLDS["slope_min"] <= s <= THRESHOLDS["slope_max"] for _, _, s in direct_primary
        ),
        "naive_exponent_in_band": naive_ok,
        "direct_grid_rel_diff_ok": (not grid) or grid["direct_rel_diff"] <= THRESHOLDS["grid_rel_diff_max"],
        "all_finite": all(row["finite"] for row in run_rows),
    }
    amended = {
        "robust_slope_in_band": bool(prim) and all(
            THRESHOLDS["slope_min"] <= v["slope_quad"] <= THRESHOLDS["slope_max"] for v in prim.values()
        ),
        "c2_matches_bernoulli": bool(c2_rows) and all(r["rel_err"] <= THRESHOLDS["c2_rel_err_max"] for r in c2_rows),
        "robust_grid_rel_diff_ok": ("rel_diff" in grid) and grid["rel_diff"] <= THRESHOLDS["grid_rel_diff_max"],
        "all_finite": all(row["finite"] for row in run_rows),
    }
    doc = {
        "schema": SCHEMA,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "lane": "X02",
        "chain": "differentiable_step(soft=fixed production weight) + obstacle_force (eager form of tensorlbm.suboff_fast_cpu)",
        "quantity": "time-averaged ln(rho) versus (u_in^2-|u|^2)/(2 c_s^2) upstream of the bow, outside the soft band",
        "stagnation_density_rise": "Ma^2/2 (isothermal LBM: delta rho/rho0 = u_in^2/(2 c_s^2))",
        "ct_normalization": "not applicable: no C_T is reported (short diagnostic window, drag is a diagnostic only)",
        "thresholds": THRESHOLDS,
        "node": node_class(),
        "runs": run_rows,
        "ma_separation": sep,
        "ladders_without_separation": ["%g" % L for L in sorted(by_L) if L not in prim],
        "c2_check": c2_rows,
        "grid_independence": grid,
        "registered_checks": registered,
        "amended_checks": amended,
        "verdict_registered": "PASS" if all(registered.values()) else "FAIL",
        "verdict_amended": "PASS" if all(amended.values()) else "FAIL",
    }
    if extra:
        doc.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    if out_md:
        write_markdown(doc, out_md)
    return doc


def write_markdown(doc: dict, path: str) -> None:
    lines = []
    a = lines.append
    a("# X02 - Mach-ladder thermodynamic consistency of the SUBOFF bare-hull fast path")
    a("")
    a("Generated %s by `tools/suboff_accuracy/x02_ma_density_scaling.py` (numbers injected, no hand copy)."
      % doc["generated_utc"])
    a("")
    a("Verdict (registered criteria): **%s**; verdict (amended criteria): **%s**."
      % (doc["verdict_registered"], doc["verdict_amended"]))
    a("")
    a("## Chain and quantity")
    a("")
    a("- chain: %s" % doc["chain"])
    a("- quantity: %s" % doc["quantity"])
    a("- stagnation density rise of the isothermal lattice: %s" % doc["stagnation_density_rise"])
    a("- window: %s" % doc["thresholds"]["window_formula"])
    a("- primary region: production weight `w >= %g`, `x_lo <= x <= x_nose - %g L`"
      % (doc["thresholds"]["primary_thr"], doc["thresholds"]["primary_delta"]))
    a("- Reynolds number held at %g (viscosity follows Ma)." % doc["thresholds"]["reynolds"])
    a("- no C_T is reported; the drag history is a diagnostic only and is not stationary.")
    a("")
    a("## Runs")
    a("")
    a("| L | Ma | tau | grid | steps | s/step | direct slope d=0.15 | d=0.25 | d=0.40 | d=0.60 | wide (w>=0.99) | std X (d=0.40) | std Y (d=0.40) |")
    a("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in doc["runs"]:
        an = row["analysis"]
        a("| %g | %.3f | %.5f | %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.3e | %.3e |" % (
            row["L"], row["ma"], row["tau"], "x".join(str(v) for v in row["grid"]),
            row["steps_warm"] + row["steps_window"], row["s_per_step"],
            an["region_0.15"]["slope"], an["region_0.25"]["slope"], an["region_0.4"]["slope"],
            an["region_0.6"]["slope"], an["region_wide"]["slope"],
            an["region_0.4"]["std_x"], an["region_0.4"]["std_y"]))
    a("")
    a("## Radial shells of the primary region")
    a("")
    a("| L | Ma | slope inner shell | slope outer shell | slope between shells | offset variation (Y-X, inner minus outer) |")
    a("|---:|---:|---:|---:|---:|---:|")
    for row in doc["runs"]:
        an = row["analysis"]
        if "shell_inner" not in an:
            continue
        a("| %g | %.3f | %.4f | %.4f | %.4f | %.3e |" % (
            row["L"], row["ma"], an["shell_inner"]["slope"], an["shell_outer"]["slope"],
            an["shell_between"]["slope"], an["shell_between"]["offset_variation"]))
    a("")
    a("## Mach separation (linear acoustic residual removed cell by cell)")
    a("")
    a("`c2` is the spatial standard deviation of the cell-wise quadratic coefficient of `ln rho`; the")
    a("prediction is the same statistic of the Bernoulli regressor, so their ratio is the robust slope.")
    a("")
    a("| L | region | robust slope | r | linear fraction at Ma_max | fit rel residual | exponent (std) | exponent (raw RMS) | c2 (std beta) | Bernoulli c2 (std xi) | c2 rel err |")
    a("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    c2map = {r["L"]: r for r in doc["c2_check"]}
    for L, regs in doc["ma_separation"].items():
        for nm, v in regs.items():
            if nm == PRIMARY_REGION:
                c = c2map[float(L)]
                a("| %s | %s | %.4f | %.4f | %.3f | %.3f | %.4f | %.4f | %.4f | %.4f | %.3f |" % (
                    L, nm, v["slope_quad"], v["r_quad"], v["linear_fraction_at_ma_ref"],
                    v["fit_rel_residual_at_ma_ref"], v["std_loglog_exponent"], v["rms_loglog_exponent"],
                    c["c2"], c["prediction"], c["rel_err"]))
            else:
                a("| %s | %s | %.4f | %.4f | %.3f | %.3f | %.4f | %.4f | - | - | - |" % (
                    L, nm, v["slope_quad"], v["r_quad"], v["linear_fraction_at_ma_ref"],
                    v["fit_rel_residual_at_ma_ref"], v["std_loglog_exponent"], v["rms_loglog_exponent"]))
    a("")
    if doc["grid_independence"]:
        g = doc["grid_independence"]
        a("Grid independence (primary region, common Ma %s): direct mean slope L=%g %.4f, L=%g %.4f, "
          "relative difference %.4f." % (", ".join("%.3f" % v for v in g["common_ma"]),
             g["L_pair"][0], g["direct_slope_mean"][0], g["L_pair"][1], g["direct_slope_mean"][1], g["direct_rel_diff"]))
        if "slope_quad" in g:
            a("Robust slope L=%g %.4f, L=%g %.4f, relative difference %.4f (gate %.2f)."
              % (g["L_pair"][0], g["slope_quad"][0], g["L_pair"][1], g["slope_quad"][1], g["rel_diff"],
                 doc["thresholds"]["grid_rel_diff_max"]))
        a("")
    if doc.get("ladders_without_separation"):
        a("Ladders without a Mach separation (fewer than three Mach numbers): %s."
          % ", ".join(doc["ladders_without_separation"]))
        a("")
    a("## Checks")
    a("")
    a("Registered criteria:")
    for k, v in doc["registered_checks"].items():
        a("- %s: %s" % (k, "PASS" if v else "FAIL"))
    a("")
    a("Amended criteria (acoustic-residual-robust):")
    for k, v in doc["amended_checks"].items():
        a("- %s: %s" % (k, "PASS" if v else "FAIL"))
    a("")
    a("Node class: %s (MemTotal %s GB)." % (doc["node"]["node_class"], doc["node"]["mem_total_gb"]))
    a("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))



# --------------------------------------------------------------------------- #
# figures (report material; reads the run directory and the evidence JSON)
# --------------------------------------------------------------------------- #
def make_figures(runs: list[dict], evidence: dict, out_png: str) -> str:
    """Four panels: density slice, Y-versus-X scatter, slope versus bow distance, amplitude versus Ma."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_L: dict[float, list[dict]] = {}
    for r in runs:
        by_L.setdefault(float(r["meta"]["L"]), []).append(r)
    Ls = sorted(by_L)
    an_by = {(float(row["L"]), float(row["ma"])): row["analysis"] for row in evidence["runs"]}
    top = max(Ls)
    r_top = max(by_L[top], key=lambda q: q["meta"]["ma"])
    ma_top = float(r_top["meta"]["ma"])
    fields = r_top["fields"]
    nz, ny, nx = fields["rho_bar"].shape
    Y, X, m = fields_to_xy(fields, ma_top * CS, PRIMARY_REGION)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    a0 = ax[0, 0]
    rho = fields["rho_bar"].astype(np.float64)
    im = a0.imshow(
        (rho[nz // 2] - 1.0) * 1e3, origin="lower", cmap="RdBu_r", aspect="auto",
        extent=[0, nx, 0, ny],
    )
    a0.axvline(float(r_top["meta"]["x_hi"]), color="k", lw=1.0, ls="--")
    a0.set_title("time-averaged density, mid-plane, L=%g Ma=%.3f" % (top, ma_top))
    a0.set_xlabel("x (cells)")
    a0.set_ylabel("y (cells)")
    fig.colorbar(im, ax=a0, label="(rho - 1) x 1e3")
    a1 = ax[0, 1]
    xs, ys = X[m], Y[m]
    step = max(1, xs.size // 20000)
    a1.scatter(xs[::step], ys[::step], s=1, alpha=0.3, label="region cells")
    fit = _linfit(xs, ys)
    xx = np.linspace(float(xs.min()), float(xs.max()), 50)
    a1.plot(xx, fit["intercept"] + fit["slope"] * xx, "r-", lw=1.5,
            label="direct fit, slope %.3f" % fit["slope"])
    a1.plot(xx, fit["intercept"] + xx, "k--", lw=1.0, label="slope 1 reference")
    a1.set_xlabel("X = (u_in^2 - |u|^2) / (2 c_s^2)")
    a1.set_ylabel("Y = ln(rho_bar)")
    a1.set_title("Bernoulli relation, far region (delta/L = %g)" % PRIMARY_DELTA)
    a1.legend(fontsize=8)
    a2 = ax[1, 0]
    sep_Ls = [L for L in Ls if "%g" % L in evidence["ma_separation"]]
    for L in sep_Ls:
        regs = evidence["ma_separation"]["%g" % L]
        ds = [float(k) for k in regs if k != "wide"]
        ss = [regs[k]["slope_quad"] for k in regs if k != "wide"]
        a2.plot(ds, ss, "o-", label="robust slope, L=%g" % L)
    for L in Ls:
        ds = [float(nm) for nm in REGION_NAMES if nm != "wide"]
        ss = [float(np.mean([an_by[(float(r["meta"]["L"]), float(r["meta"]["ma"]))]["region_%s" % nm]["slope"]
                             for r in by_L[L]])) for nm in ds]
        a2.plot(ds, ss, "s--", alpha=0.6, label="direct slope (mean), L=%g" % L)
    a2.axhspan(THRESHOLDS["slope_min"], THRESHOLDS["slope_max"], color="0.85", label="gate [0.97, 1.03]")
    a2.axhline(1.0, color="k", lw=0.8, ls=":")
    a2.set_xlabel("region stops delta/L ahead of the bow")
    a2.set_ylabel("slope")
    a2.set_title("slope versus bow distance (robust and direct)")
    a2.legend(fontsize=8)
    a3 = ax[1, 1]
    for L in Ls:
        series = sorted((r["meta"]["ma"], an_by[(float(r["meta"]["L"]), float(r["meta"]["ma"]))]["region_%s" % PRIMARY_REGION]["std_y"])
                        for r in by_L[L])
        a3.loglog([q[0] for q in series], [q[1] for q in series], "o-", label="fluctuation std, L=%g" % L)
    if sep_Ls:
        top_sep = max(sep_Ls)
        ma_ref = np.array(evidence["ma_separation"]["%g" % top_sep][PRIMARY_REGION]["ma_list"])
        base = evidence["ma_separation"]["%g" % top_sep][PRIMARY_REGION]["std_y_series"][-1]
    else:
        ma_ref = np.array(sorted(r["meta"]["ma"] for r in by_L[top]))
        base = max(an_by[(float(r["meta"]["L"]), float(r["meta"]["ma"]))]["region_%s" % PRIMARY_REGION]["std_y"]
                   for r in by_L[top])
    a3.loglog(ma_ref, base * (ma_ref / ma_ref[-1]) ** 2, "k--", lw=1.0, label="Ma^2 reference")
    a3.set_xlabel("Ma")
    a3.set_ylabel("std of ln(rho_bar) over the region")
    a3.set_title("amplitude scaling")
    a3.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png



def re_summary(outdir: str, out_json: str) -> dict:
    """Direct slopes of runs that differ only in the Reynolds number (same L, same Ma)."""
    rows = []
    for name in sorted(os.listdir(outdir)):
        if not (name.startswith("x02_L") and name.endswith(".json")):
            continue
        m = json.load(open(os.path.join(outdir, name), encoding="utf-8"))
        row = {"L": m["L"], "ma": m["ma"], "re": m["re"], "tau": m["tau"], "grid": m["grid"],
               "steps": m["steps_warm"] + m["steps_window"], "s_per_step": m["s_per_step"],
               "wall_s": m["wall_s"], "finite": m["finite"]}
        for nm in REGION_NAMES:
            a = m["analysis"]["region_%s" % nm]
            row["slope_%s" % nm] = a["slope"]
            row["std_x_%s" % nm] = a["std_x"]
            row["std_y_%s" % nm] = a["std_y"]
        rows.append(row)
    rows.sort(key=lambda r: r["re"])
    doc = {"schema": "suboff-accuracy-x02-re-sweep/v1",
           "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
           "note": "Reynolds sweep at fixed L and Ma; the far-region slope excess is expected to fall "
                   "as 1/Re if it is viscous and to stay constant if it is not",
           "runs": rows}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    return doc


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--single", nargs=2, type=float, metavar=("L", "MA"))
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--outdir", default="x02_runs")
    ap.add_argument("--out-json", default="docs/suboff_accuracy/X02_ma_density_scaling.json")
    ap.add_argument("--out-md", default="docs/suboff_accuracy/X02_ma_density_scaling.md")
    ap.add_argument("--L", nargs="*", type=float, default=list(L_LIST))
    ap.add_argument("--ma", nargs="*", type=float, default=list(MA_LIST))
    ap.add_argument("--re", type=float, default=THRESHOLDS["reynolds"])
    ap.add_argument("--eps", type=float, default=THRESHOLDS["eps"])
    ap.add_argument("--warm-mult", type=int, default=84, help="warm-up = warm_mult*L/c_s steps (0 = same as window)")
    ap.add_argument("--window-mult", type=int, default=84)
    ap.add_argument("--steps-warm", type=int, default=None)
    ap.add_argument("--steps-window", type=int, default=None)
    ap.add_argument("--sample-every", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--figure", default="", help="write the four-panel figure to this PNG and exit")
    ap.add_argument("--re-summary", default="", help="summarise a Reynolds sweep found in this directory")
    ap.add_argument("--extra-json", default="", help="JSON file merged into the evidence document")
    ap.add_argument("--selftest-json", default="", help="write the self-test result to this file")
    a = ap.parse_args(argv)

    if a.re_summary:
        doc = re_summary(a.re_summary, a.out_json)
        for r in doc["runs"]:
            print("X02_RE re=%g tau=%.6f slope0.15=%.4f slope0.40=%.4f slope0.60=%.4f finite=%s" % (
                r["re"], r["tau"], r["slope_0.15"], r["slope_0.4"], r["slope_0.6"], r["finite"]))
        return 0

    if a.figure:
        runs = load_runs(a.outdir)
        doc = json.load(open(a.out_json, encoding="utf-8"))
        print("X02_FIGURE " + make_figures(runs, doc, a.figure))
        return 0

    if a.selftest:
        syn = selftest_synthetic()
        print("SELFTEST_SYNTHETIC " + json.dumps(syn))
        cross = selftest_fast_executor_crosscheck()
        print("SELFTEST_CROSSCHECK " + json.dumps(cross))
        ok = bool(syn["all_pass"] and cross["pass"])
        print("SELFTEST_RESULT %s" % ("PASS" if ok else "FAIL"))
        if a.selftest_json:
            with open(a.selftest_json, "w", encoding="utf-8") as fh:
                json.dump({"synthetic": syn, "fast_executor_crosscheck": cross, "pass": ok}, fh, indent=1)
        return 0 if ok else 1

    if a.single:
        L, ma = a.single
        r = run_single(
            L, ma, a.outdir, a.re, a.eps, a.warm_mult, a.window_mult,
            a.steps_warm, a.steps_window, a.sample_every, a.threads, not a.quiet,
        )
        m = r["meta"]
        key = "region_%s" % PRIMARY_REGION
        print("X02_SINGLE %s slope=%+.5f r=%+.4f stdX=%.3e stdY=%.3e wall_s=%.1f finite=%s" % (
            os.path.basename(r["npz"]), m["analysis"][key]["slope"], m["analysis"][key]["r"],
            m["analysis"][key]["std_x"], m["analysis"][key]["std_y"], m["wall_s"], m["finite"]))
        return 0 if m["finite"] else 1

    if a.ladder:
        for L in a.L:
            for ma in a.ma:
                run_single(
                    L, ma, a.outdir, a.re, a.eps, a.warm_mult, a.window_mult,
                    a.steps_warm, a.steps_window, a.sample_every, a.threads, not a.quiet,
                )
        runs = load_runs(a.outdir)
        doc = aggregate(runs, a.out_json, a.out_md, _extra(a.extra_json))
        print("X02_VERDICT registered=%s amended=%s" % (doc["verdict_registered"], doc["verdict_amended"]))
        return 0 if doc["verdict_amended"] == "PASS" else 1

    if a.aggregate:
        runs = load_runs(a.outdir)
        if not runs:
            print("no runs found in %s" % a.outdir)
            return 2
        doc = aggregate(runs, a.out_json, a.out_md, _extra(a.extra_json))
        print("X02_VERDICT registered=%s amended=%s" % (doc["verdict_registered"], doc["verdict_amended"]))
        return 0 if doc["verdict_amended"] == "PASS" else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
