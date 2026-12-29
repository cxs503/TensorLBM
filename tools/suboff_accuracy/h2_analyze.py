#!/usr/bin/env python3
"""Analyze H2 SUBOFF force histories and optional final-field diagnostics.

The module is deliberately domain-specific to the H2 lane and does not modify the
solver.  It consumes the existing executor's FX history and SRES record, applies
the frozen stationarity protocol, and optionally reconstructs near-wall diagnostics
from the executor's final population dump.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CT_REF = 0.003142
CT_NORMALIZATION = "mean_total_x_force/(0.5*rho0*u_in^2*wetted_area_lu2)"


def _ci95_student_t(values: np.ndarray) -> tuple[float, float, str]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return (float("nan"), float("nan"), "insufficient_blocks")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    try:
        from scipy.stats import t

        half = float(t.ppf(0.975, n - 1) * sd / math.sqrt(n))
        method = "student_t"
    except Exception:
        half = float(1.96 * sd / math.sqrt(n))
        method = "normal_1.96"
    return mean - half, mean + half, method


def parse_fx(path: str | Path) -> np.ndarray:
    arr = np.loadtxt(path, comments="#", dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 10:
        raise ValueError(f"expected 10 FX columns, got {arr.shape[1]}")
    return arr


def force_stationarity(
    fx: np.ndarray,
    *,
    warm_steps: int,
    flow_steps: float,
    total_steps: int,
) -> dict[str, Any]:
    """Apply the frozen H2 stationarity criteria to post-warmup FX samples."""
    if flow_steps <= 0:
        raise ValueError("flow_steps must be positive")
    steps = fx[:, 0]
    ct = fx[:, 1]
    order = np.argsort(steps)
    steps, ct = steps[order], ct[order]
    if ct.size < 4 or not np.isfinite(ct).all():
        return {
            "stationary": False,
            "reason": "insufficient_or_nonfinite_samples",
            "n_samples": int(ct.size),
        }

    mean = float(ct.mean())
    mid = 0.5 * (steps[0] + steps[-1])
    left = ct[steps <= mid]
    right = ct[steps > mid]
    split_diff_pct = float(abs(right.mean() - left.mean()) / abs(mean) * 100.0)
    slope = float(np.polyfit(steps - steps[0], ct, 1)[0])
    trend_pct = float(abs(slope * (steps[-1] - steps[0])) / abs(mean) * 100.0)

    block_ids = np.floor((steps - 1.0) / flow_steps).astype(int)
    block_means = np.array([ct[block_ids == b].mean() for b in np.unique(block_ids)])
    lo, hi, ci_method = _ci95_student_t(block_means)
    ci95_pct = float((hi - lo) / 2.0 / abs(mean) * 100.0)
    warm_flow = float(warm_steps / flow_steps)
    sample_flow = float((steps[-1] - steps[0] + 1.0) / flow_steps)
    window_fraction = float(total_steps / max(1, warm_steps + total_steps))
    n_blocks = int(block_means.size)

    checks = {
        "warmup_at_least_2_flow": warm_flow >= 2.0,
        "window_at_least_20pct": window_fraction >= 0.20,
        "at_least_8_blocks": n_blocks >= 8,
        "split_half_at_most_2pct": split_diff_pct <= 2.0,
        "trend_at_most_1pct": trend_pct <= 1.0,
        "ci95_at_most_1pct": ci95_pct <= 1.0,
    }
    return {
        "stationary": bool(all(checks.values())),
        "reason": "pass" if all(checks.values()) else "frozen_criteria_failed",
        "n_samples": int(ct.size),
        "warmup_flow_throughs": warm_flow,
        "sample_window_flow_throughs": sample_flow,
        "sample_window_fraction_of_total": window_fraction,
        "split_half_mean_difference_pct": split_diff_pct,
        "linear_trend_over_window_pct": trend_pct,
        "block_count": n_blocks,
        "block_mean_ct": float(block_means.mean()),
        "ci95_ct": [float(lo), float(hi)],
        "ci95_pct": ci95_pct,
        "ci95_method": ci_method,
        "checks": checks,
    }


def _velocity_at(f: np.ndarray, lattice_c: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Trilinearly interpolate velocity from a D3Q19 population array."""
    coords = np.asarray(coords, dtype=float)
    z0 = np.floor(coords[:, 0]).astype(int)
    y0 = np.floor(coords[:, 1]).astype(int)
    x0 = np.floor(coords[:, 2]).astype(int)
    tz = coords[:, 0] - z0
    ty = coords[:, 1] - y0
    tx = coords[:, 2] - x0
    nz, ny, nx = f.shape[1:]
    z0 = np.clip(z0, 0, nz - 2)
    y0 = np.clip(y0, 0, ny - 2)
    x0 = np.clip(x0, 0, nx - 2)
    tz = np.clip(tz, 0.0, 1.0)
    ty = np.clip(ty, 0.0, 1.0)
    tx = np.clip(tx, 0.0, 1.0)
    rho = np.zeros(coords.shape[0], dtype=float)
    mom = np.zeros((coords.shape[0], 3), dtype=float)
    for dz in (0, 1):
        wz = tz if dz else 1.0 - tz
        for dy in (0, 1):
            wy = ty if dy else 1.0 - ty
            for dx in (0, 1):
                wx = tx if dx else 1.0 - tx
                w = wz * wy * wx
                pop = f[:, z0 + dz, y0 + dy, x0 + dx].T.astype(float)
                rho += w * pop.sum(axis=1)
                mom += w[:, None] * (pop @ lattice_c)
    return mom / rho[:, None]


def _quantiles(values: np.ndarray) -> dict[str, float]:
    q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "mean": float(values.mean()),
        "p05": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "max": float(values.max()),
    }


def field_diagnostics(
    npy_path: str | Path,
    *,
    L: float,
    Re: float,
    u_in: float,
    rho0: float,
    y_off: float = 0.0,
    shell_model: float = 4.0,
    wake_len_frac: float = 0.25,
    wake_slope: float = 0.05,
) -> dict[str, Any]:
    """Reconstruct y+, shear-sign, and three near-wall profiles from a final field."""
    import torch

    from tensorlbm import gemm_step as gs
    from tensorlbm import wall_model_geom as wg
    from tensorlbm import wall_model_lbm as wm
    from tensorlbm.suboff_wallmodel_cpu import SuboffGrid

    f = np.load(npy_path, mmap_mode="r")
    grid = SuboffGrid.big(float(L))
    grid_shape = (grid.nz, grid.ny, grid.nx)
    if f.shape[1:] != grid_shape:
        raise ValueError(f"field shape {f.shape[1:]} does not match grid {grid_shape}")
    rev = wg.suboff_revolution(float(L))
    geom = wg.build_wall_geometry_slab(
        grid,
        0,
        rev,
        y_off=y_off,
        shell_model=shell_model,
        wake_len_frac=wake_len_frac,
        wake_slope=wake_slope,
    )
    nz, ny, nx = grid_shape
    ff = geom.first_flat.cpu().numpy().astype(int)
    coords = np.column_stack((ff // (ny * nx), (ff // nx) % ny, ff % nx)).astype(float)
    nrm = geom.nrm.cpu().numpy().T.astype(float)
    y1 = geom.y1.cpu().numpy().astype(float)
    u1 = _velocity_at(f, gs.C, coords)
    un = np.sum(u1 * nrm, axis=1, keepdims=True)
    ut1 = u1 - un * nrm
    ut_mag = np.linalg.norm(ut1, axis=1)
    nu = u_in * float(L) / float(Re)
    utau = wm.u_tau_from_ut(
        torch.from_numpy(ut_mag),
        torch.from_numpy(y1),
        torch.tensor(nu, dtype=torch.float32),
    ).cpu().numpy()
    yplus = y1 * utau / nu

    u2 = _velocity_at(f, gs.C, coords + nrm)
    du = u2 - u1
    du_t = du - np.sum(du * nrm, axis=1, keepdims=True) * nrm
    shear_x = du_t[:, 0]
    x_over_l = coords[:, 2] / float(L)
    nbins = 40
    bins = np.linspace(0.0, 1.0, nbins + 1)
    bin_id = np.clip(np.digitize(x_over_l, bins) - 1, 0, nbins - 1)
    shear_bins = []
    for b in range(nbins):
        mask = bin_id == b
        shear_bins.append(
            {
                "x_over_l_center": float(0.5 * (bins[b] + bins[b + 1])),
                "count": int(mask.sum()),
                "mean_shear_x": float(shear_x[mask].mean()) if mask.any() else None,
                "negative_fraction": float(np.mean(shear_x[mask] < 0.0)) if mask.any() else None,
            }
        )
    sign_changes = []
    valid_bins = [b for b in range(nbins) if shear_bins[b]["count"] >= 3]
    for b0, b1 in zip(valid_bins[:-1], valid_bins[1:]):
        s0 = shear_bins[b0]["mean_shear_x"]
        s1 = shear_bins[b1]["mean_shear_x"]
        if s0 is not None and s1 is not None and s0 * s1 < 0.0:
            sign_changes.append(
                {
                    "from_x_over_l": shear_bins[b0]["x_over_l_center"],
                    "to_x_over_l": shear_bins[b1]["x_over_l_center"],
                    "from_mean_shear_x": s0,
                    "to_mean_shear_x": s1,
                }
            )

    profiles = []
    center_z = 0.5 * (nz - 1)
    for station in (0.25, 0.50, 0.75):
        mask = (np.abs(x_over_l - station) <= 0.025) & (
            np.abs(coords[:, 0] - center_z) <= max(2.0, 0.02 * nz)
        )
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            profiles.append({"x_over_l": station, "status": "no_first_layer_cells"})
            continue
        if idx.size > 50:
            score = np.abs(x_over_l[idx] - station) + 0.1 * np.abs(coords[idx, 0] - center_z) / nz
            idx = idx[np.argsort(score)[:50]]
        offsets = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
        sample_coords = []
        sample_dist = []
        for i in idx:
            for off in offsets:
                sample_coords.append(coords[i] + nrm[i] * off)
                sample_dist.append(y1[i] + off)
        sample_coords = np.asarray(sample_coords)
        us = _velocity_at(f, gs.C, sample_coords)
        uns = np.sum(us * np.repeat(nrm[idx], offsets.size, axis=0), axis=1, keepdims=True)
        uts = us - uns * np.repeat(nrm[idx], offsets.size, axis=0)
        uts_mag = np.linalg.norm(uts, axis=1).reshape(idx.size, offsets.size)
        mean_ut = uts_mag.mean(axis=0)
        utau_med = float(np.median(utau[idx]))
        yp = np.asarray(sample_dist).reshape(idx.size, offsets.size).mean(axis=0) * utau_med / nu
        reichardt = wm.uplus_reichardt(torch.from_numpy(yp.astype(np.float32))).cpu().numpy()
        loglaw = wm.uplus_log(torch.from_numpy(yp.astype(np.float32))).cpu().numpy()
        profiles.append(
            {
                "x_over_l": station,
                "status": "ok",
                "n_cells": int(idx.size),
                "u_tau_median": utau_med,
                "wall_distance": np.asarray(sample_dist).reshape(idx.size, offsets.size).mean(axis=0).tolist(),
                "y_plus": yp.tolist(),
                "u_t_mean": mean_ut.tolist(),
                "u_plus_measured": (mean_ut / max(utau_med, 1e-30)).tolist(),
                "u_plus_reichardt": reichardt.tolist(),
                "u_plus_log": loglaw.tolist(),
            }
        )

    return {
        "status": "ok",
        "snapshot_only": True,
        "n_first_layer_cells": int(ff.size),
        "nu_physical": nu,
        "y_plus": _quantiles(yplus),
        "near_wall_shear_x": {
            "definition": "x component of tangential velocity difference between first cell and one cell along inward normal",
            "negative_fraction": float(np.mean(shear_x < 0.0)),
            "bins": shear_bins,
            "sign_changes": sign_changes,
        },
        "profiles": profiles,
    }


def analyze_case(
    fx_path: str | Path,
    summary: dict[str, Any],
    *,
    warm_steps: int,
    npy_path: str | Path | None = None,
) -> dict[str, Any]:
    fx = parse_fx(fx_path)
    L = float(summary["L"])
    u_in = float(summary["u_in"])
    flow_steps = L / u_in
    stationarity = force_stationarity(
        fx,
        warm_steps=warm_steps,
        flow_steps=flow_steps,
        total_steps=int(summary["steps"]),
    )
    mean_fx, mean_ffx, mean_fpx = (float(fx[:, i].mean()) for i in (1, 4, 7))
    area = float(summary["area"])
    qdyn_area = 0.5 * float(summary.get("rho0", 1.0)) * u_in**2 * area
    ct = mean_fx / qdyn_area
    out: dict[str, Any] = {
        "anchor": "LBM-SUBOFF-BENCH",
        "lane": "H2",
        "run_id": summary.get("tag"),
        "L": L,
        "P": int(summary["P"]),
        "Re": float(summary["re"]),
        "nu_physical": float(summary["nu"]),
        "nu_floor": float(summary["nu_floor"]),
        "wall_treatment": summary.get("h2_wall_treatment", "pure_bounceback" if bool(summary.get("slip")) is False else "wall_model"),
        "ct_normalization": CT_NORMALIZATION,
        "C_T": ct,
        "C_T_ref": CT_REF,
        "rel_err": abs(ct - CT_REF) / CT_REF,
        "force_means": {
            "total_x": mean_fx,
            "momentum_exchange_tangential_x": mean_ffx,
            "momentum_exchange_normal_x": mean_fpx,
            "closure_residual_x": mean_fx - mean_ffx - mean_fpx,
        },
        "stationarity": stationarity,
        "solver_summary": summary,
    }
    if npy_path is not None:
        out["near_wall_diagnostics"] = field_diagnostics(
            npy_path,
            L=L,
            Re=float(summary["re"]),
            u_in=u_in,
            rho0=float(summary.get("rho0", 1.0)),
            y_off=float(summary.get("y_off", 0.0)),
            shell_model=4.0,
            wake_len_frac=0.25,
            wake_slope=0.05,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fx", required=True)
    ap.add_argument("--summary", required=True, help="JSON file containing the SRES object")
    ap.add_argument("--warm", type=int, required=True)
    ap.add_argument("--npy", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    result = analyze_case(args.fx, summary, warm_steps=args.warm, npy_path=args.npy or None)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": result["run_id"], "C_T": result["C_T"], "stationary": result["stationarity"]["stationary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
