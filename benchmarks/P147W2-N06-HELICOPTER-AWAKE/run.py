#!/usr/bin/env python3
"""P147-W2-N06 HELICOPTER_AWAKE — helicopter deck wind environment CFD
verification: cube calibration (C1) + SFS2 superstructure CAP 437 margin
matrix (C2) + fail-closed ship types without baseline (C3).

One-click reproduction
----------------------
    # full run (cluster / no wall-clock limit)
    PYTHONPATH=src python benchmarks/P147W2-N06-HELICOPTER-AWAKE/run.py --case all
    # per-case (each fits a short local window) then assemble
    PYTHONPATH=src python .../run.py --case cube
    PYTHONPATH=src python .../run.py --case sfs2
    PYTHONPATH=src python .../run.py --case failclosed
    PYTHONPATH=src python .../run.py --case assemble
    # quick smoke (tiny grid, few steps)
    PYTHONPATH=src python .../run.py --case all --smoke

What it does
------------
1. **Cube calibration (C1)** — a single cube in uniform flow is run with the
   wall-modelled Smagorinsky D3Q19 LBM solver (``tensorlbm.wind_load_lng``).
   The streamwise velocity is accumulated *online* (mean + second moment) so
   the turbulence intensity ``TI = u_rms/|u_mean|*100`` is a real,
   time-resolved quantity, not a placeholder.  C1 passes when the free-stream
   (incoming-flow) TI is <= 10 %.
2. **SFS2 superstructure (C2)** — the SFS2 simplified frigate superstructure
   is voxelised and run; deck-level mean wind speed and TI are extracted and
   the CAP 437 margin matrix is emitted point-by-point (one record per deck
   grid point).
3. **Fail-closed (C3)** — a ship type with no baseline data is graded: every
   deck point must come back Zone 3 (Red) with reason
   ``no_baseline_fail_closed``.

Outputs (written next to this file)
-----------------------------------
* ``partial_cube.json`` / ``partial_sfs2.json`` / ``partial_failclosed.json``
* ``results.json``  — zero-hand-copy source of every reported number
* ``verdict.json``  — machine-readable PASS/FAIL per acceptance criterion
* ``figures/*.png`` — mean velocity profile, TI field, CAP 437 zone map
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402

from tensorlbm.helicopter_deck_wind import (  # noqa: E402
    ShipTypeBaseline,
    extract_deck_statistics,
    pointwise_margin_matrix,
    sfs2_geometry,
)
from tensorlbm.wind_load_lng import (  # noqa: E402
    LatticeUnits,
    WindLoadSolver,
    cube_case,
    voxelise,
)


# ---------------------------------------------------------------------------
# Online velocity-statistics accumulator (memory O(nz*ny*nx), not O(n_t*...))
# ---------------------------------------------------------------------------

class VelocityStats:
    """Accumulate mean and RMS of a velocity field over time, online."""

    def __init__(self, shape):
        self.sum_u = np.zeros(shape, dtype=np.float64)
        self.sum_u2 = np.zeros(shape, dtype=np.float64)
        self.n = 0

    def add(self, u_phys):
        u_phys = np.asarray(u_phys, dtype=np.float64)
        self.sum_u += u_phys
        self.sum_u2 += u_phys ** 2
        self.n += 1

    @property
    def ready(self):
        return self.n >= 2

    def result(self):
        u_mean = self.sum_u / self.n
        var = np.maximum(self.sum_u2 / self.n - u_mean ** 2, 0.0)
        u_rms = np.sqrt(var)
        ti = 100.0 * u_rms / np.maximum(np.abs(u_mean), 1e-6)
        return {"u_mean": u_mean, "u_rms": u_rms, "ti_percent": ti,
                "n_samples": int(self.n)}


def run_lbm_with_stats(solver, n_steps, avg_from):
    """Run the solver, accumulating velocity statistics from ``avg_from``.

    Returns ``(coeff_summary, stats, run_s)`` where ``stats`` carries the
    physical mean velocity, RMS and TI fields (shape (3, nz, ny, nx)).
    """
    nz, ny, nx = solver.geom.nz, solver.geom.ny, solver.geom.nx
    acc = VelocityStats((3, nz, ny, nx))
    scale = solver.units.u_phys / solver.units.u_lat
    t0 = time.time()
    for _ in range(n_steps):
        solver.step()
        if solver.step_count >= avg_from:
            _, u = solver.macroscopic(solver.f)
            acc.add(u.cpu().numpy() * scale)
    run_s = time.time() - t0
    coeff = solver.coefficient_summary(from_index=avg_from)
    return coeff, acc.result(), run_s


# ---------------------------------------------------------------------------
# C1 — cube calibration
# ---------------------------------------------------------------------------

def run_cube(args):
    print(f"[C1] cube: cells/side={args.cube_cells}, domain={args.cube_domain}, "
          f"Re-target={args.cube_re}, steps={args.cube_steps}", flush=True)
    domain = tuple(float(v) for v in args.cube_domain.split(","))
    geom = cube_case(side=1.0, cells_per_side=args.cube_cells, domain=domain)
    units = LatticeUnits.from_reynolds(
        dx=geom.dx, re_target=args.cube_re, length_m=1.0, u_lat=args.u_lat)
    solver = WindLoadSolver(
        geom, units,
        ref_areas=(geom.area_frontal, geom.area_lateral),
        ref_breadth_height=(geom.breadth, geom.height),
        cs_smag=args.cs, wall_model=True, wall_feedback=True,
        normalise_outflow=True, u_clip=args.u_clip)
    coeff, stats, run_s = run_lbm_with_stats(
        solver, args.cube_steps, args.cube_avg_from)

    u_mean = stats["u_mean"]          # (3, nz, ny, nx) m/s
    ti = stats["ti_percent"]          # (3, nz, ny, nx) %
    u_stream = u_mean[0]              # streamwise component
    ti_stream = ti[0]

    dx = geom.dx
    x = geom.origin[0] + (np.arange(geom.nx) + 0.5) * dx
    # cube occupies x in [4.0, 5.0] m (side=1.0, x0=4.0*side)
    fs_mask = (x >= 1.0) & (x <= 3.5)          # free stream (upstream)
    wake_mask = (x >= 5.5) & (x <= domain[0] - 0.5)  # wake (downstream)
    fluid = ~geom.solid
    fs_mask3 = np.broadcast_to(fs_mask[None, None, :], ti_stream.shape) & fluid
    wake_mask3 = np.broadcast_to(wake_mask[None, None, :], ti_stream.shape) & fluid

    ti_fs = float(np.mean(ti_stream[fs_mask3]))
    ti_wake = float(np.mean(ti_stream[wake_mask3]))
    ti_max = float(np.max(ti_stream[fluid]))

    # centreline mean-velocity profile (y = centre, z = cube mid-height)
    j_c = geom.ny // 2
    z_c = int(round(2.5))  # centre_height = 2.5 sides -> cell index
    profile_x = x
    profile_u = u_stream[z_c, j_c, :]

    c1_pass = bool(ti_fs <= 10.0)
    print(f"[C1] free-stream TI = {ti_fs:.3f} %  (criterion <= 10 %) -> "
          f"{'PASS' if c1_pass else 'FAIL'}", flush=True)
    print(f"[C1] wake TI = {ti_wake:.3f} %, max TI = {ti_max:.3f} %, "
          f"Cd = {coeff['C_X']:.4f}, n_samples = {stats['n_samples']}", flush=True)

    res = {
        "case": "cube_calibration",
        "criterion": "C1",
        "geometry": {"side_m": 1.0, "cells_per_side": args.cube_cells,
                     "domain_m": list(domain), "dx_m": float(geom.dx),
                     "grid_xyz": [geom.nx, geom.ny, geom.nz]},
        "settings": {"re_target": args.cube_re, "u_lat": args.u_lat,
                     "u_phys_ms": float(units.u_phys),
                     "re_phys": float(units.re_phys(1.0)),
                     "cs_smag": args.cs, "steps": args.cube_steps,
                     "avg_from": args.cube_avg_from,
                     "collision": "BGK + Smagorinsky", "velocity_set": "D3Q19"},
        "results": {
            "ti_freestream_percent": ti_fs,
            "ti_wake_percent": ti_wake,
            "ti_max_percent": ti_max,
            "cd_measured": float(coeff["C_X"]),
            "cd_reference": 1.05,
            "cd_error_rel": abs(coeff["C_X"] - 1.05) / 1.05,
            "n_samples": int(stats["n_samples"]),
            "centreline_profile": {
                "x_m": profile_x.tolist(),
                "u_ms": profile_u.tolist(),
            },
        },
        "c1_pass": c1_pass,
        "timing_s": run_s,
    }
    _save_partial("partial_cube.json", res)
    _fig_cube(res, u_stream, ti_stream, x, fluid, fs_mask, wake_mask)
    return res


# ---------------------------------------------------------------------------
# C2 — SFS2 superstructure + CAP 437 pointwise margin matrix
# ---------------------------------------------------------------------------

def run_sfs2(args):
    print(f"[C2] sfs2: dx={args.sfs2_dx} m, steps={args.sfs2_steps}, "
          f"heading={args.wind_heading} deg", flush=True)
    sfs2 = sfs2_geometry(scale=1.0)
    boxes = sfs2.to_lng_boxes()
    geom = voxelise(boxes, args.sfs2_dx, args.wind_heading,
                    margin_upstream=args.margin_up, margin_downstream=args.margin_down,
                    margin_side=args.margin_side, margin_top=args.margin_top)
    units = LatticeUnits.from_velocity(
        dx=geom.dx, u_phys=args.u_phys, u_lat=args.u_lat)
    solver = WindLoadSolver(
        geom, units,
        ref_areas=(geom.area_frontal, geom.area_lateral),
        ref_breadth_height=(geom.breadth, geom.height),
        cs_smag=args.cs, wall_model=True, wall_feedback=True,
        normalise_outflow=True, u_clip=args.u_clip)
    coeff, stats, run_s = run_lbm_with_stats(
        solver, args.sfs2_steps, args.sfs2_avg_from)

    u_mean = stats["u_mean"]          # (3, nz, ny, nx) m/s
    ti = stats["ti_percent"]
    speed = np.sqrt((u_mean ** 2).sum(axis=0))   # (nz, ny, nx) m/s
    u_rms_speed = np.sqrt((stats["u_rms"] ** 2).sum(axis=0))
    ti_speed = 100.0 * u_rms_speed / np.maximum(speed, 1e-6)

    # deck plane: first fluid layer above the ground (z = 0)
    k_deck = 0
    x = geom.origin[0] + (np.arange(geom.nx) + 0.5) * geom.dx
    y = geom.origin[1] + (np.arange(geom.ny) + 0.5) * geom.dx
    dx0, dx1, dy0, dy1 = sfs2.deck_location
    ix0 = int(np.searchsorted(x, dx0))
    ix1 = int(np.searchsorted(x, dx1))
    iy0 = int(np.searchsorted(y, dy0))
    iy1 = int(np.searchsorted(y, dy1))
    ix0, ix1 = max(0, ix0), min(geom.nx, ix1)
    iy0, iy1 = max(0, iy0), min(geom.ny, iy1)

    u_deck = speed[k_deck, iy0:iy1, ix0:ix1]
    ti_deck = ti_speed[k_deck, iy0:iy1, ix0:ix1]
    x_deck = x[ix0:ix1]
    y_deck = y[iy0:iy1]

    baseline = ShipTypeBaseline(
        ship_type="SFS2", has_baseline=True,
        source="SFS2 wind-tunnel air-wake programme (Forrest & Owen 2010)",
        ti_reference_percent=10.0)
    deck_stats = extract_deck_statistics(
        u_field=u_deck, x_coords=x_deck, y_coords=y_deck,
        wind_heading_deg=args.wind_heading, u_rms_field=None)
    # overwrite the estimated RMS/TI with the *real* time-resolved TI
    deck_stats.u_rms_ms = ti_deck / 100.0 * np.maximum(u_deck, 1e-6)
    deck_stats.ti_percent = ti_deck

    matrix = pointwise_margin_matrix(deck_stats, fail_closed=True,
                                     baseline=baseline)
    c2_pass = bool(matrix["n_points"] > 0
                  and all("zone" in p for p in matrix["points"]))
    print(f"[C2] deck points = {matrix['n_points']}, zones = "
          f"{matrix['zone_counts']}, u_max = {float(u_deck.max()):.2f} m/s, "
          f"TI_max = {float(ti_deck.max()):.1f} % -> "
          f"{'PASS' if c2_pass else 'FAIL'}", flush=True)

    res = {
        "case": "sfs2_superstructure",
        "criterion": "C2",
        "geometry": sfs2.to_dict(),
        "voxel": geom.to_dict(),
        "settings": {"dx_m": float(geom.dx), "u_phys_ms": args.u_phys,
                     "u_lat": args.u_lat, "cs_smag": args.cs,
                     "steps": args.sfs2_steps, "avg_from": args.sfs2_avg_from,
                     "wind_heading_deg": args.wind_heading,
                     "collision": "BGK + Smagorinsky", "velocity_set": "D3Q19"},
        "coefficients": {k: float(coeff[k]) for k in
                         ("C_X", "C_Y", "C_K", "C_N")},
        "deck_statistics": deck_stats.to_dict(),
        "cap437_margin_matrix": {
            "zone_counts": matrix["zone_counts"],
            "zone_fractions": matrix["zone_fractions"],
            "n_points": matrix["n_points"],
            "points": matrix["points"],
        },
        "c2_pass": c2_pass,
        "timing_s": run_s,
    }
    _save_partial("partial_sfs2.json", res)
    _fig_sfs2(res, u_deck, ti_deck, x_deck, y_deck, matrix["zone_matrix"])
    return res


# ---------------------------------------------------------------------------
# C3 — fail-closed ship type without baseline
# ---------------------------------------------------------------------------

def run_fail_closed(args):
    ny, nx = args.fc_grid
    x = np.linspace(0.0, 6.0, nx)
    y = np.linspace(-1.5, 1.5, ny)
    u_field = np.ones((ny, nx)) * 12.0     # would grade Green if allowed
    ti_field = np.ones((ny, nx)) * 6.0
    stats = extract_deck_statistics(
        u_field=u_field, x_coords=x, y_coords=y,
        wind_heading_deg=0.0, u_rms_field=0.06 * u_field)
    no_baseline = ShipTypeBaseline(ship_type="UNKNOWN-TYPE",
                                   has_baseline=False, source="")
    matrix = pointwise_margin_matrix(stats, fail_closed=True,
                                     baseline=no_baseline)
    all_red = bool(np.all(matrix["zone_matrix"] == 3))
    all_reason = bool(all(p["reason"] == "no_baseline_fail_closed"
                          for p in matrix["points"]))
    c3_pass = bool(all_red and all_reason)
    print(f"[C3] no-baseline ship type: all Zone 3 = {all_red}, "
          f"reason consistent = {all_reason} -> "
          f"{'PASS' if c3_pass else 'FAIL'}", flush=True)
    res = {
        "case": "fail_closed_no_baseline",
        "criterion": "C3",
        "ship_type": "UNKNOWN-TYPE",
        "has_baseline": False,
        "n_points": matrix["n_points"],
        "zone_counts": matrix["zone_counts"],
        "all_zone3": all_red,
        "reason": "no_baseline_fail_closed",
        "c3_pass": c3_pass,
    }
    _save_partial("partial_failclosed.json", res)
    return res


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _save_partial(name, res):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)


def _fig_cube(res, u_stream, ti_stream, x, fluid, fs_mask, wake_mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    prof = res["results"]["centreline_profile"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(prof["x_m"], prof["u_ms"], "b-", lw=2)
    ax[0].axvline(4.0, color="gray", ls="--", lw=1)
    ax[0].axvline(5.0, color="gray", ls="--", lw=1)
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("u (m/s)")
    ax[0].set_title("Cube: centreline mean velocity")
    ax[0].grid(alpha=0.3)
    z_slice = ti_stream.shape[0] // 2
    y_ax = np.linspace(0.0, 1.0, ti_stream.shape[1])
    im = ax[1].pcolormesh(x, y_ax, ti_stream[z_slice],
                          shading="auto", cmap="viridis")
    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("y (normalised)")
    ax[1].set_title(f"Cube: streamwise TI (%) mid-z  "
                    f"FS={res['results']['ti_freestream_percent']:.2f}%")
    fig.colorbar(im, ax=ax[1], label="TI (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "cube_profile_ti.png"), dpi=110)
    plt.close(fig)


def _fig_sfs2(res, u_deck, ti_deck, x_deck, y_deck, zone_matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    im = ax[0].pcolormesh(x_deck, y_deck, ti_deck, shading="auto",
                          cmap="viridis")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].set_title("SFS2 deck: turbulence intensity (%)")
    fig.colorbar(im, ax=ax[0], label="TI (%)")
    im2 = ax[1].pcolormesh(x_deck, y_deck, zone_matrix, shading="auto",
                           cmap="coolwarm", vmin=1, vmax=3)
    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("y (m)")
    ax[1].set_title("SFS2 deck: CAP 437 zone (1=Green,3=Red)")
    fig.colorbar(im2, ax=ax[1], label="zone")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "sfs2_deck_cap437.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# assemble
# ---------------------------------------------------------------------------

def assemble(args):
    cube = _load_partial("partial_cube.json")
    sfs2 = _load_partial("partial_sfs2.json")
    fc = _load_partial("partial_failclosed.json")
    results = {
        "schema": "tensorlbm.helicopter_deck_wind/p147w2-n06",
        "node": "P147-W2-N06-HELICOPTER_AWAKE",
        "mission_id": 34220,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "smoke": bool(args.smoke),
        "cube": cube,
        "sfs2": sfs2,
        "fail_closed": fc,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    verdict = {
        "node": "P147-W2-N06-HELICOPTER_AWAKE",
        "smoke": bool(args.smoke),
        "criteria": {
            "C1_cube_ti_le_10pct": {
                "pass": cube["c1_pass"],
                "value_percent": cube["results"]["ti_freestream_percent"],
                "threshold_percent": 10.0,
            },
            "C2_cap437_pointwise_matrix": {
                "pass": sfs2["c2_pass"],
                "n_points": sfs2["cap437_margin_matrix"]["n_points"],
                "zone_counts": sfs2["cap437_margin_matrix"]["zone_counts"],
            },
            "C3_no_baseline_fail_closed": {
                "pass": fc["c3_pass"],
                "all_zone3": fc["all_zone3"],
            },
        },
        "overall_pass": bool(cube["c1_pass"] and sfs2["c2_pass"]
                             and fc["c3_pass"]),
    }
    with open(os.path.join(HERE, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, sort_keys=True)
    print(f"[assemble] overall_pass = {verdict['overall_pass']} "
          f"(smoke={args.smoke})", flush=True)
    return verdict


def _load_partial(name):
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="P147-W2-N06 HELICOPTER_AWAKE")
    ap.add_argument("--case", choices=["cube", "sfs2", "failclosed",
                                       "assemble", "all"], default="all")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny grid / few steps (pipeline check only)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--u-lat", type=float, default=0.08)
    ap.add_argument("--cs", type=float, default=0.16)
    ap.add_argument("--u-clip", type=float, default=0.25)
    ap.add_argument("--u-phys", type=float, default=15.0)
    ap.add_argument("--wind-heading", type=float, default=0.0)
    # cube
    ap.add_argument("--cube-cells", type=int, default=8)
    ap.add_argument("--cube-domain", default="10,4,4")
    ap.add_argument("--cube-re", type=float, default=20000.0)
    ap.add_argument("--cube-steps", type=int, default=1200)
    ap.add_argument("--cube-avg-from", type=int, default=500)
    # sfs2
    ap.add_argument("--sfs2-dx", type=float, default=0.75)
    ap.add_argument("--sfs2-steps", type=int, default=800)
    ap.add_argument("--sfs2-avg-from", type=int, default=400)
    ap.add_argument("--margin-up", type=float, default=20.0)
    ap.add_argument("--margin-down", type=float, default=40.0)
    ap.add_argument("--margin-side", type=float, default=15.0)
    ap.add_argument("--margin-top", type=float, default=15.0)
    # fail-closed grid
    ap.add_argument("--fc-grid", type=int, nargs=2, default=[8, 12])
    args = ap.parse_args()

    if args.smoke:
        args.cube_cells = 6
        args.cube_domain = "10,4,4"
        args.cube_steps = 300
        args.cube_avg_from = 150
        args.sfs2_dx = 1.0
        args.sfs2_steps = 200
        args.sfs2_avg_from = 100
        args.threads = 8

    torch.set_num_threads(args.threads)

    if args.case in ("cube", "all"):
        run_cube(args)
    if args.case in ("sfs2", "all"):
        run_sfs2(args)
    if args.case in ("failclosed", "all"):
        run_fail_closed(args)
    if args.case in ("assemble", "all"):
        verdict = assemble(args)
        print(f"[done] overall_pass = {verdict['overall_pass']} "
              f"(smoke={args.smoke})", flush=True)
        return 0 if verdict["overall_pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
