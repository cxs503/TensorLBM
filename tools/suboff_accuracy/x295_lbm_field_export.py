#!/usr/bin/env python3
"""X295 — LBM-side field snapshot exporter (multi-solver landing point 1).

Runs a small SUBOFF bare-hull D3Q19 MRT case (same setup as
``tensorlbm.suboff_validation_runner``), then samples the LBM field
(trilinear interpolation) exactly at the reference dataset's query points
(hull-cp points, wake-station points, centreplane points) and exports a
snapshot in the reference's non-dimensional layout.

Non-dimensionalisation matches the reference README:
  lengths / L_hull, velocities / U_inf, rho = 1, p = kinematic, Cp = 2 p / U_inf^2.
  x_L = (x - x_bow) / L_hull, y_L = (y - cy) / L_hull, z_L = (z - cz) / L_hull,
  theta = atan2(z_L, y_L).

The LBM lattice -> non-dimensional map:
  x_lattice = x_bow + x_L * L_hull,  y_lattice = cy + y_L * L_hull,
  z_lattice = cz + z_L * L_hull,  where x_bow = cx - L_hull/2.

This is a pipeline demonstration at micro scale (coarse grid, low Re,
non-stationary). It makes NO physics/accuracy claim; the production field
comparison uses the same exporter at production resolution.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tensorlbm.boundaries3d import (
    bounce_back_cells_3d,
    make_channel_wall_mask_3d,
    zou_he_inlet_velocity_3d,
    zou_he_outlet_pressure_3d,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.solver import advance_populations
from tensorlbm.solver3d import collide_mrt3d, correct_mass3d, stream3d
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_validation_runner import SuboffValidationConfig


def _run_micro(config: SuboffValidationConfig):
    device = torch.device(config.device)
    cx = config.nx * 0.35
    cy = config.ny / 2.0
    cz = config.nz / 2.0
    solid, stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=config.nx, ny=config.ny, nz=config.nz,
        cx=cx, cy=cy, cz=cz,
        length=config.hull_length,
        device=str(device),
    )
    solid = solid.to(device)
    wall_mask = make_channel_wall_mask_3d(config.nz, config.ny, config.nx, solid, device=device)

    rho0 = torch.ones((config.nz, config.ny, config.nx), device=device)
    ux0 = torch.full_like(rho0, config.u_in)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    ux0[solid] = 0.0
    f = equilibrium3d(rho0, ux0, uy0, uz0)
    initial_mass = float(f.sum().item())
    tau = config.tau

    for step in range(1, config.n_steps + 1):
        f = advance_populations(
            f,
            collision=lambda populations: collide_mrt3d(populations, tau=tau),
            streaming=stream3d,
        )
        f = bounce_back_cells_3d(f, solid)
        f = zou_he_inlet_velocity_3d(f, config.u_in)
        f = zou_he_outlet_pressure_3d(f)
        f = bounce_back_cells_3d(f, wall_mask)
        if step % 10 == 0:
            f = correct_mass3d(f, initial_mass)

    geom = {"cx": cx, "cy": cy, "cz": cz, "length": config.hull_length,
            "nx": config.nx, "ny": config.ny, "nz": config.nz,
            "u_in": config.u_in,
            "stats": {k: v for k, v in stats.items()
                      if isinstance(v, (int, float))}}
    return f, solid, geom


class FieldSampler:
    """Trilinear sampler of the LBM macroscopic field in lattice indices."""

    def __init__(self, f, geom):
        rho, ux, uy, uz = macroscopic3d(f)
        self.p = ((rho - 1.0) / 3.0).cpu().numpy()
        self.ux = ux.cpu().numpy()
        self.uy = uy.cpu().numpy()
        self.uz = uz.cpu().numpy()
        self.geom = geom
        self.nz, self.ny, self.nx = self.ux.shape

    def _trilinear(self, arr, x, y, z):
        nx, ny, nz = self.nx, self.ny, self.nz
        x0 = int(np.floor(x)); y0 = int(np.floor(y)); z0 = int(np.floor(z))
        x1 = x0 + 1; y1 = y0 + 1; z1 = z0 + 1
        xc = x - x0; yc = y - y0; zc = z - z0
        x0 = min(max(x0, 0), nx - 1); x1 = min(max(x1, 0), nx - 1)
        y0 = min(max(y0, 0), ny - 1); y1 = min(max(y1, 0), ny - 1)
        z0 = min(max(z0, 0), nz - 1); z1 = min(max(z1, 0), nz - 1)
        c000 = arr[z0, y0, x0]; c001 = arr[z0, y0, x1]
        c010 = arr[z0, y1, x0]; c011 = arr[z0, y1, x1]
        c100 = arr[z1, y0, x0]; c101 = arr[z1, y0, x1]
        c110 = arr[z1, y1, x0]; c111 = arr[z1, y1, x1]
        c00 = c000 * (1 - xc) + c001 * xc
        c01 = c010 * (1 - xc) + c011 * xc
        c10 = c100 * (1 - xc) + c101 * xc
        c11 = c110 * (1 - xc) + c111 * xc
        c0 = c00 * (1 - yc) + c01 * yc
        c1 = c10 * (1 - yc) + c11 * yc
        return float(c0 * (1 - zc) + c1 * zc)

    def sample(self, xL, yL, zL):
        g = self.geom
        x = g["cx"] - g["length"] / 2.0 + xL * g["length"]
        y = g["cy"] + yL * g["length"]
        z = g["cz"] + zL * g["length"]
        u_in = g["u_in"]
        Ux = self._trilinear(self.ux, x, y, z) / u_in
        Uy = self._trilinear(self.uy, x, y, z) / u_in
        Uz = self._trilinear(self.uz, x, y, z) / u_in
        pk = self._trilinear(self.p, x, y, z) / (u_in * u_in)
        return Ux, Uy, Uz, pk


def _load_ref_query_points(ref_dir: Path):
    """Load reference query points: hull_cp (x_L,theta), wake (s,y_L,z_L),
    centreplane (x_L,y_L)."""
    hull = []
    parts = sorted(json.loads(
        (ref_dir / "hull_cp_table.manifest.json").read_text())["parts"],
        key=lambda p: p["file"])
    for i, part in enumerate(parts):
        with gzip.open(ref_dir / part["file"], "rt", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            for rec in reader:
                if not rec:
                    continue
                hull.append((float(rec[0]), float(rec[1])))
    wake = {}
    with gzip.open(ref_dir / "wake_stations.csv.gz", "rt", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for rec in reader:
            if not rec:
                continue
            s = float(rec[0])
            wake.setdefault(s, []).append((float(rec[1]), float(rec[2])))
    cp = []
    with gzip.open(ref_dir / "centerplane_z0.csv.gz", "rt", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for rec in reader:
            if not rec:
                continue
            cp.append((float(rec[0]), float(rec[1])))
    return hull, wake, cp


def export_snapshot(f, solid, geom, ref_dir: str, out_path: str) -> dict:
    sampler = FieldSampler(f, geom)
    ref_dir = Path(ref_dir)
    hull_pts, wake_pts, cp_pts = _load_ref_query_points(ref_dir)

    # Hull Cp: sample the LBM at the reference (x_L, theta) query points via
    # nearest-neighbour LBM interface cell (different meshes). Subsample the
    # reference points for the micro demo; production uses a KD-tree.
    solid_np = solid.cpu().numpy()
    nz, ny, nx = solid_np.shape
    fluid = ~solid_np
    interf = np.zeros_like(solid_np)
    for ax, sh in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
        interf |= solid_np & np.roll(fluid, sh, axis=ax)
    g = geom
    x_bow = g["cx"] - g["length"] / 2.0
    L = g["length"]; u_in = g["u_in"]
    # LBM interface points in (x_L, theta) with their Cp.
    izs, iys, ixs = np.where(interf)
    lbm_xL = (ixs - x_bow) / L
    lbm_theta = np.arctan2((izs - g["cz"]) / L, (iys - g["cy"]) / L)
    # Cp at each interface cell from nearest fluid neighbour pressure.
    lbm_cp = np.full(len(ixs), np.nan)
    for k in range(len(ixs)):
        iz, iy, ix = int(izs[k]), int(iys[k]), int(ixs[k])
        for dz, dy, dx in ((0, 0, 1), (0, 0, -1), (0, 1, 0),
                           (0, -1, 0), (1, 0, 0), (-1, 0, 0)):
            jz, jy, jx = iz + dz, iy + dy, ix + dx
            if (0 <= jz < nz and 0 <= jy < ny and 0 <= jx < nx
                    and not solid_np[jz, jy, jx]):
                lbm_cp[k] = 2.0 * sampler.p[jz, jy, jx] / (u_in * u_in)
                break
    # Subsample reference hull points (micro demo).
    step = max(1, len(hull_pts) // 2000)
    ref_sub = hull_pts[::step]
    hull_cp = []
    for (rxL, rth) in ref_sub:
        # nearest LBM interface point in (x_L, theta)
        d = (lbm_xL - rxL) ** 2 + (lbm_theta - rth) ** 2
        j = int(np.nanargmin(d))
        if np.isnan(lbm_cp[j]):
            continue
        hull_cp.append([float(rxL), float(rth), float(lbm_cp[j])])

    # Wake stations: sample at reference (y_L, z_L) points.
    wake = {}
    for s, pts in wake_pts.items():
        rows = []
        for (yL, zL) in pts:
            Ux, Uy, Uz, pk = sampler.sample(s, yL, zL)
            U = float(np.sqrt(Ux * Ux + Uy * Uy + Uz * Uz))
            rows.append([yL, zL, U, pk])
        wake[str(s)] = rows

    # Centreplane: sample at reference (x_L, y_L) points, z_L = 0.
    centreplane = []
    for (xL, yL) in cp_pts:
        Ux, Uy, Uz, pk = sampler.sample(xL, yL, 0.0)
        centreplane.append([xL, yL, Ux, Uy, Uz, pk])

    snap = {
        "meta": {
            "tool": "x295_lbm_field_export",
            "nx": nx, "ny": ny, "nz": nz,
            "hull_length_lu": L, "u_in": u_in,
            "x_bow_lu": x_bow,
            "n_steps": int(geom.get("n_steps", 0)),
            "note": ("micro-scale pipeline demo; non-stationary; "
                     "no accuracy claim"),
        },
        "hull_cp": hull_cp,
        "wake": wake,
        "centreplane": centreplane,
    }
    Path(out_path).write_text(json.dumps(snap))
    return snap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nx", type=int, default=40)
    ap.add_argument("--n-steps", type=int, default=60)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--ma", type=float, default=0.1)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    config = SuboffValidationConfig(
        nx=args.nx, ny=args.nx, nz=args.nx,
        n_steps=args.n_steps,
        warmup=5,
        u_in=args.ma,
        re=args.re,
        hull_length=4.356,
        device="cpu",
        use_wall_function=False,
        lattice="D3Q19",
        free_surface=False,
    )
    f, solid, geom = _run_micro(config)
    geom["n_steps"] = args.n_steps
    snap = export_snapshot(f, solid, geom, args.ref_dir, args.out)
    print(json.dumps({
        "out": args.out,
        "hull_cp_points": len(snap["hull_cp"]),
        "wake_stations": {k: len(v) for k, v in snap["wake"].items()},
        "centreplane_rows": len(snap["centreplane"]),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
