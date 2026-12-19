#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE400 benchmark runner (benchmark 专项·验证 R1).

3D smooth-sphere drag at Re=400 vs the Schiller-Naumann correlation, with a
two-resolution grid-sensitivity pair (D=16 and D=20, both held at Re=400).

Physics: uniform incompressible flow past a fixed sphere, Re = U*D/nu = 400.
Observable: total drag coefficient

    Cd = Fx / (0.5*rho*U^2 * pi*R^2)

measured with the repo-verified wet-node momentum-exchange estimator
(tensorlbm.momentum_exchange.momentum_exchange_wet_node, links="full") on a
D3Q19 BGK lattice with a Bouzidi-Firdaouss-Lallemand interpolated smooth wall,
in a low-blockage (8D x 7D x 7D, ~1.6%) free-stream domain.  The BFL
laboratory-frame momentum ledger (bfl_force_ledger_sparse) is kept as an
independent cross-check.

Reference (pre-registered, see case.json; recomputed in-environment):
    Cd_ref(Re=400) = 24/400*(1 + 0.15*400**0.687) = 0.6118966062415383
    (Schiller & Naumann 1933; Clift, Grace & Weber 1978)

Lattice-parameter note (spec correction, see case.json spec_corrections):
  the spec's single nu_lb=0.0025 + u_in=0.05 gives Re=400 only for D=20;
  for D=16 it gives Re=320.  Because this case is a *grid-sensitivity* pair
  (both arms must share Re), the D=16 arm uses nu=0.002 (tau=0.506) so that
  Re = u_in*D/nu = 400 exactly.  The reference Cd depends only on Re, so both
  arms are judged against Cd(400).

Usage (one-click reproduce, both arms):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.py \
        --D 16,20 --Re 400 --u-in 0.05 --steps 6000,8000 --threads 128 \
        --out runs/lbm_sphere_drag_sn_re400
Single arm:
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/run.py \
        --D 20 --Re 400 --u-in 0.05 --steps 8000 --threads 128 \
        --out runs/lbm_sphere_drag_sn_re400_d20
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.momentum_exchange import momentum_exchange_wet_node  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    correct_mass3d,
    stream3d_roll,
)


def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann drag correlation (pre-registered reference)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (cell centre inside radius r)."""
    z = torch.arange(nz, dtype=torch.float32, device=dev) + 0.5
    y = torch.arange(ny, dtype=torch.float32, device=dev) + 0.5
    x = torch.arange(nx, dtype=torch.float32, device=dev) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


def run_case(args, D: int, steps: int, save_field: str | None = None) -> dict:
    dev = torch.device(args.device)
    torch.set_num_threads(int(args.threads))

    Re = args.Re
    R = D / 2.0

    # Lattice params: lock u_in (low Mach), nu = u_in*D/Re so Re is exact.
    u_in = float(args.u_in)
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu
    re_eff = u_in * D / nu
    cs = 1.0 / math.sqrt(3.0)
    ma = u_in / cs

    # Domain: lat/up/down in units of D (spec: 8D x 7D x 7D -> ~1.6% blockage).
    nx = int(round((args.up + 1.0 + args.down) * D))
    ny = int(round((args.lat + 1.0 + args.lat) * D))
    nz = int(round((args.lat + 1.0 + args.lat) * D))
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    # Initial condition: uniform flow (equilibrium) everywhere.
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    f = equilibrium3d(
        ones,
        torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    target_mass = float(f.sum().item())
    initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A  # dynamic-pressure reference (rho=1)

    warmup = int(steps * args.warmup_frac)
    sample = max(1, args.sample)
    sample_set = set(range(sample, steps + 1, sample))

    hist = []
    finite = True
    diverged_at = None
    t0 = time.time()
    print(
        f"[LBM-SPHERE-DRAG-SN-RE400] D={D} Re={Re} tau={tau:.5f} nu={nu:.5f} "
        f"u_in={u_in:.5f} Ma={ma:.3f}",
        flush=True,
    )
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"warmup={warmup} sample={sample} threads={args.threads}",
        flush=True,
    )

    for step in range(1, steps + 1):
        f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, u_in)
        # ---- primary: wet-node MEM (complete fluid->solid link set) ----
        fwet = momentum_exchange_wet_node(f, solid)
        # ---- cross-check: BFL laboratory-frame ledger ----
        flab, _ = bfl_force_ledger_sparse(f, f_pre, links, force_frame="laboratory")
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre

        if step in sample_set:
            hist.append(
                {
                    "step": step,
                    "fx": float(fwet[0]),
                    "cd": float(fwet[0]) / dpS,
                    "cd_bfl_lab": float(flab[0].item()) / dpS,
                }
            )

        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0:
            if not bool(torch.isfinite(f).all()):
                finite = False
                diverged_at = step
                break
            el = time.time() - t0
            last_cd = hist[-1]["cd"] if hist else float("nan")
            print(
                f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step) "
                f"last_cd={last_cd:.4f}",
                flush=True,
            )

    # Observable: window-mean Cd over the last `window_frac` of samples.
    n_win = max(1, int(round(len(hist) * args.window_frac)))
    win = hist[-n_win:] if hist else []
    cd_window = float(np.mean([e["cd"] for e in win])) if win else float("nan")
    cd_bfl_window = float(np.mean([e["cd_bfl_lab"] for e in win])) if win else float("nan")
    cd_prev = (
        float(np.mean([e["cd"] for e in hist[-2 * n_win : -n_win]]))
        if len(hist) >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev and cd_prev != 0 else None
    cd_ref = cd_ref_schiller_naumann(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref if cd_ref else float("nan")
    fx_avg = float(np.mean([e["fx"] for e in win])) if win else float("nan")
    mass_end = float(f.sum().item())

    if save_field is not None:
        from tensorlbm.d3q19 import macroscopic3d

        rho, ux, uy, uz = macroscopic3d(f)
        torch.save(
            {
                "rho": rho.cpu(),
                "ux": ux.cpu(),
                "uy": uy.cpu(),
                "uz": uz.cpu(),
                "solid": solid.cpu(),
                "D": D,
                "Re": Re,
                "u_in": u_in,
                "nu": nu,
            },
            save_field,
        )
        print(f"  saved field -> {save_field}", flush=True)

    result = {
        "case": "LBM-SPHERE-DRAG-SN-RE400",
        "round": 1,
        "D": D,
        "Re": Re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "ma": ma,
        "domain": f"{nx}x{ny}x{nz}",
        "dtype": "float32",
        "collision": "BGK",
        "force_primary": "momentum_exchange_wet_node (links=full)",
        "force_crosscheck": "bfl_force_ledger_sparse (laboratory)",
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "bfl_links": n_links,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "warmup": warmup,
        "n_samples": len(hist),
        "n_window": n_win,
        "Fx_avg": fx_avg,
        "Cd": cd_window,
        "Cd_bfl_lab": cd_bfl_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref": cd_ref,
        "rel_error": rel_err,
        "within_tol": bool(abs(rel_err) <= args.tol) if rel_err == rel_err else False,
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "sim_time_s": time.time() - t0,
    }

    result["history"] = hist
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/lbm_sphere_drag_sn_re400", help="output JSON path")
    ap.add_argument(
        "--D", default="16,20", help="comma-separated D list (sphere diameters in lattice units)"
    )
    ap.add_argument("--Re", type=int, default=400, help="target Reynolds number")
    ap.add_argument("--u-in", type=float, default=0.05, help="inlet velocity (lattice units)")
    ap.add_argument(
        "--steps", default="6000,8000", help="comma-separated steps list (aligned with --D)"
    )
    ap.add_argument("--device", default="cpu", help="torch device")
    ap.add_argument("--threads", type=int, default=128, help="torch CPU threads")
    ap.add_argument("--up", type=float, default=3.0, help="upstream padding in units of D")
    ap.add_argument("--down", type=float, default=4.0, help="downstream padding in units of D")
    ap.add_argument("--lat", type=float, default=3.0, help="lateral padding in units of D")
    ap.add_argument("--warmup-frac", type=float, default=0.5, help="warmup fraction of steps")
    ap.add_argument("--sample", type=int, default=50, help="force sample interval (steps)")
    ap.add_argument(
        "--window-frac", type=float, default=0.25, help="Cd window = last frac of samples"
    )
    ap.add_argument("--tol", type=float, default=0.08, help="relative tolerance on Cd")
    ap.add_argument(
        "--save-field", default=None, help="optional path to save final macroscopic field (.pt)"
    )
    args = ap.parse_args()

    d_list = [int(x) for x in args.D.split(",") if x.strip()]
    steps_list = [int(x) for x in args.steps.split(",") if x.strip()]
    if len(steps_list) == 1:
        steps_list = steps_list * len(d_list)
    if len(d_list) != len(steps_list):
        raise SystemExit(f"--D ({len(d_list)}) and --steps ({len(steps_list)}) length mismatch")

    out = {"case": "LBM-SPHERE-DRAG-SN-RE400", "round": 1, "arms": {}}
    for D, steps in zip(d_list, steps_list):
        res = run_case(args, D=D, steps=steps, save_field=args.save_field)
        out["arms"][f"D{D}"] = res
        print(
            f"  D{D}: Cd={res['Cd']:.4f} (ref {res['Cd_ref']:.4f}, "
            f"{res['rel_error'] * 100:+.3f}%)  BFL-lab={res['Cd_bfl_lab']:.4f}  "
            f"diverged={res['diverged']}  {res['sim_time_s']:.0f}s",
            flush=True,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()
