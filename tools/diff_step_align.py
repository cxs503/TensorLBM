"""Step-by-step alignment of the production (eager) SUBOFF step and the differentiable GEMM step.

Runs the *same* initial state through both step functions, one step at a time, and compares the
distribution function and the macroscopic force after every phase.  Each alignment item (collision
form, soft-mix re-association, boundary order, force sampling point, dtype) can be toggled so the
residual is attributed to a single source.  L=12, single process (world_size=1).

Usage::

    python tools/diff_step_align.py                 # full residual table, fp64
    python tools/diff_step_align.py --dtype float32
    python tools/diff_step_align.py --json out.json # also dump the table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from tensorlbm.autograd_path import (  # noqa: E402
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def build(L: float, dtype: torch.dtype, n_steps: int):
    cfg = SuboffAdConfig(L=L, n_steps=n_steps, device="cpu", dtype=str(dtype).split(".")[-1],
                         solver="gemm", checkpoint=False, mults={})
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=dtype, weight_dtype="float64")
    nz, ny, nx = cfg.grid.nz, cfg.grid.ny, cfg.grid.nx
    w = geom.fluid_weight(nz, ny, nx, dtype=dtype, device="cpu").detach()
    f0 = initial_field(w, cfg).detach().clone()
    inlet = InletSpec(ux=cfg.u_in, rho0=cfg.rho0, method="equilibrium")
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    return cfg, geom, w, f0, inlet, outlet, walls


def run_pair(cfg, geom, w, f0, inlet, outlet, walls, form: str, n_steps: int):
    """One step at a time through both chains; record f and force after each step."""
    f_e = f0.clone()
    f_g = f0.clone()
    rows = []
    for i in range(n_steps):
        f_e, pe = differentiable_step(f_e, cfg.tau, soft=geom, return_probe=True,
                                      inlet=inlet, outlet=outlet, walls=walls)
        f_g, pg = differentiable_step_gemm(f_g, cfg.tau, weight=w, form=form, return_probe=True,
                                           inlet=inlet, outlet=outlet, walls=walls)
        fe_e = float(obstacle_force(pe, 1.0 - w)[0])
        fe_g = float(obstacle_force(pg, 1.0 - w)[0])
        rows.append({
            "step": i + 1,
            "f_rel": _rel(f_e, f_g),
            "probe_rel": _rel(pe, pg),
            "force_eager": fe_e,
            "force_gemm": fe_g,
            "force_rel": abs(fe_e - fe_g) / abs(fe_e) if fe_e else 0.0,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--form", default="split")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    cfg, geom, w, f0, inlet, outlet, walls = build(args.L, dtype, args.steps)
    print(f"L={args.L} grid={cfg.grid.nz}x{cfg.grid.ny}x{cfg.grid.nx} tau={cfg.tau:.6f} "
          f"dtype={args.dtype} form={args.form}")
    rows = run_pair(cfg, geom, w, f0, inlet, outlet, walls, args.form, args.steps)
    print(f"{'step':>4} {'f_rel':>12} {'probe_rel':>12} {'force_rel':>12}")
    for r in rows:
        print(f"{r['step']:>4} {r['f_rel']:>12.3e} {r['probe_rel']:>12.3e} {r['force_rel']:>12.3e}")
    worst_f = max(r["f_rel"] for r in rows)
    worst_force = max(r["force_rel"] for r in rows)
    print(f"worst f_rel={worst_f:.3e}  worst force_rel={worst_force:.3e}  "
          f"{'PASS' if max(worst_f, worst_force) <= 1e-12 else 'GAP'} (<=1e-12)")
    if args.json:
        out = {"L": args.L, "dtype": args.dtype, "form": args.form, "rows": rows,
               "worst_f_rel": worst_f, "worst_force_rel": worst_force}
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
