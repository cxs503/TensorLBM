#!/usr/bin/env python3
"""X327: production-configuration GEMM-vs-eager equivalence measurement (X323 follow-up).

The X316 tool (``x316_fastpath_gemm.py``) measured GEMM-vs-eager equivalence on the pure
periodic chain only (collision + periodic streaming).  X323 (m37709) audited that evidence
and found it covers 2 of the 8 production operators.  This tool closes the gap: it runs the
full production SUBOFF soft-geometry chain (soft hull + equilibrium inlet + copy outlet +
free-slip walls + probe + soft bounce-back) through both ``differentiable_step`` (eager) and
``differentiable_step_gemm`` (GEMM) and measures the max relative field / probe-force /
drag-coefficient difference at fp64.

Usage:
    python tools/suboff_accuracy/x327_production_gemm_equiv.py [--L L] [--steps N] [--dtype fp64|fp32]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Max relative difference (denominator clamped to avoid div-by-zero)."""
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def run_production_comparison(
    L: float, steps: int, dtype: torch.dtype = torch.float64
) -> dict:
    """Run the production SUBOFF soft-geometry chain through both solvers and compare."""
    dt_name = str(dtype).split(".")[-1]
    cfg = SuboffAdConfig(
        L=L, n_steps=steps, re=1000.0, u_in=0.06, device="cpu", dtype=dt_name,
        solver="gemm", checkpoint=False,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=dtype)

    # GEMM path (production config: soft hull + inlet/outlet/walls + probe)
    t0 = time.perf_counter()
    run_g = suboff_bare_hull_rollout(geom, cfg)
    t_gemm = time.perf_counter() - t0

    # Eager path (same geometry, same closures)
    cfg_e = SuboffAdConfig(
        L=L, n_steps=steps, re=1000.0, u_in=0.06, device="cpu", dtype=dt_name,
        solver="eager", checkpoint=False,
    )
    t0 = time.perf_counter()
    run_e = suboff_bare_hull_rollout(geom, cfg_e)
    t_eager = time.perf_counter() - t0

    # Field comparison (final state)
    field_rel = rel(run_g.f, run_e.f)

    # Probe-force comparison (last probe, post-stream / pre-bounce-back)
    solid = 1.0 - run_g.weight
    from tensorlbm.autograd_path import obstacle_force
    fg = obstacle_force(run_g.probes[-1], solid)[0]
    fe = obstacle_force(run_e.probes[-1], solid)[0]
    force_rel = rel(fg, fe)

    # Drag-coefficient comparison (window-mean Ladd force, normalised)
    cd_g = suboff_drag_loss(run_g, cfg)
    cd_e = suboff_drag_loss(run_e, cfg_e)
    cd_rel = rel(cd_g, cd_e)

    return {
        "L": float(L),
        "steps": int(steps),
        "dtype": dt_name,
        "grid": [int(cfg.grid.nx), int(cfg.grid.ny), int(cfg.grid.nz)],
        "tau": float(cfg.tau),
        "t_eager_s": t_eager,
        "t_gemm_s": t_gemm,
        "field_max_rel_diff": field_rel,
        "probe_force_rel_diff": force_rel,
        "drag_coef_rel_diff": cd_rel,
        "cd_gemm": float(cd_g),
        "cd_eager": float(cd_e),
        "pass_1e6": field_rel <= 1e-6 and force_rel <= 1e-6 and cd_rel <= 1e-6,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=float, default=12.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--dtype", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--output", default="docs/suboff_accuracy/X327_production_gemm_equiv.json")
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "fp64" else torch.float32
    res = run_production_comparison(args.L, args.steps, dtype)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nproduction-config GEMM-vs-eager ({args.dtype}): "
          f"{'PASS' if res['pass_1e6'] else 'FAIL'} (field {res['field_max_rel_diff']:.2e}, "
          f"force {res['probe_force_rel_diff']:.2e}, cd {res['drag_coef_rel_diff']:.2e})")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"evidence written: {out}")
    raise SystemExit(0 if res["pass_1e6"] else 1)


if __name__ == "__main__":
    main()
