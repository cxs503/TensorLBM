#!/usr/bin/env python3
"""X331 — zero-shared independent audit of the X329 domain-size ladder (m3 7764).

X329 (``tools/suboff_accuracy/x329_domain_ladder.py``) ran a 3-arm domain-size
ladder (4L/6L/8L x 2.1D, L=20, Re=1000) with a custom D3Q19 MRT solver
(zouhe inlet + zouhe outlet + bounce-back walls, hard voxel mask) and reported
``C_T`` increasing monotonically with domain size (range/mean 0.997%).

This audit re-runs the same ladder with a **zero-shared** solver: the hard-mask
GEMM chain (``tensorlbm.gemm_step.differentiable_step_gemm``, D3Q19 BGK,
equilibrium inlet + copy outlet + free-slip walls, ``--init rest``).  The only
shared inputs are the hull geometry (L=20, r_over_l=0.11668), Re=1000,
u_in=0.06 and the grid sizes (nx=80/120/160, ny=nz=42).

The audit checks whether the ``C_T increases with domain size`` finding is
solver-robust (same direction and same magnitude) or solver-specific.

Usage:
    python3 tools/suboff_accuracy/x331_domain_ladder_audit.py [--steps N] [--check]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, obstacle_force
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_cad import build_suboff_mask
from tensorlbm.suboff_fast_cpu import SuboffGrid

# --------------------------------------------------------------------------- #
# frozen constants (SP0 / X329 shared)
# --------------------------------------------------------------------------- #
R_OVER_L = 0.11668          # X329 / production geometry
S_ANALYTIC_PER_L2 = 0.31576485088492634  # SP0-frozen analytic bare-hull wetted area / L^2
U_IN = 0.06
RE = 1000.0
RHO0 = 1.0
L = 20.0
ARMS = {"arm4L": 80, "arm6L": 120, "arm8L": 160}  # nx per arm (4L/6L/8L)


def _analytic_wetted_area(L: float) -> float:
    """SP0-frozen analytic bare-hull wetted area (m^2 in lattice units)."""
    return S_ANALYTIC_PER_L2 * L * L


def _init_rest_field(
    nz: int, ny: int, nx: int, mask: torch.Tensor, u_in: float, rho0: float
) -> torch.Tensor:
    """``--init rest``: solid interior at rest, ``w feq(u_in) + (1-w) feq(0)``."""
    feq_in = equilibrium3d(
        torch.ones(1, dtype=torch.float64),
        torch.full((1,), u_in),
        torch.zeros(1),
        torch.zeros(1),
        device="cpu",
    )
    feq_rest = equilibrium3d(
        torch.ones(1, dtype=torch.float64),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1),
        device="cpu",
    )
    w = (~mask).to(torch.float64)
    f0 = (w * feq_in + mask.to(torch.float64) * feq_rest).expand(19, nz, ny, nx).clone()
    return f0


def _run_arm(nx: int, n_steps: int) -> dict:
    """Run one domain-size arm with the hard-mask GEMM chain (zero-shared vs X329)."""
    g = SuboffGrid(L=L, nz=42, ny=42, nx=nx, cx=2.0 * L, cy=21.0, cz=21.0)
    mask, _ = build_suboff_mask(
        nx=g.nx, ny=g.ny, nz=g.nz, cx=g.cx, cy=g.cy, cz=g.cz, length=L, radius=R_OVER_L * L
    )
    s = mask.to(torch.float64)
    f0 = _init_rest_field(g.nz, g.ny, g.nx, mask, U_IN, RHO0)
    inlet = InletSpec(ux=U_IN, rho0=RHO0)
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    tau = 0.5 + 3.0 * U_IN * L / RE

    t0 = time.perf_counter()
    forces: list[float] = []
    with torch.no_grad():
        f = f0
        for _ in range(n_steps):
            f, probe = differentiable_step_gemm(
                f, tau, mask, return_probe=True,
                inlet=inlet, outlet=outlet, walls=walls,
                form="split", backward_precision="float64",
            )
            forces.append(float(obstacle_force(probe, s)[0]))
    wall_s = time.perf_counter() - t0

    # ---- tail-window C_T (last 50% of steps, X329 convention)
    tail = forces[n_steps // 2:]
    tail_mean_fx = sum(tail) / len(tail)
    S = _analytic_wetted_area(L)
    dyn_p = 0.5 * RHO0 * U_IN * U_IN * S
    ct = tail_mean_fx / dyn_p

    # ---- protocol §4 stationarity three-piece
    # flow-through time = streamwise domain length / lattice speed
    ftt_steps = float(g.nx) / U_IN
    warmup_ftt = (n_steps // 2) / ftt_steps
    n_blocks = max(1, len(tail) // int(ftt_steps))
    half = len(tail) // 2
    if half >= 2:
        m1 = sum(tail[:half]) / half
        m2 = sum(tail[half:]) / (len(tail) - half)
        split_diff_pct = 100.0 * abs(m1 - m2) / max(abs(m1), abs(m2), 1e-30)
    else:
        split_diff_pct = float("nan")
    # linear trend over the tail (per-step slope x window length)
    if len(tail) >= 4:
        xs = list(range(len(tail)))
        mx = sum(xs) / len(xs)
        my = sum(tail) / len(tail)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, tail))
        den = sum((x - mx) ** 2 for x in xs)
        slope = num / den if den > 0 else 0.0
        trend_pct = 100.0 * abs(slope * len(tail)) / max(abs(my), 1e-30)
    else:
        trend_pct = float("nan")
    # CI95 by flow-through blocks (>=8 blocks needed; here n_blocks is small)
    ci95_pct = float("inf") if n_blocks < 8 else _block_ci95(tail, int(ftt_steps))

    return {
        "arm": f"nx={nx}",
        "nx": nx, "ny": g.ny, "nz": g.nz,
        "n_steps": n_steps, "warmup": n_steps // 2,
        "u_in": U_IN, "re": RE, "tau": tau,
        "wetted_area": S, "dynamic_pressure": dyn_p,
        "tail_mean_fx": tail_mean_fx, "ct": ct,
        "stationary": bool(split_diff_pct <= 2.0 and trend_pct <= 1.0 and ci95_pct <= 1.0),
        "split_diff_pct": split_diff_pct, "trend_pct": trend_pct,
        "ci95_pct": ci95_pct, "n_blocks": n_blocks,
        "warmup_ftt": warmup_ftt, "wall_s": wall_s,
        "first_fx": forces[0], "last_fx": forces[-1],
    }


def _block_ci95(tail: list[float], block: int) -> float:
    """CI95 (percent of mean) by flow-through blocks (Student-t, >=8 blocks)."""
    n = len(tail)
    if n < 8 * block:
        return float("inf")
    means = [sum(tail[i : i + block]) / block for i in range(0, n - n % block, block)]
    m = sum(means) / len(means)
    var = sum((x - m) ** 2 for x in means) / (len(means) - 1)
    se = math.sqrt(var / len(means))
    # t_0.975 for df = len(means)-1 (approx 2.0 for large df)
    t = 2.0 if len(means) >= 30 else 2.262 if len(means) >= 10 else 2.306
    return 100.0 * t * se / max(abs(m), 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--check", action="store_true", help="run and write evidence JSON")
    args = ap.parse_args()

    results = {}
    for name, nx in ARMS.items():
        results[name] = _run_arm(nx, args.steps)

    # ---- comparison vs baseline (6L)
    base = results["arm6L"]
    for name in ("arm4L", "arm8L"):
        r = results[name]
        r["rel_vs_baseline_pct"] = 100.0 * (r["ct"] - base["ct"]) / base["ct"]

    # ---- monotonicity and range/mean
    cts = [results[a]["ct"] for a in ("arm4L", "arm6L", "arm8L")]
    rng = max(cts) - min(cts)
    mean = sum(cts) / len(cts)
    range_mean_pct = 100.0 * rng / mean
    monotonic_increasing = cts[0] < cts[1] < cts[2]
    monotonic_decreasing = cts[0] > cts[1] > cts[2]

    # ---- X329 reference (from its archived JSON, zero hand-typed)
    x329_path = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy" / "X329_domain_ladder.json"
    x329 = json.loads(x329_path.read_text())
    x329_cts = [x329["tail_window_ct"][a] for a in ("arm4L", "arm6L", "arm8L")]
    x329_rng = max(x329_cts) - min(x329_cts)
    x329_mean = sum(x329_cts) / len(x329_cts)
    x329_range_mean_pct = 100.0 * x329_rng / x329_mean
    x329_monotonic = x329_cts[0] < x329_cts[1] < x329_cts[2]

    # 4L->6L and 6L->8L increments (both chains)
    x331_inc_46 = 100.0 * (cts[1] - cts[0]) / cts[0]
    x331_inc_68 = 100.0 * (cts[2] - cts[1]) / cts[1]
    x329_inc_46 = 100.0 * (x329_cts[1] - x329_cts[0]) / x329_cts[0]
    x329_inc_68 = 100.0 * (x329_cts[2] - x329_cts[1]) / x329_cts[1]
    # verdict: direction of the 4L->6L increment is the key test
    same_46_direction = (x331_inc_46 > 0) == (x329_inc_46 > 0)
    magnitude_ratio = abs(x331_inc_46) / max(abs(x329_inc_46), 1e-30)
    verdict = (
        "PASS (solver-robust)" if (same_46_direction and magnitude_ratio >= 0.5 and range_mean_pct <= 1.0)
        else "PARTIAL (direction robust, magnitude smaller)" if (same_46_direction and magnitude_ratio < 0.5)
        else "FAIL (solver-specific)" if not same_46_direction
        else "INCONCLUSIVE"
    )

    summary = {
        "lane": "X331",
        "target": "X329 (m37764)",
        "schema": "x331-domain-ladder-audit-r1",
        "config": {"L": L, "ny": 42, "nz": 42, "n_steps": args.steps, "warmup": args.steps // 2,
                   "u_in": U_IN, "re": RE, "rho0": RHO0, "r_over_l": R_OVER_L,
                   "collision": "D3Q19 BGK (GEMM)", "bc": "equilibrium inlet + copy outlet + free-slip",
                   "init": "rest", "ct_normalization": "S_analytic=0.31576485088492634*L^2"},
        "per_arm": results,
        "monotonicity": {
            "x331_increasing": monotonic_increasing,
            "x331_decreasing": monotonic_decreasing,
            "x331_range_mean_pct": range_mean_pct,
            "x329_increasing": x329_monotonic,
            "x329_range_mean_pct": x329_range_mean_pct,
            "x329_cts": x329_cts,
        },

        "increments": {
            "x331_4L_to_6L_pct": x331_inc_46,
            "x331_6L_to_8L_pct": x331_inc_68,
            "x329_4L_to_6L_pct": x329_inc_46,
            "x329_6L_to_8L_pct": x329_inc_68,
            "magnitude_ratio_46": magnitude_ratio,
        },
        "verdict": verdict,
        "total_wall_s": sum(r["wall_s"] for r in results.values()),
    }

    out = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy" / "X331_domain_ladder_audit.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
