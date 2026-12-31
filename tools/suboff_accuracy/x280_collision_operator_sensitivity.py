#!/usr/bin/env python3
"""X280 - T01 distinguishing experiment: base collision-operator sensitivity.

Fills the H7 gap.  H7 attempted the BGK vs MRT vs cumulant comparison at
resolved Re 1e5/1e6 (L=40/L=90) but *every* operator diverged before the
protocol warm-up / sampling window, so the operator-induced C_T spread was
never measured (stability dominated).  This runner re-runs the same three
operators at *stable* low Re (100 / 300) on a small D3Q19 sphere so that the
operator-induced total-force spread can actually be quantified.

Setup (container micro-case, L<=40):
  - domain (nx, ny, nz) = (40, 24, 24), sphere R=4 at the centre
  - no-slip wall via plain half-way bounce-back (bounce_back_cells_3d)
  - far-field BC: equilibrium inlet, zero-gradient outlet, lateral far-field
    (far_field_bc_3d, legacy all-lateral-far-field)
  - operators: collide_bgk3d / collide_mrt3d / collide_cumulant_d3q19
  - total force on the body via the control-volume momentum balance
    (observe_control_volume_force), normalised to a drag coefficient
    C_T = Fx / (0.5 * rho * u_in^2 * pi * R^2)

Only the TOTAL force is reported (per the SUBOFF accuracy protocol).  Each
C_T carries a stationarity assessment; non-stationary runs are labelled
"not_stationary" and no valid C_T is claimed for them.

Outputs: docs/suboff_accuracy/X280_collision_operator_sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from tensorlbm.boundary.boundaries3d import bounce_back_cells_3d, far_field_bc_3d
from tensorlbm.control_volume_force import box_control_volume, observe_control_volume_force
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.force_convergence import assess_force_stationarity
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d, correct_mass3d, stream3d

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X280_collision_operator_sensitivity.json"


def sphere_solid(nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, device) -> torch.Tensor:
    z, y, x = torch.meshgrid(
        torch.arange(nz, device=device),
        torch.arange(ny, device=device),
        torch.arange(nx, device=device),
        indexing="ij",
    )
    return ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= r ** 2  # (nz, ny, nx)


def collide(f: torch.Tensor, tau: float, operator: str) -> torch.Tensor:
    if operator == "bgk":
        return collide_bgk3d(f, tau)
    if operator == "mrt":
        return collide_mrt3d(f, tau)
    if operator == "cumulant":
        return collide_cumulant_d3q19(f, tau)
    raise ValueError(f"unknown operator {operator}")


def run_case(
    *,
    operator: str,
    re: float,
    nx: int,
    ny: int,
    nz: int,
    radius: float,
    u_in: float,
    steps: int,
    warmup: int,
    sample_every: int,
    mass_interval: int,
    device,
    verbose: bool = False,
) -> dict:
    diameter = 2.0 * radius
    nu = u_in * diameter / re
    tau = nu + 0.5
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    solid = sphere_solid(nx, ny, nz, cx, cy, cz, radius, device)
    solid_mask = solid.unsqueeze(0).expand(19, nz, ny, nx)

    # control volume enclosing the sphere with a margin
    margin = 4
    x0, x1 = int(cx - radius) - margin, int(cx + radius) + margin + 1
    y0, y1 = int(cy - radius) - margin, int(cy + radius) + margin + 1
    z0, z1 = int(cz - radius) - margin, int(cz + radius) + margin + 1
    x0, x1 = max(1, x0), min(nx - 1, x1)
    y0, y1 = max(1, y0), min(ny - 1, y1)
    z0, z1 = max(1, z0), min(nz - 1, z1)
    cv = box_control_volume((nz, ny, nx), x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1, device=device)

    zero = torch.zeros((nz, ny, nx), dtype=torch.float64, device=device)
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float64, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, dtype=torch.float64, device=device)
    ux0[solid] = 0.0
    f = equilibrium3d(rho0, ux0, zero, zero, device=device)
    initial_mass = float(rho0.sum().item())

    a_ref = math.pi * radius ** 2
    dyn = 0.5 * 1.0 * u_in ** 2 * a_ref

    force_hist: list[float] = []
    diverged = False
    diverge_step = None
    t0 = time.time()
    for step in range(1, steps + 1):
        f_step_old = f.clone()
        f_pre = f_step_old
        f = collide(f, tau, operator)
        f = torch.where(solid_mask, f_pre, f)  # NoDynamics inside the body
        f_post = f.clone()
        f = stream3d(f)
        f = bounce_back_cells_3d(f, solid)
        f = far_field_bc_3d(f, u_in)

        rho = f.sum(dim=0)
        if not bool(torch.isfinite(rho).all()) or float(rho.min()) < 0.9 or float(rho.max()) > 1.1:
            diverged = True
            diverge_step = step
            break

        cv_force = float(
            observe_control_volume_force(f_step_old, f, f_post, cv, solid=solid).force_on_body[0].item()
        )
        if step % mass_interval == 0:
            f = correct_mass3d(f, initial_mass)
        if step > warmup and step % sample_every == 0:
            force_hist.append(cv_force)
        if verbose and step % 200 == 0:
            print(f"  [{operator} Re={re}] step={step} Fx={cv_force:.6e}", flush=True)
    wall = time.time() - t0

    result: dict = {
        "operator": operator,
        "re": re,
        "tau": tau,
        "nu": nu,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "radius": radius,
        "u_in": u_in,
        "steps_requested": steps,
        "steps_run": (diverge_step if diverged else steps),
        "diverged": diverged,
        "diverge_step": diverge_step,
        "n_samples": len(force_hist),
        "wall_s": wall,
        "s_per_step": (wall / max(1, (diverge_step if diverged else steps))),
    }

    if diverged or len(force_hist) < 8:
        result["stationarity_verdict"] = "not_assessed_diverged" if diverged else "not_assessed_too_few_samples"
        result["ct"] = None
        result["ct_valid"] = False
        return result

    # stationarity on the sampled force history
    block_size = max(4, len(force_hist) // 8)
    try:
        report = assess_force_stationarity(force_hist, block_size=block_size, minimum_blocks=4)
        rep = report if isinstance(report, dict) else getattr(report, "__dict__", {})
        if not isinstance(rep, dict):
            rep = {k: getattr(report, k) for k in dir(report) if not k.startswith("_")}
    except Exception as exc:  # noqa: BLE001 - keep the runner alive, record the failure
        rep = {"error": f"{type(exc).__name__}: {exc}"}

    stationary = bool(rep.get("stationary", rep.get("stationarity_verdict") == "stationary"))
    # simple drift cross-check: first-half vs second-half mean difference
    half = len(force_hist) // 2
    m1 = sum(force_hist[:half]) / half
    m2 = sum(force_hist[half:]) / (len(force_hist) - half)
    scale = max(abs(sum(force_hist) / len(force_hist)), 1e-30)
    drift_pct = abs(m2 - m1) / scale * 100.0

    fx_mean = sum(force_hist) / len(force_hist)
    ct = fx_mean / dyn
    result.update(
        {
            "fx_mean_lu": fx_mean,
            "fx_first_half": m1,
            "fx_second_half": m2,
            "drift_pct": drift_pct,
            "block_size": block_size,
            "stationarity_verdict": "stationary" if stationary else "not_stationary",
            "stationary": stationary,
            "ct": ct,
            "ct_valid": stationary,
            "stationarity_report": {
                k: (float(v) if isinstance(v, (int, float)) and math.isfinite(v) else v)
                for k, v in rep.items()
                if k in (
                    "stationary",
                    "stationarity_verdict",
                    "n_blocks",
                    "block_size",
                    "half_diff_pct",
                    "trend_pct",
                    "ci95_pct",
                    "effective_sample_count",
                    "integrated_autocorrelation_time",
                    "autocorrelation_zero_crossing_lag",
                    "dominant_period_steps",
                    "error",
                )
            },
        }
    )
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nx", type=int, default=40)
    p.add_argument("--ny", type=int, default=24)
    p.add_argument("--nz", type=int, default=24)
    p.add_argument("--radius", type=float, default=4.0)
    p.add_argument("--u-in", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--mass-interval", type=int, default=100)
    p.add_argument("--re", type=float, nargs="*", default=[100.0, 300.0])
    p.add_argument("--operators", nargs="*", default=["bgk", "mrt", "cumulant"])
    p.add_argument("--smoke", action="store_true", help="single operator, 200 steps, timing only")
    p.add_argument("--analyze-only", action="store_true", help="recompute spreads from existing results, no solver run")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    if args.smoke:
        cases = [dict(operator="bgk", re=100.0)]
        args.steps = 200
        args.warmup = 100
    else:
        cases = [dict(operator=op, re=re) for re in args.re for op in args.operators]

    results = []
    if args.analyze_only:
        if OUT_PATH.exists():
            try:
                results = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("results", [])
            except Exception:  # noqa: BLE001
                results = []
        cases = [dict(operator=r.get("operator"), re=r.get("re")) for r in results]
    for c in cases:
        if args.analyze_only:
            continue
        print(f"RUN {c['operator']} Re={c['re']}", flush=True)
        r = run_case(
            operator=c["operator"],
            re=c["re"],
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            radius=args.radius,
            u_in=args.u_in,
            steps=args.steps,
            warmup=args.warmup,
            sample_every=args.sample_every,
            mass_interval=args.mass_interval,
            device=device,
            verbose=args.verbose,
        )
        results.append(r)
        print(
            f"  -> diverged={r['diverged']} n={r['n_samples']} "
            f"verdict={r.get('stationarity_verdict')} C_T={r.get('ct')} wall={r['wall_s']:.1f}s",
            flush=True,
        )

    # merge with any previously-written cases (keyed by operator+re) so that
    # single-case invocations accumulate into one evidence file.
    merged: dict = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            for r in prev.get("results", []):
                merged[(r.get("operator"), r.get("re"))] = r
        except Exception:  # noqa: BLE001
            merged = {}
    for r in results:
        merged[(r["operator"], r["re"])] = r
    all_results = list(merged.values())

    # operator spread per Re.  Two lenses:
    #   strict  - only runs the stationarity gate calls "stationary"
    #   quasi   - non-diverged runs with first/second-half drift < 6%
    #             (the gate is strict; quasi-steady runs still support a
    #             sensitivity comparison, labelled as such)
    spread: dict = {}
    QUASI_DRIFT_PCT = 6.0
    for re in sorted({r["re"] for r in all_results}):
        def _sel(pred):
            return [r for r in all_results if r["re"] == re and pred(r)]
        strict = _sel(lambda r: r.get("ct_valid"))
        quasi = _sel(lambda r: (not r["diverged"]) and r.get("ct") is not None and (r.get("drift_pct") is not None) and r["drift_pct"] < QUASI_DRIFT_PCT)
        def _block(rows):
            cts = [r["ct"] for r in rows]
            if len(cts) >= 2:
                return {"n": len(cts), "cts": {r["operator"]: r["ct"] for r in rows},
                        "max_min_rel_pct": (max(cts) - min(cts)) / max(abs(min(cts)), 1e-30) * 100.0}
            return {"n": len(cts), "cts": {r["operator"]: r["ct"] for r in rows if r.get("ct") is not None}, "max_min_rel_pct": None}
        spread[f"Re={re}"] = {"strict": _block(strict), "quasi_drift_lt_6pct": _block(quasi)}

    payload = {
        "schema": "x280-collision-operator-sensitivity-v1",
        "lane": "X280",
        "task_key": "theme-suboff-1231-0609-40",
        "setup": {
            "nx": args.nx,
            "ny": args.ny,
            "nz": args.nz,
            "radius": args.radius,
            "u_in": args.u_in,
            "steps": args.steps,
            "warmup": args.warmup,
            "sample_every": args.sample_every,
            "mass_interval": args.mass_interval,
            "wall": "plain half-way bounce-back (no-slip)",
            "far_field": "far_field_bc_3d legacy (eq inlet, zero-grad outlet, lateral far-field)",
            "normalisation": "C_T = Fx / (0.5 * rho * u_in^2 * pi * R^2), rho=1",
            "force_method": "control-volume momentum balance (total force only)",
        },
        "results": all_results,
        "operator_spread": spread,
        "smoke": bool(args.smoke),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"WROTE {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
