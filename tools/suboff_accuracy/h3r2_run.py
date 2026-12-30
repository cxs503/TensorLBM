#!/usr/bin/env python3
"""H3-r2: run one SUBOFF wall-model LES point for the Mach / precision ladder.

Second attempt (mission m36639).  Runs the production wall-model LES runner on
the platform compute queue, extracts the protocol §4 stationary three-piece
(warmup flow-throughs, two-half window mean drift, 95% CI by flow-through
blocks), and writes a structured JSON result into
``docs/suboff_accuracy/H3R2_results/<run>.json``.

Usage
-----
    python3 tools/suboff_accuracy/h3r2_run.py \
        --re 1e6 --ma 0.1 --L 90 --steps 3000 --warmup 1500 \
        --precision fp32 --out docs/suboff_accuracy/H3R2_results/sah3r2_re1e6_ma01.json

Precision
---------
``--precision fp64`` sets ``torch.set_default_dtype(torch.float64)`` before the
runner builds its populations, so the whole collision/stream/wall chain runs in
float64.  ``fp32`` is the runner default.

Reference
---------
Only transcribed Table 14 values are used (main anchor Re=1.1647e7,
C_T=0.003142).  For the intermediate Re=1e5/1e6 points the closest Table 14
bare-hull point is the 5.92 kn anchor; the relative error is reported against
it and flagged ``intermediate_anchor`` (the resolved Re is far below the
experimental Re, so the absolute C_T is a diagnostic, not an accuracy claim).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.suboff_wallmodel_les_runner import (
    SuboffWallModelLesConfig,
    run_suboff_wallmodel_les,
)

CS = 1.0 / math.sqrt(3.0)
MAIN_ANCHOR_RE = 1.1647e7
MAIN_ANCHOR_CT = 0.003142


def _flow_through_steps(nx: int, u_lu: float) -> float:
    return nx / u_lu


def _protocol_stationarity(ct_series: list[dict], flow_through: float) -> dict:
    """Protocol §4 three-piece on the post-warmup C_T samples.

    Samples are the per-report-interval ``ct_cv`` values.  Blocks are
    flow-through-time sized (``flow_through`` samples each); the two-half
    window and the 95% CI are computed on block means.
    """
    vals = [float(e["ct_cv"]) for e in ct_series if math.isfinite(float(e["ct_cv"]))]
    if not vals:
        return {
            "n_samples": 0,
            "mean": None,
            "half_mean_drift_pct": None,
            "ci95_pct": None,
            "n_blocks": 0,
            "stationary": False,
            "note": "no finite post-warmup samples",
        }
    block = max(int(flow_through), 1)
    n_blocks = len(vals) // block
    if n_blocks < 2:
        return {
            "n_samples": len(vals),
            "mean": float(sum(vals) / len(vals)),
            "half_mean_drift_pct": None,
            "ci95_pct": None,
            "n_blocks": n_blocks,
            "stationary": False,
            "note": f"fewer than 2 flow-through blocks (block={block})",
        }
    bmeans = [
        sum(vals[i * block : (i + 1) * block]) / block for i in range(n_blocks)
    ]
    mean = float(sum(bmeans) / len(bmeans))
    half = len(bmeans) // 2
    early = sum(bmeans[:half]) / half
    late = sum(bmeans[half:]) / (len(bmeans) - half)
    half_drift = abs(late - early) / abs(mean) * 100.0 if mean else math.inf
    # linear trend on block means (slope * window / mean)
    x = list(range(len(bmeans)))
    xm = (len(bmeans) - 1) / 2.0
    denom = sum((i - xm) ** 2 for i in x)
    slope = (
        sum((i - xm) * (v - mean) for i, v in enumerate(bmeans)) / denom
        if denom > 0
        else math.inf
    )
    trend = abs(slope) * max(len(bmeans) - 1, 1) / abs(mean) * 100.0 if mean else math.inf
    ci95 = None
    if n_blocks >= 8:
        import statistics

        sd = statistics.stdev(bmeans) if len(bmeans) > 1 else 0.0
        se = sd / math.sqrt(n_blocks)
        ci95 = 1.96 * se / abs(mean) * 100.0 if mean else math.inf
    stationary = (
        half_drift is not None
        and half_drift <= 2.0
        and trend <= 1.0
        and (ci95 is None or ci95 <= 1.0)
    )
    return {
        "n_samples": len(vals),
        "mean": mean,
        "half_mean_drift_pct": half_drift,
        "linear_trend_pct": trend,
        "ci95_pct": ci95,
        "n_blocks": n_blocks,
        "block_size": block,
        "stationary": stationary,
    }


def run_point(
    *,
    re: float,
    ma: float,
    L: float,
    steps: int,
    warmup: int,
    precision: str,
    out: str,
    grid: tuple[int, int, int] | None = None,
    collision_kernel: str = "bgk_smag",
    wall_law: str = "reichardt",
    wall_mode: str = "wall_model_slip",
    smagorinsky_cs: float = 0.05,
    ramp_steps: int = 300,
    sponge_width: int = 8,
    sponge_strength: float = 0.2,
    cv_margin: int = 8,
    report_interval: int = 100,
    device: str = "cpu",
) -> dict:
    """Run one point and return the result dict (also written to *out*)."""
    u_lu = ma * CS
    if grid is None:
        nx, ny, nz = int(2 * L), int(L), int(L)
    else:
        nx, ny, nz = grid
    collision_nu = u_lu * L / re
    tau = 0.5 + 3.0 * collision_nu
    flow_through = _flow_through_steps(nx, u_lu)

    if precision == "fp64":
        torch.set_default_dtype(torch.float64)

    config = SuboffWallModelLesConfig(
        nx=nx,
        ny=ny,
        nz=nz,
        hull_length=L,
        hull_type="BARE_HULL",
        mesh_source="suboff",
        reynolds=re,
        resolved_reynolds=re,
        lattice_speed=u_lu,
        wall_law=wall_law,
        wall_mode=wall_mode,
        ramp_steps=ramp_steps,
        smagorinsky_cs=smagorinsky_cs,
        positivity_limiter=True,
        solid_handling="marine_bounce",
        collision_kernel=collision_kernel,
        sponge_width=sponge_width,
        sponge_strength=sponge_strength,
        cv_margin=cv_margin,
        steps=steps,
        warmup_steps=warmup,
        report_interval=report_interval,
        wall_diagnostic_interval=200,
        device=device,
    )
    config.validate()

    t0 = time.time()
    artifact = run_suboff_wallmodel_les(config)
    wall_s = time.time() - t0

    res = artifact["result"]
    ct_cv = res.get("Ct_cv")
    ct_series = artifact.get("ct_time_series", [])
    stat = _protocol_stationarity(ct_series, flow_through)
    drag_stat = res.get("drag_stationarity")

    # reference: closest Table 14 bare-hull point (5.92 kn anchor)
    rel_err = (
        (abs(ct_cv - MAIN_ANCHOR_CT) / MAIN_ANCHOR_CT * 100.0)
        if ct_cv is not None and math.isfinite(ct_cv)
        else None
    )

    result = {
        "schema": "suboff-accuracy/h3r2/v1",
        "run_id": Path(out).stem,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "re": re,
            "ma": ma,
            "lattice_speed": u_lu,
            "L": L,
            "grid": [nx, ny, nz],
            "cells_total": nx * ny * nz,
            "collision_nu": collision_nu,
            "tau": tau,
            "tau_minus_half": tau - 0.5,
            "steps": steps,
            "warmup_steps": warmup,
            "flow_through_steps": flow_through,
            "warmup_flow_through": warmup / flow_through,
            "precision": precision,
            "collision_kernel": collision_kernel,
            "wall_law": wall_law,
            "wall_mode": wall_mode,
            "smagorinsky_cs": smagorinsky_cs,
            "solid_handling": "marine_bounce",
            "ct_normalization": "C_T = F / (0.5 rho u^2 S_analytic), S_analytic = analytic bare-hull wetted area",
        },
        "result": {
            "Ct_cv": ct_cv,
            "Ct_fric": res.get("Ct_fric"),
            "Ct_wall_total": res.get("Ct_wall_total"),
            "finite": res.get("finite"),
            "diverged_at_step": res.get("diverged_at_step"),
            "steps_completed": res.get("steps_completed"),
            "wall_s": wall_s,
            "s_per_step": wall_s / max(config.steps, 1),
            "reference_area": res.get("reference_area"),
            "observer_difference_pct": res.get("observer_difference_pct"),
        },
        "stationarity": stat,
        "drag_stationarity_runner": (
            drag_stat.to_dict() if hasattr(drag_stat, "to_dict") else drag_stat
        ),
        "reference": {
            "main_anchor_re": MAIN_ANCHOR_RE,
            "main_anchor_ct": MAIN_ANCHOR_CT,
            "closest_table14_point": "5.92 kn (Re=1.1647e7)",
            "rel_err_pct_vs_main_anchor": rel_err,
            "intermediate_anchor": True,
            "note": "resolved Re is far below the experimental Re; absolute C_T is a diagnostic",
        },
        "ct_time_series": [
            {"step": e.get("step"), "ct_cv": e.get("ct_cv")} for e in ct_series
        ],
    }

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("run_id", "result", "stationarity")}, indent=1))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--re", type=float, required=True)
    p.add_argument("--ma", type=float, required=True)
    p.add_argument("--L", type=float, default=90.0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    p.add_argument("--out", required=True)
    p.add_argument("--grid", type=str, default=None, help="nx,ny,nz")
    p.add_argument("--collision-kernel", default="bgk_smag")
    p.add_argument("--wall-law", default="reichardt")
    p.add_argument("--wall-mode", default="wall_model_slip")
    p.add_argument("--cs-smag", type=float, default=0.05)
    p.add_argument("--ramp-steps", type=int, default=300)
    p.add_argument("--sponge-width", type=int, default=8)
    p.add_argument("--sponge-strength", type=float, default=0.2)
    p.add_argument("--cv-margin", type=int, default=8)
    p.add_argument("--report-interval", type=int, default=100)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    grid = tuple(int(v) for v in a.grid.split(",")) if a.grid else None
    run_point(
        re=a.re,
        ma=a.ma,
        L=a.L,
        steps=a.steps,
        warmup=a.warmup,
        precision=a.precision,
        out=a.out,
        grid=grid,
        collision_kernel=a.collision_kernel,
        wall_law=a.wall_law,
        wall_mode=a.wall_mode,
        smagorinsky_cs=a.cs_smag,
        ramp_steps=a.ramp_steps,
        sponge_width=a.sponge_width,
        sponge_strength=a.sponge_strength,
        cv_margin=a.cv_margin,
        report_interval=a.report_interval,
        device=a.device,
    )


if __name__ == "__main__":
    main()
