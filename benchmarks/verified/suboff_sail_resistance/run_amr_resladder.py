#!/usr/bin/env python3
"""AMR-chain negative-drag resolution ladder (m32085).

Research question
-----------------
The AMR production chain recorded a *negative* bow/stern density dipole
``D_QW = rho_fwd - rho_aft = -3.20e-3`` at the production point
``tau = 0.50036, u_lb = 0.05`` (terminal verdict #278, task #275).  The 2026-11-26
re-run at the in-repo reduced scale (coarse 96x36x36, hull 56 cells) measured
``D_QW = +1.9e-4`` (positive) and could not reproduce the sign.  This driver
asks the resolution question directly: **how does the AMR-chain D_QW depend on
the coarse-grid resolution**, holding the production (tau, u_lb) point and the
2:1 static-AMR protocol fixed?

Protocol (frozen before any rung ran)
-------------------------------------
* Same 2:1 static block-AMR chain as ``run_amr_negative_drag_repro.py``
  (``plan_suboff_static_amr`` + ``build_fine_suboff_mask`` + BFL bounce-back on
  the CAD-resolved fine hull + non-equilibrium far field on the coarse level +
  D3Q19 MRT + positivity limiter).
* Production point fixed: ``tau = 0.50036``, ``u_lb = 0.05``.
* Resolution ladder: the coarse domain keeps the 8:3:3 aspect ratio and the
  hull keeps its 56/96 = 0.5833 span fraction, so every rung is the *same
  physical SUBOFF* at a different lattice resolution.  Rungs:
  L48 / L64 / L96 / L128 / L160 (coarse nx).
* Step budget: 1200 coarse steps per rung (>= 1 flow pass at u_lb=0.05);
  the last-25% window mean of the anchor family is the reported number.

Criteria (frozen)
-----------------
C1 (reproduction): at least one rung shows ``D_QW < 0`` (the negative-drag
    phenomenon is reproducible in the AMR chain).
C2 (resolution sensitivity): the sign or magnitude of D_QW changes across the
    ladder (the phenomenon is resolution-dependent).
C3 (magnitude): the most-negative rung is within 15% of the historical
    ``-3.20e-3`` in |relative deviation|, i.e.
    ``|D_QW_rung - (-3.20e-3)| / 3.20e-3 <= 0.15``.

Every number is injected into the artifact by this script; nothing is
transcribed by hand.  An honest FAIL is not massaged.

Usage
-----
    python run_amr_resladder.py --rung L96
    python run_amr_resladder.py --all
    python run_amr_resladder.py --assemble
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

_HERE_DIR = Path(__file__).resolve().parent
if str(_HERE_DIR) not in sys.path:
    sys.path.insert(0, str(_HERE_DIR))

import run_amr_negative_drag_repro as R  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARTIFACT = HERE / "amr_resladder.json"
RUN_ROOT = REPO / "runs" / "amr_resladder"
ARMS_DIR = HERE / "amr_resladder_arms"

# Production point (frozen, from the historical record).
TAU_PROD = 0.50036
U_LB_PROD = 0.05
HISTORICAL_D_QW = -3.20e-3
REPRO_TOL = 0.15  # C3: |relative deviation| of the most-negative rung

# Resolution ladder: (label, coarse_nx).  Aspect ratio 8:3:3 and hull span
# fraction 56/96 are held fixed, so every rung is the same physical SUBOFF.
ASPECT = (8.0, 3.0, 3.0)  # nx : ny : nz
HULL_FRACTION = 56.0 / 96.0
STEPS = 1200
CADENCE = 100


def rungs() -> list[dict]:
    out = []
    for label, nx in (("L48", 48), ("L64", 64), ("L96", 96), ("L128", 128), ("L160", 160)):
        ny = int(round(nx * ASPECT[1] / ASPECT[0]))
        nz = int(round(nx * ASPECT[2] / ASPECT[0]))
        hull = HULL_FRACTION * nx
        out.append(
            {
                "rung": label,
                "coarse": (nx, ny, nz),
                "hull_len_coarse": hull,
                "tau": TAU_PROD,
                "u_lb": U_LB_PROD,
                "steps": STEPS,
            }
        )
    return out


def rung_by_name(name: str) -> dict:
    for r in rungs():
        if r["rung"] == name:
            return r
    raise KeyError(f"unknown rung {name!r}")


def _set_resolution(nx: int, ny: int, nz: int, hull: float) -> None:
    """Override the frozen driver's global grid constants for one rung."""
    R.GRID_NX, R.GRID_NY, R.GRID_NZ = int(nx), int(ny), int(nz)
    R.HULL_LEN_COARSE = float(hull)


def run_rung(rung: dict, threads: int = 16, verbose: bool = True) -> dict:
    _set_resolution(*rung["coarse"], rung["hull_len_coarse"])
    arm = {
        "arm": f"resladder_{rung['rung']}",
        "protocol": "resladder",
        "tau_target": rung["tau"],
        "u_lb": rung["u_lb"],
        "steps": rung["steps"],
        "historical": {"tau": TAU_PROD, "D_QW": HISTORICAL_D_QW, "sign": "negative"},
    }
    outdir = ARMS_DIR / rung["rung"]
    outdir.mkdir(parents=True, exist_ok=True)
    result = R.run_arm(arm, outdir, threads=threads, verbose=verbose, cadence=CADENCE)
    # attach rung metadata
    result["rung"] = rung["rung"]
    result["coarse_grid"] = list(rung["coarse"])
    result["hull_len_coarse"] = rung["hull_len_coarse"]
    (outdir / "result.json").write_text(
        json.dumps(R._json_safe(result), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return R._json_safe(result)


def _load_rung(label: str):
    p = ARMS_DIR / label / "result.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def assemble(git_commit: str | None = None) -> dict:
    rows = []
    for rung in rungs():
        d = _load_rung(rung["rung"])
        if d is None:
            continue
        win = d.get("window", {}).get("mean", {})
        dqw = win.get("D_QW")
        rows.append(
            {
                "rung": rung["rung"],
                "coarse_grid": d.get("coarse_grid"),
                "hull_len_coarse": d.get("hull_len_coarse"),
                "fine_grid": d.get("setup", {}).get("grid_fine_allocated"),
                "tau_coarse": d.get("tau_coarse_actual"),
                "u_lb": d.get("u_lb"),
                "reynolds_coarse": d.get("reynolds_coarse"),
                "steps_completed": d.get("steps_completed"),
                "flow_passes": d.get("flow_passes"),
                "status": d.get("status"),
                "D_QW": dqw,
                "mem_bgsub_fx": win.get("mem_bgsub_fx"),
                "ct": win.get("ct"),
                "rho_fwd": win.get("rho_fwd"),
                "rho_aft": win.get("rho_aft"),
                "window_drift_D_QW_pct": (d.get("window", {}).get("drift_pct") or {}).get("D_QW"),
                "wall_time_s": d.get("wall_time_s"),
            }
        )

    # C1: at least one rung negative
    neg = [r for r in rows if r["D_QW"] is not None and r["D_QW"] < 0]
    c1 = len(neg) >= 1
    # C2: sign or magnitude changes across the ladder
    signs = {("neg" if r["D_QW"] < 0 else "pos") for r in rows if r["D_QW"] is not None}
    mags = [abs(r["D_QW"]) for r in rows if r["D_QW"] is not None]
    c2 = (len(signs) >= 2) or (
        len(mags) >= 2 and (max(mags) - min(mags)) / max(1e-30, max(mags)) > 0.25
    )
    # C3: most-negative rung within 15% of historical
    c3 = False
    c3_detail = None
    if neg:
        best = min(neg, key=lambda r: r["D_QW"])
        dev = abs(best["D_QW"] - HISTORICAL_D_QW) / abs(HISTORICAL_D_QW)
        c3 = dev <= REPRO_TOL
        c3_detail = {
            "rung": best["rung"],
            "D_QW": best["D_QW"],
            "historical_D_QW": HISTORICAL_D_QW,
            "relative_deviation": dev,
            "tolerance": REPRO_TOL,
        }

    if c1 and c3:
        verdict = "REPRODUCED: negative drag reproduced in the AMR chain, most-negative rung within 15% of historical"
    elif c1:
        verdict = "PARTIAL: negative drag sign reproduced but magnitude outside 15% of historical"
    else:
        verdict = "NOT_REPRODUCED: no rung shows negative D_QW at the production point"

    artifact = {
        "task": "m32085-amr-chain-negative-drag-resolution-ladder",
        "case": "suboff_sail_resistance / AMR chain negative-drag resolution ladder",
        "research_question": "How does the AMR-chain D_QW depend on coarse-grid resolution at the production point (tau=0.50036, u_lb=0.05)?",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": {
            "path": "benchmarks/verified/suboff_sail_resistance/run_amr_resladder.py",
            "runner": "benchmarks/verified/suboff_sail_resistance/run_amr_resladder.sh",
            "base_driver": "benchmarks/verified/suboff_sail_resistance/run_amr_negative_drag_repro.py",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": "cpu",
            "git_commit": git_commit,
        },
        "protocol": {
            "tau": TAU_PROD,
            "u_lb": U_LB_PROD,
            "aspect_ratio": list(ASPECT),
            "hull_span_fraction": HULL_FRACTION,
            "steps": STEPS,
            "cadence": CADENCE,
            "window": "last 25% of anchor samples",
            "amr": "2:1 static block AMR, reflux=True, BFL bounce-back on fine CAD hull, non-equilibrium far field on coarse",
        },
        "historical_record": {
            "source": "docs/reports/m292_delivery_report.md lines 14-27, task #275, terminal verdict #278",
            "D_QW": HISTORICAL_D_QW,
            "tau": TAU_PROD,
        },
        "criteria_predeclared": {
            "C1_reproduction": ">=1 rung with D_QW < 0",
            "C2_resolution_sensitivity": "sign or magnitude changes across the ladder",
            "C3_magnitude": "most-negative rung within 15% of historical -3.20e-3",
        },
        "results": rows,
        "evaluation": {
            "C1_reproduction": {
                "status": "PASS" if c1 else "FAIL",
                "negative_rungs": [r["rung"] for r in neg],
            },
            "C2_resolution_sensitivity": {
                "status": "PASS" if c2 else "FAIL",
                "signs_seen": sorted(signs),
            },
            "C3_magnitude": {"status": "PASS" if c3 else "FAIL", "detail": c3_detail},
        },
        "verdict": verdict,
    }
    ARTIFACT.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[assemble] wrote {ARTIFACT}")
    print(f"[assemble] verdict: {verdict}")
    return artifact


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rung", default=None, help="run one rung (L48/L64/L96/L128/L160)")
    ap.add_argument("--all", action="store_true", help="run all rungs sequentially")
    ap.add_argument("--assemble", action="store_true", help="assemble the artifact")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.assemble:
        assemble(git_commit=args.git_commit)
        return 0
    if args.rung:
        run_rung(rung_by_name(args.rung), threads=args.threads, verbose=not args.quiet)
        return 0
    if args.all:
        for rung in rungs():
            run_rung(rung, threads=args.threads, verbose=not args.quiet)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
