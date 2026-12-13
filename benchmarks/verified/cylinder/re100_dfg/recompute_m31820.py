#!/usr/bin/env python3
"""LBM-DRIVER-CYLINDER-RESIST — DFG (Schäfer–Turek 1996) 2D-2 driver-cylinder drag benchmark, Re=100.

One command reproduces the permanent benchmark (anchor BENCH-LBM-DRIVER-CYLINDER-RESIST,
mission m31820, solidifying the m31630 verdict C_D = 3.2610 vs the 3.22–3.24 band,
+0.96 % PASS):

* **default** — re-derives the drag coefficient C_D (and the secondary C_L amplitude /
  St / Δp) from the *committed* solver-run series
  (``benchmarks/verified/cylinder/re100_dfg/artifacts/level_D*_u0833.series.npz``)
  with the **proper** benchmark protocol (transient = 5 shedding periods dropped,
  averaging window = 12 tail periods — the same split the case-pool runner uses),
  compares against the pinned Schäfer–Turek 1996 band (C_D = 3.22–3.24) and writes
  ``results.json`` + ``verdict.json``.  Every number in ``verdict.json`` is injected
  from the series artifacts — nothing is hand-copied (zero-hand-copy source).
* **--run-solver** — a fresh full-series solver run through
  :mod:`tensorlbm.validation.cylinder_dfg` (the heavy path; ~1 h per level on 4
  threads).  The loong64 scheduler nodes crash the LBM solver (glibc
  ``free(): corrupted unsorted chunks``), so the default mode is the reproducible
  evidence path; ``--run-solver`` is the independent fresh-run path for a healthy
  host.

    # default: reproduce the m31630 verdict from the committed series (fast)
    PYTHONPATH=src python benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py --out runs/LBM-DRIVER-CYLINDER-RESIST

    # fresh full-series solver run (heavy)
    PYTHONPATH=src python benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py --run-solver --grids 20 28 40 \
        --out runs/LBM-DRIVER-CYLINDER-RESIST
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.validation import cylinder_dfg as cdfg  # noqa: E402

#: committed solver-run series (the zero-hand-copy source of the default mode)
ART = REPO / "benchmarks" / "verified" / "cylinder" / "re100_dfg" / "artifacts"
BAND = cdfg.REFERENCE_BANDS["2D-2"]
U_LB = 0.0833
GRIDS = (20, 28, 40)
TRANSIENT_PERIODS = 5.0
AVG_PERIODS = 12.0
TOL_PCT = 5.0
PREFERRED_PCT = 3.0


def _git_rev() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - provenance only
        return "unknown"


def _environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "git_rev": _git_rev(),
        "device": "cpu",
    }


def tail_stats(D: int) -> dict:
    """Proper-protocol statistics from the committed series (transient+avg split).

    Identical to the m31630 re-derivation (docs/m31630/fig2_series.py): the
    averaging window is the last ``avg = round(12 * period)`` steps of the
    record, the first ``transient = 5 * period`` steps are never averaged.
    """
    d = np.load(ART / f"level_D{D}_u0833.series.npz")
    cd = d["cd"].astype(np.float64)
    cl = d["cl"].astype(np.float64)
    dp = d["dp"].astype(np.float64)
    n = len(cd)
    period = cdfg.shedding_period_steps(D, U_LB)
    avg = int(round(AVG_PERIODS * period))
    w_cd = cd[-avg:]
    w_cl = cl[-avg:]
    w_dp = dp[-avg:]
    return {
        "D": D,
        "n": n,
        "period": period,
        "avg": avg,
        "transient_steps_dropped": int(round(TRANSIENT_PERIODS * period)),
        "cd": float(w_cd.mean()),
        "cd_std": float(w_cd.std()),
        "cl_amp": float(0.5 * (w_cl.max() - w_cl.min())),
        "st": None,
        "dp": float(w_dp.mean()),
        "cd_err_pct": cdfg.band_error(float(w_cd.mean()), BAND["cd"])["err_pct_vs_mid"],
        "cd_inside": bool(BAND["cd"][0] <= float(w_cd.mean()) <= BAND["cd"][1]),
    }


def _verdict(rows: list[dict]) -> dict:
    """Pass/fail on the primary metric C_D at the finest grid (no aggregation hide)."""
    finest = max(rows, key=lambda r: r["D"])
    err = abs(finest["cd_err_pct"])
    return {
        "primary_metric": "cd",
        "finest_D": finest["D"],
        "finest_cd": finest["cd"],
        "finest_err_pct": finest["cd_err_pct"],
        "tolerance_pct": TOL_PCT,
        "preferred_pct": PREFERRED_PCT,
        "pass": bool(err <= TOL_PCT),
        "preferred_grade": bool(err <= PREFERRED_PCT),
        "verdict": "PASS" if err <= TOL_PCT else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out",
        default="runs/LBM-DRIVER-CYLINDER-RESIST",
        help="output directory for results.json / verdict.json",
    )
    ap.add_argument(
        "--run-solver",
        action="store_true",
        help="fresh full-series solver run (heavy) instead of the committed-series recomputation",
    )
    ap.add_argument(
        "--grids",
        type=int,
        nargs="+",
        default=list(GRIDS),
        help="cylinder diameters in lattice cells (--run-solver)",
    )
    ap.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        help="steps per grid (--run-solver; default 24 shedding periods)",
    )
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=TOL_PCT)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if a.run_solver:
        # ---- fresh full-series solver run (heavy path) ----
        import torch

        threads = a.threads or min(8, os.cpu_count() or 1)
        torch.set_num_threads(threads)
        rows: list[dict] = []
        for i, D in enumerate(a.grids):
            period = cdfg.shedding_period_steps(D, U_LB)
            steps = round(24 * period) if a.steps is None else a.steps[i]
            transient = max(
                cdfg.CaseConfig.transient_periods,
                (steps - round(AVG_PERIODS * period)) / period,
            )
            cfg = cdfg.CaseConfig(
                D_cells=D,
                u_mean_lb=U_LB,
                n_steps=steps,
                avg_periods=AVG_PERIODS,
                transient_periods=transient,
            )
            print(
                f"=== D={D} cells ({cfg.nx}x{cfg.ny}), steps={steps}, tau={cfg.tau:.5f} ===",
                flush=True,
            )
            res = cdfg.run_case(cfg, threads=threads, keep_series=True)
            series = res.pop("series", {})
            (out / f"results_D{D}.json").write_text(
                json.dumps(res, indent=2, default=cdfg._json_default)
            )
            if series:
                np.savez_compressed(
                    out / f"series_D{D}.npz",
                    **{k: np.asarray(v, dtype=np.float64) for k, v in series.items()},
                )
            rows.append(
                {
                    "D": D,
                    "n": res["n_steps"],
                    "period": period,
                    "avg": res["avg_window"],
                    "cd": res["cd"],
                    "cd_std": res.get("cd_stderr", float("nan")),
                    "cl_amp": res["cl_amp"],
                    "st": res["st"],
                    "dp": res["dp"],
                    "cd_err_pct": res["err_pct"]["cd"],
                    "cd_inside": bool(BAND["cd"][0] <= res["cd"] <= BAND["cd"][1]),
                }
            )
            print(
                f"[D={D}] cd={res['cd']:.4f} ({res['err_pct']['cd']:+.2f}%) "
                f"wall={res['wall_s']:.0f}s",
                flush=True,
            )
        mode = "fresh-solver-run"
    else:
        # ---- default: recompute from the committed series (zero-hand-copy) ----
        rows = [tail_stats(D) for D in GRIDS]
        for r in rows:
            print(
                f"D={r['D']:2d}  cd={r['cd']:.4f}  err={r['cd_err_pct']:+.2f}%  "
                f"inside_band={r['cd_inside']}"
            )
        mode = "committed-series-recompute"

    v = _verdict(rows)
    summary = {
        "case": "DFG 2D-2 (Schäfer & Turek 1996), Re=100, in-channel cylinder",
        "anchor": "BENCH-LBM-DRIVER-CYLINDER-RESIST",
        "code": "LBM-DRIVER-CYLINDER-RESIST",
        "mission_id": 31820,
        "reference": {
            "cd_band": list(BAND["cd"]),
            "cd_mid": cdfg.band_mid(BAND["cd"]),
            "source": BAND["source"],
        },
        "tolerance_pct": TOL_PCT,
        "preferred_pct": PREFERRED_PCT,
        "protocol": {
            "transient_periods": TRANSIENT_PERIODS,
            "avg_periods": AVG_PERIODS,
            "u_mean_lb": U_LB,
            "error_convention": "value vs band midpoint (cdfg.band_error)",
        },
        "mode": mode,
        "rows": rows,
        "verdict": v,
        "environment": _environment(),
        "wall_s": round(time.time() - t0, 1),
        "repro_cmd": "cd <worktree> && PYTHONPATH=src python "
        "benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py --out runs/LBM-DRIVER-CYLINDER-RESIST",
        "artifacts": [
            "docs/m31820/case.json",
            "benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py",
            "docs/m31820/verdict.json",
            "docs/m31820/results.json",
        ],
        "note": (
            "Numbers in the default mode are recomputed from the committed "
            "solver-run series (benchmarks/verified/cylinder/re100_dfg/"
            "artifacts/level_D*_u0833.series.npz) with the proper "
            "transient+avg protocol — zero hand-copy. The loong64 scheduler "
            "nodes crash the LBM solver (glibc 'free(): corrupted unsorted "
            "chunks'), so --run-solver is the fresh-run path for a healthy "
            "host."
        ),
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    (out / "verdict.json").write_text(json.dumps(v, indent=2))
    print(
        f"\nverdict: {v['verdict']} (finest D={v['finest_D']}, "
        f"err={v['finest_err_pct']:+.2f}%, tol={TOL_PCT}%, "
        f"preferred<{PREFERRED_PCT}%: {v['preferred_grade']})"
    )
    print(f"results.json -> {out / 'results.json'}")
    print(f"verdict.json -> {out / 'verdict.json'}")
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
