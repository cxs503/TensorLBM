#!/usr/bin/env python3
"""Benchmark harness for LBM-OPTLOOP-TAU-RE (anchor GAP-PP-4-opt-loop).

Platform-side integration caller of :mod:`tensorlbm.opt_loop_tau_recovery`:
it drives the *same* end-to-end tau/Re recovery the paper demo uses
(:func:`tensorlbm.opt_loop_tau_recovery.run_demo`), then scores the result
against the predeclared 3% gate and writes machine-readable
``results.json`` (ref vs got, zero hand-copy) and ``verdict.json``
(PASS/FAIL with the failing items, if any).

Two modes
--------
* default: run the full demo in-process (``run_demo``) and score it;
* ``--payload <json>``: score an existing canonical run payload (schema
  ``tensorlbm/opt-loop-tau-recovery/v1``), e.g. one produced by the module
  CLI on HPC (``python -m tensorlbm.opt_loop_tau_recovery --shard i n`` +
  ``--merge``).  The scoring path is identical in both modes.

Usage::

    PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py \
        --out outputs/opt_loop_tau_recovery/results.json
    # smoke (one gated track, one seed, ~40 s):
    PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --quick \
        --out outputs/opt_loop_tau_recovery/smoke/results.json
    # score an HPC-merged payload:
    PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py \
        --payload docs/m30021/artifacts/opt_loop_tau_recovery.json \
        --out outputs/opt_loop_tau_recovery/rescored/results.json

Exit code 0 means the selected scope passed. A smoke run never satisfies the full gate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.opt_loop_tau_recovery import (  # noqa: E402
    DEFAULT_TRACKS,
    run_demo,
)

TOL_PCT = 3.0


def score(payload: dict, protocol: dict, *, smoke_seed: int | None = None) -> dict:
    """ref vs got per (track, seed) + gate verdict, straight from the run payload."""
    gated_tracks = set(protocol["gated_tracks"])
    control_arms = set(protocol["control_arms"])
    expected = {(track, seed) for track in gated_tracks for seed in protocol["seeds"]}
    if smoke_seed is not None:
        expected = {("twin16", smoke_seed)}
    items = []
    for track in payload["tracks"]:
        name = track["track"]
        case = track["case"]
        seeds = track["summary"]["seeds"]
        for seed, run in zip(seeds, track["runs"], strict=True):
            items.append(
                {
                    "track": name,
                    "seed": seed,
                    "control_arm": name in control_arms,
                    "ref_re": case["re_true"],
                    "got_re": run["re_hat"],
                    "ref_tau": case["tau_true"],
                    "got_tau": run["tau_hat"],
                    "rel_err_pct": run["rel_err_pct"],
                    "abs_rel_err_pct": abs(run["rel_err_pct"]),
                    "converged": run["converged"],
                    "stop_reason": run["stop_reason"],
                    "wall_s": run["wall_s"],
                }
            )
    gated = [i for i in items if not i["control_arm"]]
    observed = Counter((i["track"], i["seed"]) for i in gated)
    missing = sorted(expected - observed.keys())
    unexpected = sorted(observed.keys() - expected)
    duplicates = sorted(pair for pair, count in observed.items() if count > 1)
    complete = not (missing or unexpected or duplicates)
    worst = max((i["abs_rel_err_pct"] for i in gated
                 if math.isfinite(i["abs_rel_err_pct"])), default=None)
    failing = [
        {"track": i["track"], "seed": i["seed"], "abs_rel_err_pct": i["abs_rel_err_pct"]}
        for i in gated
        if not math.isfinite(i["abs_rel_err_pct"])
        or i["abs_rel_err_pct"] >= TOL_PCT
        or not i["converged"]
    ]
    passed = complete and not failing
    return {
        "scope": "full" if smoke_seed is None else "smoke",
        "tolerance_pct": TOL_PCT,
        "gated_runs": len(gated),
        "expected_gated_runs": len(expected),
        "missing_gated_pairs": missing,
        "unexpected_gated_pairs": unexpected,
        "duplicate_gated_pairs": duplicates,
        "coverage_complete": complete,
        "worst_abs_rel_err_pct": worst,
        "worst_under_gate": bool(gated) and all(i["abs_rel_err_pct"] < TOL_PCT for i in gated),
        "all_converged": all(i["converged"] for i in gated),
        "failing_items": failing,
        "items": items,
        "pass": passed,
        "full_acceptance_pass": smoke_seed is None and passed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/opt_loop_tau_recovery/results.json")
    ap.add_argument("--quick", action="store_true",
                    help="smoke: twin16 only, seed 0 only (~40 s)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--payload", type=Path, default=None,
                    help="score an existing canonical run payload instead of running the demo")
    ap.add_argument("--convergence-dir", type=Path, default=None,
                    help="also write one tensorlbm/inverse/convergence/v1 JSON per (track, seed)")
    args = ap.parse_args(argv)

    protocol = json.loads((HERE / "case.json").read_text(encoding="utf-8"))
    smoke_seed = None
    t0 = time.time()
    if args.payload is not None:
        payload = json.loads(args.payload.read_text())
        mode = f"payload:{args.payload}"
        seeds = tuple(int(s) for s in payload.get("seeds", []))
        track_names = [t["track"] for t in payload["tracks"]]
    else:
        if args.quick:
            tracks = tuple(t for t in DEFAULT_TRACKS if t.name == "twin16")
            smoke_seed = args.seeds[0]
            seeds = (smoke_seed,)
        else:
            tracks = DEFAULT_TRACKS
            seeds = tuple(args.seeds)
        payload = run_demo(seeds=seeds, tracks=tracks, convergence_dir=args.convergence_dir)
        mode = "run_demo"
        track_names = [t.name for t in tracks]
    wall = time.time() - t0

    verdict = score(payload, protocol, smoke_seed=smoke_seed)
    verdict["case_code"] = "LBM-OPTLOOP-TAU-RE"
    verdict["anchor"] = "GAP-PP-4-opt-loop"
    verdict["mode"] = mode
    verdict["wall_s"] = wall
    verdict["seeds"] = list(seeds)
    verdict["tracks"] = track_names
    verdict["impl_module"] = "tensorlbm.opt_loop_tau_recovery"
    verdict["schema"] = payload["schema"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(verdict, indent=2) + "\n")
    (args.out.parent / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    worst = verdict["worst_abs_rel_err_pct"]
    worst_text = f"{worst:.4f}%" if worst is not None else "unavailable"
    print(
        f"[LBM-OPTLOOP-TAU-RE] {'PASS' if verdict['pass'] else 'FAIL'} "
        f"scope={verdict['scope']} worst={worst_text} (tol {TOL_PCT}%) "
        f"gated_runs={verdict['gated_runs']}/{verdict['expected_gated_runs']} "
        f"mode={mode} wall={wall:.1f}s -> {args.out}"
    )
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
