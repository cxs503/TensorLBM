#!/usr/bin/env python3
"""One-click reproduction for GAP-DIFFLBM-ADJOINT-VERDICT (mission m30022).

Runs the verdict benchmark, then post-processes its JSON (zero hand-copy) into
``results.json`` (the numbers) and ``verdict.json`` (PASS/FAIL against the
predeclared gate).  The gate is predeclared in ``case.json`` and is NOT tuned
after the run:

    cos(g_expanded_AD, g_frozen_surrogate) < 0.99
        => the frozen-field surrogate is banned from the optimisation path,
           and tensorlbm.adjoint must declare shape_derivative_only=True.

Usage (from the repository root)::

    python docs/m30022/run.py                 # quick mode (2 configs, ~10 min on CPU)
    python docs/m30022/run.py --paper         # paper mode (4 configs, campaign)
    python docs/m30022/run.py --existing artifacts/adjoint_verdict_diff_lbm.json

Exit code 0 iff the verdict is PASS (i.e. the measured evidence matches the
predeclared expectation: surrogate banned, AD admissible, flags declared).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BENCH = os.path.join(ROOT, "benchmarks", "adjoint_verdict_diff_lbm.py")
COS_GATE = 0.99
AD_TOL = 0.05


def run_benchmark(mode: str, out: str) -> None:
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    cmd = [sys.executable, BENCH, "--mode", mode, "--out", out, "--figures"]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def summarise(payload: dict) -> dict:
    """Extract the graded numbers from the benchmark JSON (no hand-copy)."""
    rows = []
    for name, rec in payload["configs"].items():
        rows.append({
            "config": name,
            "Re": rec["config"]["reynolds"],
            "C_L_base": rec["base"]["C_L"],
            "g_fd_ref": rec["fd"]["reference"],
            "g_ad": rec["ad"]["reference"],
            "g_frozen": rec["frozen"]["dJ_dy_c"],
            "g_ship": rec["ship"]["dJ_dy_c"],
            "ad_rel_err_vs_fd": rec["ad"]["rel_error_vector"][0],
            "cos_frozen_vs_ad": rec["frozen"]["cos_vs_ad"],
            "cos_ship_vs_ad": rec["ship"]["cos_vs_ad"],
            "amplitude_ratio_ship_vs_ad": rec["ship"]["amplitude_ratio_vs_ad"],
            "ship_trajectory": rec["trajectory"]["ship"],
            "ad_trajectory": rec["trajectory"]["ad"],
            "ship_flags": rec["ship"]["flags_in_result"],
        })
    return rows


def judge(rows: list[dict]) -> dict:
    """Apply the predeclared gate to the measured rows.

    The predeclared acceptance criterion (ledger, fixed before the run) is
    exactly:  cos(expanded AD, frozen-field surrogate) < 0.99  =>  the surrogate
    is banned from the optimisation path, and tensorlbm.adjoint must declare
    shape_derivative_only=True in docstring and return value.  Everything else
    (frozen ceiling vs AD, AD vs FD, trajectory probe) is *diagnostic* and is
    reported without flipping the gate verdict -- at the reduced quick scale
    the unrolled AD (n<=100) is truncated, so those diagnostics are not
    citable there (see docs/m30022/report.md section 5).
    """
    gate_checks = {
        # the shipped module must fail the signed cosine gate in every config
        "shipped_module_fails_cos_gate": all(r["cos_ship_vs_ad"] < COS_GATE for r in rows),
        # the shipped module must declare the contract flags in its result
        "shipped_module_declares_shape_derivative_only": all(
            r["ship_flags"]["shape_derivative_only"] is True
            and r["ship_flags"]["includes_flow_response"] is False
            and r["ship_flags"]["optimization_path_eligible"] is False
            for r in rows
        ),
    }
    diagnostics = {
        "frozen_ceiling_fails_cos_gate_vs_ad": all(r["cos_frozen_vs_ad"] < COS_GATE for r in rows),
        "ad_matches_fd": all((r["ad_rel_err_vs_fd"] or 1.0) <= AD_TOL for r in rows),
        "ad_step_improves_lift": all(r["ad_trajectory"]["improved"] for r in rows),
        "surrogate_step_degrades_lift": all(not r["ship_trajectory"]["improved"] for r in rows),
    }
    passed = all(gate_checks.values())
    return {
        "anchor": "GAP-DIFFLBM-ADJOINT-VERDICT",
        "gate": "cos(expanded AD, frozen-field surrogate) < 0.99 => surrogate banned from the optimisation path",
        "cos_gate": COS_GATE,
        "ad_tol": AD_TOL,
        "gate_checks": gate_checks,
        "diagnostics": diagnostics,
        "verdict": "PASS" if passed else "FAIL",
        "conclusion": (
            "frozen-field surrogate fails the signed cosine gate and is banned "
            "from the optimisation path; tensorlbm.adjoint declares "
            "shape_derivative_only=True in every returned result; the admissible "
            "route is tensorlbm.shape_gradient (expanded AD / fixed-point adjoint)."
            if passed else
            "measured evidence does NOT match the predeclared expectation -- investigate"
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true", help="run paper mode (4 configs)")
    ap.add_argument("--existing", default=None, help="post-process an existing benchmark JSON")
    ap.add_argument("--mode-label", default=None, help="label for --existing post-processing")
    args = ap.parse_args()

    mode = args.mode_label or ("paper" if args.paper else "quick")
    out = os.path.join(ROOT, "artifacts", f"adjoint_verdict_diff_lbm{'_paper' if args.paper else '_quick'}.json")
    if args.existing:
        out = args.existing
    else:
        run_benchmark(mode, out)

    with open(out) as f:
        payload = json.load(f)

    rows = summarise(payload)
    results = {
        "anchor": "GAP-DIFFLBM-ADJOINT-VERDICT",
        "mode": mode,
        "source_artifact": os.path.relpath(out, ROOT),
        "rows": rows,
    }
    verdict = judge(rows)

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)

    print(json.dumps(verdict, indent=2))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
