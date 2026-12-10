#!/usr/bin/env python3
"""test_sphere_drag_accuracy.py — Verify sphere drag C_D(Re) accuracy.

Reads results from ``runs/sphere_drag_re_sweep/results.json`` and checks:
1. Stokes region (Re=0.1, 1): Cd error ≤ 3% vs 24/Re.
2. Transition region (Re=10-100): Cd error ≤ 5% vs Clift-Gauvin.
3. Newton region (Re=500, 1000): Cd error ≤ 8% vs Clift-Gauvin.
4. Force method consistency: MEM vs PF diff ≤ 1%.
5. Grid convergence: Order p ≥ 1.5 (for Re=10, 100, 1000).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_PATH = REPO_ROOT / "runs" / "sphere_drag_re_sweep" / "results.json"


def stokes_cd(re: float) -> float:
    return 24.0 / re


def clift_gauvin_cd(re: float) -> float:
    term1 = 24.0 / re * (1.0 + 0.15 * re**0.687)
    term2 = 0.42 / (1.0 + 42500.0 * re**-1.165)
    return term1 + term2


def verify_sphere_drag_accuracy(results_path: Path) -> bool:
    """Return whether the complete matrix meets the original evaluator gates."""
    if not results_path.is_file():
        print(f"FAIL: Results file not found: {results_path}")
        print("Run benchmarks/pending/sphere_drag_re_sweep/run.py --sweep --grid-study first.")
        return False

    with results_path.open() as f:
        data = json.load(f)

    cases = data["cases"]
    pairs = [(case["Re"], case["D_cells"]) for case in cases]
    if len(pairs) != len(set(pairs)):
        print("FAIL: Duplicate Re/D pairs in the results")
        return False
    required = {(re, 40) for re in (0.1, 1, 10, 50, 100, 200, 500, 1000)}
    required.update((re, d) for re in (10, 100, 1000) for d in (10, 20))
    observed = {
        (case["Re"], case["D_cells"])
        for case in cases
        if not case["diverged"]
        and case["steps_done"] == case["steps_requested"]
        and case["got"]["n_samples"] > 0
    }
    missing = sorted(required - observed)
    if missing:
        print(f"INCOMPLETE: Missing or unfinished Re/D pairs: {missing}")
    verdicts = []

    # 1. Stokes Region (Re=0.1, 1)
    print("\n=== Stokes Region (Re < 1) ===")
    for case in cases:
        if case["Re"] in [0.1, 1] and case["D_cells"] == 40:
            cd = case["got"]["Cd_MEM"]
            ref = stokes_cd(case["Re"])
            err = abs(cd - ref) / ref * 100
            passed = err <= 3.0
            verdicts.append(
                {"case": case["case"], "region": "Stokes", "passed": passed, "err_pct": err}
            )
            print(
                f"  Re={case['Re']}: Cd={cd:.5f}, Ref={ref:.5f}, Err={err:+.2f}% {'PASS' if passed else 'FAIL'}"
            )

    # 2. Transition Region (Re=10-100)
    print("\n=== Transition Region (Re=10-100) ===")
    for case in cases:
        if case["Re"] in [10, 50, 100] and case["D_cells"] == 40:
            cd = case["got"]["Cd_MEM"]
            ref = clift_gauvin_cd(case["Re"])
            err = abs(cd - ref) / ref * 100
            passed = err <= 5.0
            verdicts.append(
                {"case": case["case"], "region": "Transition", "passed": passed, "err_pct": err}
            )
            print(
                f"  Re={case['Re']}: Cd={cd:.5f}, Ref={ref:.5f}, Err={err:+.2f}% {'PASS' if passed else 'FAIL'}"
            )

    # 3. Newton Region (Re=500, 1000)
    print("\n=== Newton Region (Re=500, 1000) ===")
    for case in cases:
        if case["Re"] in [500, 1000] and case["D_cells"] == 40:
            cd = case["got"]["Cd_MEM"]
            ref = clift_gauvin_cd(case["Re"])
            err = abs(cd - ref) / ref * 100
            passed = err <= 8.0
            verdicts.append(
                {"case": case["case"], "region": "Newton", "passed": passed, "err_pct": err}
            )
            print(
                f"  Re={case['Re']}: Cd={cd:.5f}, Ref={ref:.5f}, Err={err:+.2f}% {'PASS' if passed else 'FAIL'}"
            )

    # 4. Force Method Consistency (MEM vs PF)
    print("\n=== Force Method Consistency (MEM vs PF) ===")
    for case in cases:
        if case["D_cells"] == 40:
            diff = case["got"]["Cd_MEM_vs_PF_diff_pct"]
            passed = diff <= 1.0
            verdicts.append(
                {
                    "case": case["case"],
                    "region": "ForceConsistency",
                    "passed": passed,
                    "err_pct": diff,
                }
            )
            print(f"  Re={case['Re']}: MEM-PF diff={diff:.2f}% {'PASS' if passed else 'FAIL'}")

    # 5. Grid Convergence (Re=10, 100, 1000)
    print("\n=== Grid Convergence (Re=10, 100, 1000) ===")
    for re in [10, 100, 1000]:
        re_cases = [c for c in cases if c["Re"] == re and c["D_cells"] in [10, 20, 40]]
        if len(re_cases) < 3:
            print(f"  Re={re}: Insufficient grid data (need D=10,20,40)")
            continue

        # Sort by D
        re_cases.sort(key=lambda x: x["D_cells"])
        ds = [c["D_cells"] for c in re_cases]
        cds = [c["got"]["Cd_MEM"] for c in re_cases]
        ref = clift_gauvin_cd(re)

        # Compute order of convergence p
        # Cd(D) = Cd_inf + C / D^p
        # log((Cd(D1)-Cd(D2))/(Cd(D2)-Cd(D3))) = p * log(h1/h2) ... simplified:
        # p = log((Cd(D2)-Cd(D1))/(Cd(D3)-Cd(D2))) / log(D3/D2)
        if len(ds) == 3:
            d1, d2, d3 = ds
            c1, c2, c3 = cds
            denom = c3 - c2
            if abs(denom) > 1e-10 and (c2 - c1) / denom > 0:
                p = np.log((c2 - c1) / denom) / np.log(d3 / d2)
                passed = p >= 1.5
                verdicts.append(
                    {
                        "case": f"Re{re}_GridConv",
                        "region": "GridConvergence",
                        "passed": passed,
                        "err_pct": p,
                    }
                )
                print(f"  Re={re}: p={p:.2f} {'PASS' if passed else 'FAIL'} (Cd: {cds})")
            else:
                print(f"  Re={re}: Undefined grid convergence order")
                verdicts.append(
                    {
                        "case": f"Re{re}_GridConv",
                        "region": "GridConvergence",
                        "passed": False,
                        "err_pct": float("nan"),
                    }
                )
        else:
            print(f"  Re={re}: Insufficient grid points")

    # Summary
    print("\n=== SUMMARY ===")
    all_passed = not missing and bool(verdicts) and all(v["passed"] for v in verdicts)
    for v in verdicts:
        print(
            f"  {v['case']} ({v['region']}): {'PASS' if v['passed'] else 'FAIL'} (err={v['err_pct']:.2f})"
        )

    if all_passed:
        print("\nALL TESTS PASSED")
        return True
    else:
        print("\nSOME TESTS FAILED")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    raise SystemExit(0 if verify_sphere_drag_accuracy(args.results) else 1)
