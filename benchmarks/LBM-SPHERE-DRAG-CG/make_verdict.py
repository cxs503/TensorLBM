#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-CG — results.json -> verdict.json (zero-hand-copy)."""

import json
import math
import sys
from pathlib import Path


def judge_sweep(data):
    """Apply the published tolerance to a complete four-Reynolds sweep."""
    reference_path = Path(__file__).with_name("case") / "reference.json"
    reference = json.loads(reference_path.read_text())
    expected = sorted(float(re) for re in reference["reference"]["values"])
    tol = reference["tolerance"]["rel_tol_pct"]
    cases = data["cases"]
    actual = sorted(c["re_eff"] for c in cases)
    complete = (
        not data.get("smoke", False)
        and len(actual) == len(expected)
        and all(math.isclose(got, want, abs_tol=1e-6) for got, want in zip(actual, expected))
    )

    rows = []
    errors = []
    all_pass = True
    for c in cases:
        err = abs(c["err_pct_cg"])
        finite = math.isfinite(err) and math.isfinite(c["cd_window"])
        if finite:
            errors.append(err)
        ok = finite and err <= tol and not c["diverged"]
        all_pass = all_pass and ok
        rows.append(
            {
                "Re": c["re_eff"],
                "D": c["D"],
                "Cd_lbm": c["cd_window"],
                "Cd_ref_clift_gauvin": c["cd_ref_clift_gauvin"],
                "err_pct": c["err_pct_cg"],
                "within_5pct": ok,
                "diverged": c["diverged"],
                "steps": c["steps"],
                "n_window": c["n_window"],
                "drift_pct": c["drift_pct"],
                "domain_lu": c["domain_lu"],
                "blockage": c["blockage"],
            }
        )

    return {
        "benchmark": "LBM-SPHERE-DRAG-CG",
        "anchor": "CAP-SPHERE-RESISTANCE",
        "reference": "Clift-Gauvin (Clift, Grace & Weber 1978)",
        "tolerance_pct": tol,
        "verdict": ("PASS" if all_pass else "FAIL") if complete else "INCOMPLETE",
        "expected_re": expected,
        "observed_re": actual,
        "max_abs_err_pct": round(max(errors), 4) if errors else None,
        "rows": rows,
    }


def main() -> int:
    results_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("artifacts/LBM-SPHERE-DRAG-CG/results.json")
    )
    verdict_path = results_path.parent / "verdict.json"
    verdict = judge_sweep(json.loads(results_path.read_text()))
    verdict["generated_from"] = str(results_path)
    verdict_path.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"verdict -> {verdict_path}: {verdict['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
