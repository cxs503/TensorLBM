#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-CG — results.json -> verdict.json (zero-hand-copy)."""

import json
import sys
from pathlib import Path


def main() -> int:
    results_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("artifacts/LBM-SPHERE-DRAG-CG/results.json")
    )
    verdict_path = results_path.parent / "verdict.json"
    data = json.loads(results_path.read_text())
    cases = data["cases"]
    tol = data.get("tolerance_pct", 5.0)

    rows = []
    max_err = 0.0
    all_pass = True
    for c in cases:
        err = abs(c["err_pct_cg"])
        max_err = max(max_err, err)
        ok = err <= tol and not c["diverged"]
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

    verdict = {
        "benchmark": "LBM-SPHERE-DRAG-CG",
        "anchor": "CAP-SPHERE-RESISTANCE",
        "reference": "Clift-Gauvin (Clift, Grace & Weber 1978)",
        "tolerance_pct": tol,
        "verdict": "PASS" if all_pass else "FAIL",
        "max_abs_err_pct": round(max_err, 4),
        "rows": rows,
        "generated_from": str(results_path),
    }
    verdict_path.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"verdict -> {verdict_path}: {verdict['verdict']} (max_err={max_err:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
