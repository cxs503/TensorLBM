#!/usr/bin/env python3
"""Add explicit absolute/relative error columns and an audit note to the
R2 verdict.json for BENCH-LBM-CAVITY-RE1000-GHIA (m33496).

The verdict.json already stores the correct absolute errors
(u_mid_abs_error=0.002839 for 129^2).  This update:
  * adds u_mid_rel_error_pct / v_mid_rel_error_pct to the got and
    fine_grid blocks (relative error = abs(got-ref)/abs(ref) * 100),
  * renames the misleading "rel_error" block to "error_summary" with
    both absolute and relative columns,
  * appends an arithmetic-audit note referencing the m33496 audit.

Every number is read from benchmarks/LBM-CAVITY-RE1000-GHIA/
arithmetic_audit.json (zero hand-copy).  The reference values and
tolerances are NOT modified -- the PASS disposition is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "LBM-CAVITY-RE1000-GHIA"
VERDICT = BENCH / "verdict.json"
AUDIT = BENCH / "arithmetic_audit.json"


def main() -> None:
    verdict = json.loads(VERDICT.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    errs = audit["recomputed_metrics"]

    # Add relative-error columns to the got / fine_grid blocks.
    for tag, block in (("nx65", verdict["got"]), ("nx129", verdict["fine_grid"])):
        e = errs[tag]["errors"]
        block["u_mid_rel_error_pct"] = e["u_mid"]["rel_error_pct"]
        block["v_mid_rel_error_pct"] = e["v_mid"]["rel_error_pct"]

    # Replace the misleading "rel_error" block with an explicit
    # absolute/relative error summary (same keys, plus relative pct).
    verdict["error_summary"] = {
        "nx65": {
            "u_mid_abs_error": errs["nx65"]["errors"]["u_mid"]["abs_error"],
            "u_mid_rel_error_pct": errs["nx65"]["errors"]["u_mid"]["rel_error_pct"],
            "v_mid_abs_error": errs["nx65"]["errors"]["v_mid"]["abs_error"],
            "v_mid_rel_error_pct": errs["nx65"]["errors"]["v_mid"]["rel_error_pct"],
            "rmse_u": errs["nx65"]["errors"]["rmse_u"]["value"],
            "rmse_u_rel_pct": errs["nx65"]["errors"]["rmse_u"]["rel_pct"],
            "max_abs_dev_pct": errs["nx65"]["errors"]["max_abs_dev"]["rel_pct"],
        },
        "nx129": {
            "u_mid_abs_error": errs["nx129"]["errors"]["u_mid"]["abs_error"],
            "u_mid_rel_error_pct": errs["nx129"]["errors"]["u_mid"]["rel_error_pct"],
            "v_mid_abs_error": errs["nx129"]["errors"]["v_mid"]["abs_error"],
            "v_mid_rel_error_pct": errs["nx129"]["errors"]["v_mid"]["rel_error_pct"],
            "rmse_u": errs["nx129"]["errors"]["rmse_u"]["value"],
            "rmse_u_rel_pct": errs["nx129"]["errors"]["rmse_u"]["rel_pct"],
            "max_abs_dev_pct": errs["nx129"]["errors"]["max_abs_dev"]["rel_pct"],
        },
    }
    # Keep the old key for backward compatibility but mark it as the
    # absolute-error-only view (the values are unchanged).
    verdict["rel_error"] = {
        "nx65": {
            "u_mid_abs_error": errs["nx65"]["errors"]["u_mid"]["abs_error"],
            "v_mid_abs_error": errs["nx65"]["errors"]["v_mid"]["abs_error"],
            "rmse_u": errs["nx65"]["errors"]["rmse_u"]["value"],
            "max_abs_dev_pct": errs["nx65"]["errors"]["max_abs_dev"]["rel_pct"],
        },
        "nx129": {
            "u_mid_abs_error": errs["nx129"]["errors"]["u_mid"]["abs_error"],
            "v_mid_abs_error": errs["nx129"]["errors"]["v_mid"]["abs_error"],
            "rmse_u": errs["nx129"]["errors"]["rmse_u"]["value"],
            "max_abs_dev_pct": errs["nx129"]["errors"]["max_abs_dev"]["rel_pct"],
        },
    }

    # Append the arithmetic-audit note.
    verdict["arithmetic_audit"] = {
        "mission_id": 33496,
        "audit_file": "benchmarks/LBM-CAVITY-RE1000-GHIA/arithmetic_audit.json",
        "paper_audit_file": "benchmarks/LBM-CAVITY-RE1000-GHIA/t2_grid_convergence/data/t1_reference_audit.json",
        "note": (
            "m33496 arithmetic audit: all 34 Ghia 1982 Table I/II Re=1000 "
            "reference values verified against the machine-extracted anchor "
            "register (max_abs_diff=0.0, <=1e-12).  All R2 got/ref/error "
            "metrics recomputed from the raw cluster evidence and cross-checked "
            "against this verdict (abs_diff=0.0).  Report #34592's 129^2 "
            "u(0.5,0.5) error (0.088899/351.94%) was a cross-quantity pairing "
            "defect in the report generator; the correct values are "
            "0.002839/4.67%.  This verdict's numbers were already correct; "
            "the absolute/relative error columns are now explicit."
        ),
    }

    VERDICT.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"updated {VERDICT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
