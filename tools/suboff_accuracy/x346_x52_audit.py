"""X346: Independent audit of X52's AFF-8 reference contamination finding.

Zero-shared independent verification: reads solver_runs JSON files directly
and solver_run.py source code, without importing X52's audit code.

X52 finding: 4/4 bare-hull artifacts have ct_reference=0.003667 (AFF-8)
while the case selects BARE_HULL (AFF-1).

This script independently verifies that claim.
"""
import json
import sys
import os
import re
from pathlib import Path

WORKTREE = Path(__file__).resolve().parent.parent.parent
BENCH_DIR = WORKTREE / "benchmarks" / "LBM-SUBOFF-BENCH"
SOLVER_RUNS_DIR = BENCH_DIR / "solver_runs"
SOLVER_RUN_PY = BENCH_DIR / "solver_run.py"
CASE_JSON = BENCH_DIR / "case.json"

# AFF-8 reference value (from X52)
AFF8_CT_REFERENCE = 0.003667

# AFF-1 (bare hull) reference values from Table 14 (from case.json P1)
AFF1_REFERENCES = {
    "5.92": 0.0031420662705313055,
    "10.00": 0.0030515568154928377,
    "11.84": 0.002991973287928694,
    "13.92": 0.0029408666666666667,
    "15.84": 0.0028966666666666667,
    "17.84": 0.0028583333333333333,
}


def read_solver_run_artifacts():
    """Read all solver_runs JSON files and extract ct_reference values."""
    results = {}
    for fname in sorted(SOLVER_RUNS_DIR.glob("*.json")):
        with open(fname) as f:
            data = json.load(f)
        result = data.get("result", {})
        ct_ref = result.get("ct_reference")
        hull_type = result.get("hull_type")
        anchor = data.get("anchor", fname.stem)
        results[fname.stem] = {
            "file": str(fname),
            "ct_reference": ct_ref,
            "hull_type": hull_type,
            "anchor": anchor,
        }
    return results


def trace_ct_reference_code():
    """Trace how ct_reference is assigned in solver_run.py."""
    with open(SOLVER_RUN_PY) as f:
        source = f.read()

    findings = {
        "has_hardcoded_aff8": False,
        "has_dynamic_computation": False,
        "ct_reference_assignment_lines": [],
        "aff8_comment": None,
        "hull_type_check": False,
    }

    # Look for ct_reference assignments
    for i, line in enumerate(source.split("\n"), 1):
        stripped = line.strip()
        if "ct_reference" in stripped and "=" in stripped:
            findings["ct_reference_assignment_lines"].append(
                {"line": i, "code": stripped}
            )
        if "0.003667" in stripped:
            findings["has_hardcoded_aff8"] = True
            findings["aff8_comment"] = stripped
        if "ct_reference = rt_n" in stripped or "ct_reference = " in stripped:
            # Check if it's a dynamic computation
            if "rt_n" in stripped or "0.5 * rho" in stripped:
                findings["has_dynamic_computation"] = True
        if "hull_type" in stripped and "BARE_HULL" in stripped:
            findings["hull_type_check"] = True

    return findings


def verify_case_hull_type():
    """Verify the case.json declares BARE_HULL."""
    with open(CASE_JSON) as f:
        case = json.load(f)
    hull_type = case.get("hull_configuration", {}).get("solver_hull_type")
    return hull_type


def main():
    print("=" * 60)
    print("X346 Independent Audit of X52's AFF-8 Reference Contamination")
    print("=" * 60)

    # Step 1: Read solver_runs artifacts
    print("\n[1] Reading solver_runs artifacts...")
    artifacts = read_solver_run_artifacts()
    print(f"    Found {len(artifacts)} solver_runs files")

    # Step 2: Check ct_reference values
    print("\n[2] Checking ct_reference values...")
    aff8_count = 0
    for name, info in artifacts.items():
        ct_ref = info["ct_reference"]
        is_aff8 = ct_ref == AFF8_CT_REFERENCE
        if is_aff8:
            aff8_count += 1
        status = "AFF-8 (WRONG)" if is_aff8 else "OK"
        print(f"    {name}: ct_reference={ct_ref} [{status}]")

    # Step 3: Trace code path
    print("\n[3] Tracing ct_reference code path in solver_run.py...")
    code_findings = trace_ct_reference_code()
    print(f"    Has hardcoded AFF-8 (0.003667): {code_findings['has_hardcoded_aff8']}")
    if code_findings["aff8_comment"]:
        print(f"    Comment: {code_findings['aff8_comment'][:80]}...")
    print(f"    Has dynamic computation: {code_findings['has_dynamic_computation']}")
    print(f"    Hull type check present: {code_findings['hull_type_check']}")
    for line_info in code_findings["ct_reference_assignment_lines"]:
        print(f"    Line {line_info['line']}: {line_info['code'][:80]}")

    # Step 4: Verify case hull type
    print("\n[4] Verifying case.json hull_type...")
    case_hull = verify_case_hull_type()
    print(f"    case.json solver_hull_type: {case_hull}")

    # Step 5: Conclusion
    print("\n[5] Conclusion...")
    total = len(artifacts)
    if aff8_count == total and total > 0:
        print(f"    X52-F1 CONFIRMED: {aff8_count}/{total} artifacts have AFF-8 ct_reference")
        if code_findings["has_dynamic_computation"]:
            print("    Code path has been fixed (dynamic computation), but artifacts not updated")
        else:
            print("    Code path still uses hardcoded AFF-8 value")
        verdict = "X52-F1 STILL PRESENT"
    elif aff8_count == 0:
        print(f"    X52-F1 RESOLVED: 0/{total} artifacts have AFF-8 ct_reference")
        verdict = "X52-F1 RESOLVED"
    else:
        print(f"    X52-F1 PARTIAL: {aff8_count}/{total} artifacts have AFF-8 ct_reference")
        verdict = "X52-F1 PARTIALLY RESOLVED"

    # Step 6: Write results
    results = {
        "lane": "X346",
        "target": "X52",
        "verdict": verdict,
        "total_artifacts": total,
        "aff8_count": aff8_count,
        "artifacts": artifacts,
        "code_findings": code_findings,
        "case_hull_type": case_hull,
        "x52_f1_status": verdict,
        "solver_steps": 0,
        "remote_jobs": 0,
        "node_hours": 0,
    }

    output_path = WORKTREE / "docs" / "suboff_accuracy" / "X346_x52_audit.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n    Results written to {output_path}")

    return 0 if aff8_count == total else 1


if __name__ == "__main__":
    sys.exit(main())
