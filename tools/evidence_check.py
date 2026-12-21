"""Structural content check for the archived lbm-cavity-ghia-re1000 draft.

Checks:
1. Archived manuscript exists under development evidence
2. Ghia 1982 reference is cited
3. u-RMSE values (1.552%, 0.624%, 0.403%) are present
4. Grid convergence is documented (64, 128, 256)
5. Literature review includes 7+ papers
6. Error analysis is present

These string-presence checks do not validate the manuscript's scientific
claims.  The results JSON remains a separate dependency and is reported
missing rather than synthesized.
"""

import json
import re
from pathlib import Path

MANUSCRIPT_PATH = (
    Path(__file__).parent.parent
    / "development"
    / "evidence"
    / "m33753"
    / "lbm-cavity-ghia-re1000"
    / "manuscript.md"
)
RESULTS_PATH = Path(__file__).parent.parent / "artifacts" / "cavity-re1000" / "results.json"


def check_manuscript_exists():
    """Check if manuscript exists."""
    if not MANUSCRIPT_PATH.exists():
        return False, "Manuscript not found"
    return True, "Manuscript exists"


def check_ghia_reference():
    """Check if Ghia 1982 reference is cited."""
    content = MANUSCRIPT_PATH.read_text()
    if "Ghia" in content and "1982" in content:
        return True, "Ghia 1982 reference cited"
    return False, "Ghia 1982 reference not found"


def check_rmse_values():
    """Check if u-RMSE values are present."""
    content = MANUSCRIPT_PATH.read_text()
    target_rmse = ["1.552", "0.624", "0.403"]
    found = []
    for rmse in target_rmse:
        if rmse in content:
            found.append(rmse)
    if len(found) == 3:
        return True, f"RMSE values found: {found}"
    return False, f"RMSE values not found. Found: {found}"


def check_grid_convergence():
    """Check if grid convergence is documented."""
    content = MANUSCRIPT_PATH.read_text()
    grids = ["64", "128", "256"]
    found = []
    for grid in grids:
        if grid in content:
            found.append(grid)
    if len(found) == 3:
        return True, f"Grid resolutions found: {found}"
    return False, f"Grid resolutions not found. Found: {found}"


def check_literature_review():
    """Check if literature review includes 7+ papers."""
    content = MANUSCRIPT_PATH.read_text()
    # Count references
    references = re.findall(r"^\d+\.", content, re.MULTILINE)
    if len(references) >= 7:
        return True, f"Literature review has {len(references)} references"
    return False, f"Literature review has only {len(references)} references (need >= 7)"


def check_error_analysis():
    """Check if error analysis is present."""
    content = MANUSCRIPT_PATH.read_text()
    if "RMSE" in content and "Error" in content:
        return True, "Error analysis present"
    return False, "Error analysis not found"


def check_results_json():
    """Check if results.json exists and has correct structure."""
    if not RESULTS_PATH.exists():
        return False, "results.json not found"

    with open(RESULTS_PATH) as f:
        results = json.load(f)

    if len(results) != 3:
        return False, f"Expected 3 results, got {len(results)}"

    for r in results:
        if "n" not in r or "rmse_pct" not in r:
            return False, "Missing required fields in results"

    return True, "results.json has correct structure"


def main():
    checks = [
        ("Manuscript exists", check_manuscript_exists),
        ("Ghia 1982 reference", check_ghia_reference),
        ("RMSE values", check_rmse_values),
        ("Grid convergence", check_grid_convergence),
        ("Literature review", check_literature_review),
        ("Error analysis", check_error_analysis),
        ("Results JSON", check_results_json),
    ]

    all_passed = True
    for name, check_func in checks:
        passed, message = check_func()
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {message}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\nAll checks passed!")
        return 0
    else:
        print("\nSome checks failed!")
        return 1


if __name__ == "__main__":
    exit(main())
