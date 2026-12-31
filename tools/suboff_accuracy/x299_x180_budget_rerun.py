#!/usr/bin/env python3
"""X299 — verification debt: X180 confirmation-budget gate on current main.

Runs X180 --check and pytest, outputs findings. No solver steps.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

X180_TOOL = Path("tools/suboff_accuracy/x180_confirm_budget_repair.py")
X299_TEST = Path("tools/suboff_accuracy/x299_test_x180_budget_rerun.py")
X180_JSON = Path("docs/suboff_accuracy/X180_confirm_budget_repair.json")
OUTPUT_JSON = Path("docs/suboff_accuracy/X299_x180_budget_rerun.json")
OUTPUT_MD = Path("docs/suboff_accuracy/X299_x180_budget_rerun.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description="X299: X180 verification debt rerun")
    parser.add_argument("--check", action="store_true", help="verify committed X180 JSON/MD against fresh build")
    args = parser.parse_args(argv)

    if args.check:
        result = subprocess.run(
            [sys.executable, str(X180_TOOL), "--check"],
            capture_output=True, text=True, timeout=60
        )
        print(f"X180 --check rc={result.returncode}, output={result.stdout.strip()}")
        return result.returncode

    # Run X180 --check
    check_result = subprocess.run(
        [sys.executable, str(X180_TOOL), "--check"],
        capture_output=True, text=True, timeout=60
    )
    check_rc = check_result.returncode
    check_output = check_result.stdout.strip()

    # Run pytest
    test_result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(X299_TEST)],
        capture_output=True, text=True, timeout=120
    )
    test_output = test_result.stdout.strip()
    test_rc = test_result.returncode

    # Load X180 JSON for reference
    x180_data = json.loads(X180_JSON.read_text(encoding="utf-8"))

    findings = {
        "tool": "X299",
        "schema": "x299-x180-budget-rerun/v1",
        "check_rc": check_rc,
        "check_output": check_output,
        "test_rc": test_rc,
        "test_output": test_output,
        "x180_committed_rows": len(x180_data.get("cost_only_rows", [])),
        "x180_eligible_rows": x180_data.get("selection_gate", {}).get("n_selection_eligible", 0),
        "x180_validated_cheapest": x180_data.get("validated_cheapest"),
        "summary": {
            "check_passed": check_rc == 0,
            "test_passed": test_rc == 0,
            "x180_eligible": x180_data.get("selection_gate", {}).get("n_selection_eligible", 0),
            "x180_cheapest": x180_data.get("validated_cheapest")
        }
    }

    OUTPUT_JSON.write_text(json.dumps(findings, indent=2), encoding="utf-8")
    OUTPUT_MD.write_text(f"# X299 — X180 verification debt rerun\n\n"
                         f"**Check rc:** {check_rc}\n"
                         f"**Check output:** {check_output}\n"
                         f"**Test rc:** {test_rc}\n"
                         f"**Test output:** {test_output}\n"
                         f"**X180 eligible rows:** {findings['x180_eligible_rows']}\n"
                         f"**X180 validated cheapest:** {findings['x180_validated_cheapest']}\n",
                         encoding="utf-8")

    print(f"X299 complete: check rc={check_rc}, test rc={test_rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
