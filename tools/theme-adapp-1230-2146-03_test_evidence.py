"""Run and record the focused and regression checks for the tau contract audit."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-2146-03"
OUTPUT = ROOT / "docs" / TASK_KEY / f"{TASK_KEY}_test_evidence.json"
TOOL = ROOT / "tools" / f"{TASK_KEY}_tau_materialization_contract.py"
BASELINE = ROOT / "docs" / TASK_KEY / f"{TASK_KEY}_baseline.json"
RESULTS = ROOT / "docs" / TASK_KEY / f"{TASK_KEY}_results.json"
FOCUSED = [
    "tests/test_theme-adapp-1230-2146-03_tau_materialization_contract.py",
]
REGRESSION = [
    "tests/test_theme_adapp_1229_1825_76_tau_validation.py",
    "tests/test_theme_adapp_1230_1929_04_population_materialization_contract.py",
    "tests/test_gemm_step.py",
    "tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py",
    "tests/test_theme-adapp-1230-0609-81_full_step_ad_equivalence.py",
]


def _run(command: list[str]) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for key, pattern in (
        ("passed", r"(\d+) passed"),
        ("failed", r"(\d+) failed"),
        ("skipped", r"(\d+) skipped"),
        ("errors", r"(\d+) errors?"),
    ):
        matches = re.findall(pattern, completed.stdout)
        if matches:
            counts[key] = int(matches[-1])
    return {
        "command": command,
        "exit_code": completed.returncode,
        "counts": counts,
    }


def main() -> int:
    records = [
        _run([sys.executable, "-m", "pytest", "-q", *FOCUSED]),
        _run([sys.executable, "-m", "pytest", "-q", *REGRESSION]),
        _run([sys.executable, str(TOOL), "--check-baseline", str(BASELINE)]),
        _run([sys.executable, str(TOOL), "--check", str(RESULTS)]),
    ]
    payload = {
        "schema_version": 1,
        "task_key": TASK_KEY,
        "records": records,
        "summary": {
            "commands": len(records),
            "all_exit_zero": all(record["exit_code"] == 0 for record in records),
            "pytest_passed": sum(record["counts"]["passed"] for record in records[:2]),
            "pytest_failed": sum(record["counts"]["failed"] for record in records[:2]),
            "pytest_skipped": sum(record["counts"]["skipped"] for record in records[:2]),
            "pytest_errors": sum(record["counts"]["errors"] for record in records[:2]),
        },
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["all_exit_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
