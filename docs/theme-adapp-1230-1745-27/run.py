#!/usr/bin/env python3
"""Reproduce the low-speed wall-law field AD numerical evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = Path(__file__).resolve().parent
TOOL = ROOT / "tools" / "theme-adapp-1230-1745-27_wall_low_speed_probe.py"
RESULTS = DOC / "results.json"
VERDICT = DOC / "verdict.json"


def main() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--output", str(RESULTS)],
        cwd=ROOT,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        return completed.returncode
    result = json.loads(RESULTS.read_text(encoding="utf-8"))
    verdict = {
        "schema": "wall-field-low-speed-verdict-v1",
        "numerical_gate": result["summary"]["numerical_gate"],
        "solver_source_sha256": result["solver_source_sha256"],
        "independent_verification": "pending",
        "engineering_usability": "not_claimed",
        "checks": result["summary"]["checks"],
        "key_numbers": {
            "forward_cases": result["summary"]["forward_cases"],
            "max_forward_relative_error": result["summary"]["max_forward_relative_error"],
            "max_comparable_gradient_relative_error": result["summary"][
                "max_comparable_gradient_relative_error"
            ],
            "legacy_defects_reproduced": result["summary"]["legacy_defects_reproduced"],
            "legacy_extreme_cases": result["summary"]["legacy_extreme_cases"],
            "legacy_worst_extreme_relative_error": result["summary"][
                "legacy_worst_extreme_relative_error"
            ],
        },
        "not_run": [
            "independent heterogeneous-model verification",
            "full SUBOFF rollout or experimental C_T comparison",
            "remote or accelerator benchmarking",
        ],
    }
    VERDICT.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS.name} and {VERDICT.name}; independent verification pending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
