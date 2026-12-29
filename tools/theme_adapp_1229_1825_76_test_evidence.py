#!/usr/bin/env python3
"""Run and record the focused regression suite for the tau-validation fix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "tensorlbm.adapp.tau-validation.tests.v1"
SUITES = (
    (
        "new_validation",
        ["tests/test_theme_adapp_1229_1825_76_tau_validation.py"],
    ),
    (
        "core_regression",
        [
            "tests/test_gemm_step.py",
            "tests/test_differentiable_step_equivalence.py",
            "tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py",
            "tests/test_suboff_common_gemm_matrices.py",
            "tests/test_mixed_ad.py",
        ],
    ),
)


def _counts(output: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key in ("passed", "failed", "skipped", "xfailed", "xpassed", "deselected"):
        match = re.search(rf"(\d+) {key}\b", output)
        if match:
            counts[key] = int(match.group(1))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path("src").resolve())
    records = []
    for name, paths in SUITES:
        command = [sys.executable, "-m", "pytest", "-q", *paths]
        started = time.perf_counter()
        proc = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        wall_s = time.perf_counter() - started
        log_path = args.out_dir / f"pytest_{name}.txt"
        log_path.write_text(proc.stdout, encoding="utf-8")
        records.append(
            {
                "name": name,
                "command": command,
                "returncode": proc.returncode,
                "wall_s": wall_s,
                "counts": _counts(proc.stdout),
                "log": log_path.name,
            }
        )
    payload = {
        "schema": SCHEMA,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_file_sha256": hashlib.sha256(
            Path("src/tensorlbm/gemm_step.py").read_bytes()
        ).hexdigest(),
        "suites": records,
        "all_passed": all(row["returncode"] == 0 for row in records),
    }
    (args.out_dir / "pytest_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
