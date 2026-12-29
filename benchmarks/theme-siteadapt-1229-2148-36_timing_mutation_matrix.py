#!/usr/bin/env python3
"""Run the predeclared timing-evidence mutation matrix for the ladder analyser."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSER = ROOT / "examples" / "suboff_multinode_fast" / "analyse_ladder.py"
ARCHIVED_SRES = ROOT / "docs" / "evidence" / "mn_r3" / "sres_mnr3a_p2.json"


def _lines(steps: list[int] | range, start: float = 1000.0) -> str:
    return "".join(
        f"{start + 0.385 * index:.3f} FX step={step} fx=0 fy=0 fz=0\n"
        for index, step in enumerate(steps)
    )


def _cases() -> list[tuple[str, str | None, bool, bool]]:
    complete = _lines(range(1, 2001))
    partial = _lines(range(1, 21))
    return [
        ("complete_control", complete, True, True),
        ("complete_with_extra_steps", complete + _lines([2001, 2002], start=1770.0), True, True),
        ("partial_20", partial, True, False),
        ("missing_first", _lines(range(2, 21)), True, False),
        ("missing_middle", _lines(range(1, 11)) + _lines(range(12, 22)), True, False),
        ("duplicate", partial + _lines([20]), True, False),
        ("reordered", _lines(range(20, 0, -1)), True, False),
        ("malformed_timestamp", "bad FX step=1 fx=0 fy=0 fz=0\n" + partial, True, False),
        ("nonfinite_nan", "nan FX step=1 fx=0 fy=0 fz=0\n" + partial, True, False),
        ("nonfinite_inf", "inf FX step=1 fx=0 fy=0 fz=0\n" + partial, True, False),
        ("nonpositive_step", _lines([0, 1, 2]), True, False),
        (
            "timestamp_regression",
            "1001.000 FX step=1 fx=0 fy=0 fz=0\n1000.000 FX step=2 fx=0 fy=0 fz=0\n",
            True,
            False,
        ),
        ("empty_present", "", True, False),
        ("absent", None, False, False),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    record = json.loads(ARCHIVED_SRES.read_text(encoding="utf-8"))
    record["steps"] = 2000
    record["steps_done"] = 2000
    record["batch"] = "slow"
    rows = []
    with tempfile.TemporaryDirectory(prefix="timing-matrix-") as raw:
        root = Path(raw)
        for name, timed, create_timed, expected_pass in _cases():
            work = root / name
            work.mkdir()
            (work / "sres_case.json").write_text(json.dumps(record), encoding="utf-8")
            if create_timed:
                (work / "timed_case.log").write_text(timed or "", encoding="utf-8")
            out = work / "out"
            command = [
                sys.executable,
                str(ANALYSER),
                "--fetch",
                str(work),
                "--out",
                str(out),
                "--job-id",
                "case",
                "--tag",
                "case",
                "--nodes",
                "2",
                "--cpus-per-node",
                "592",
                "--ref-ms",
                "628.251",
                "--ref-batch",
                "slow",
                "--strict-timing",
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            result = json.loads((out / "rung_case.json").read_text(encoding="utf-8"))
            passed = completed.returncode == 0 and result["strict_timing_passed"] is True
            rows.append(
                {
                    "case": name,
                    "expected_pass": expected_pass,
                    "returncode": completed.returncode,
                    "strict_timing_passed": result["strict_timing_passed"],
                    "status": result["timing_provenance"]["status"],
                    "t2000_basis": result["t2000_basis"],
                    "matches_expectation": passed == expected_pass,
                }
            )

    invalid = [row for row in rows if not row["expected_pass"]]
    valid = [row for row in rows if row["expected_pass"]]
    payload = {
        "schema": "theme-siteadapt-1229-2148-36-timing-matrix/v1",
        "is_performance_measurement": False,
        "source_sres": "docs/evidence/mn_r3/sres_mnr3a_p2.json",
        "summary": {
            "total": len(rows),
            "invalid_cases": len(invalid),
            "invalid_rejected": sum(row["returncode"] != 0 for row in invalid),
            "valid_controls": len(valid),
            "valid_accepted": sum(row["returncode"] == 0 for row in valid),
            "all_match": all(row["matches_expectation"] for row in rows),
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
