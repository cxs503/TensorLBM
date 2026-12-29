#!/usr/bin/env python3
"""Reproduce the multi-node ladder timing-provenance counterexample.

The SRES input is a real archived solver record.  The timestamp log is a
deliberately truncated synthetic fixture used only to exercise the analyser's
evidence contract; it is never presented as a performance measurement.
"""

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


def _write_fixture(directory: Path) -> tuple[Path, Path]:
    record = json.loads(ARCHIVED_SRES.read_text(encoding="utf-8"))
    record["steps"] = 2000
    record["steps_done"] = 2000
    sres = directory / "sres_timing_repro.json"
    sres.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    timed = directory / "timed_timing_repro.log"
    timed.write_text(
        "".join(
            f"{1000.0 + 0.385 * (step - 1):.3f} FX step={step} fx=0 fy=0 fz=0\n"
            for step in range(1, 21)
        ),
        encoding="utf-8",
    )
    return sres, timed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="timing-provenance-") as raw:
        work = Path(raw)
        sres, timed = _write_fixture(work)
        out = work / "out"
        command = [
            sys.executable,
            str(ANALYSER),
            "--fetch",
            str(work),
            "--out",
            str(out),
            "--job-id",
            "timing_repro",
            "--tag",
            "timing_repro",
            "--nodes",
            "2",
            "--cpus-per-node",
            "592",
            "--ref-ms",
            "628.251",
            "--ref-batch",
            "slow",
            "--waited-s",
            "0",
            "--wall-s",
            "0",
            "--rc",
            "0",
        ]
        if args.strict:
            command.append("--strict-timing")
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
        result_path = out / "rung_timing_repro.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        payload = {
            "schema": "theme-siteadapt-1229-2148-36-timing-repro/v1",
            "fixture": {
                "sres_source": "docs/evidence/mn_r3/sres_mnr3a_p2.json",
                "sres_sha256": __import__("hashlib").sha256(ARCHIVED_SRES.read_bytes()).hexdigest(),
                "timestamp_log": "synthetic truncated fixture: steps 1..20 only",
                "sres_steps_done": 2000,
                "timestamp_steps": list(range(1, 21)),
                "is_performance_measurement": False,
            },
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "result": result,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "returncode": completed.returncode,
                    "t2000_basis": result.get("t2000_basis"),
                    "timing_provenance": result.get("timing_provenance"),
                },
                sort_keys=True,
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
