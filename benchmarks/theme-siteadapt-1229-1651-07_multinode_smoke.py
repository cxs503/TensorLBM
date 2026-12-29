#!/usr/bin/env python3
"""Run a tiny one-rank/two-rank full-node smoke comparison and write JSON."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_FX_PATTERN = re.compile(r"FX step=(\d+) fx=([^\s]+) fy=([^\s]+) fz=([^\s]+)")


def _parse_output(text: str) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    records: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"SRES ", text):
        value, _ = decoder.raw_decode(text[match.end() :])
        if isinstance(value, dict):
            records.append(value)
    forces = [
        {
            "step": int(match.group(1)),
            "fx": float(match.group(2)),
            "fy": float(match.group(3)),
            "fz": float(match.group(4)),
        }
        for match in _FX_PATTERN.finditer(text)
    ]
    return records, forces


def _run(command: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "src"), str(root), environment.get("PYTHONPATH", "")])
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    return subprocess.run(
        command,
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _summarise_run(
    name: str,
    command: list[str],
    completed: subprocess.CompletedProcess[str],
    expected_ranks: int,
    expected_steps: int,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    records, forces = _parse_output(completed.stdout)
    finite_all = bool(records) and all(record.get("finite") is True for record in records)
    steps_complete = bool(records) and all(
        record.get("steps_done") == expected_steps for record in records
    )
    summary = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "n_sres": len(records),
        "expected_ranks": expected_ranks,
        "n_fx": len(forces),
        "expected_steps": expected_steps,
        "finite_all": finite_all,
        "steps_complete": steps_complete,
        "ranks": [
            {
                "rank": record.get("rank"),
                "node": record.get("node"),
                "local_rank": record.get("local_rank"),
                "finite": record.get("finite"),
                "steps_done": record.get("steps_done"),
                "nzl": record.get("nzl"),
                "z0": record.get("z0"),
                "lo_kind": record.get("lo_kind"),
                "hi_kind": record.get("hi_kind"),
            }
            for record in records
        ],
    }
    if completed.returncode != 0:
        summary["stderr_tail"] = completed.stderr.splitlines()[-8:]
    return summary, forces


def _max_relative_fx_deviation(
    reference: list[dict[str, float]], candidate: list[dict[str, float]]
) -> float:
    if len(reference) != len(candidate) or not reference:
        return math.inf
    worst = 0.0
    for left, right in zip(reference, candidate):
        if left["step"] != right["step"]:
            return math.inf
        denominator = max(1e-12, abs(left["fx"]))
        worst = max(worst, abs(right["fx"] - left["fx"]) / denominator)
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--L", type=int, default=12)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warm", type=int, default=1)
    args = parser.parse_args(argv)
    if args.L < 8 or args.steps < 1 or args.warm < 0:
        parser.error("L must be >= 8, steps >= 1 and warm >= 0")

    root = Path(__file__).resolve().parents[1]
    common = [
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--mode",
        "fullnode",
        "--L",
        str(args.L),
        "--steps",
        str(args.steps),
        "--warm",
        str(args.warm),
        "--pin",
        "none",
        "--threads",
        "1",
        "--init",
        "uniform",
        "--log-every",
        "1",
    ]
    command1 = [sys.executable, *common, "--n-nodes", "1", "--p-local", "1"]
    command2 = [
        "torchrun",
        "--standalone",
        "--nproc_per_node",
        "2",
        *common,
        "--n-nodes",
        "2",
        "--p-local",
        "1",
    ]
    completed1 = _run(command1, root)
    completed2 = _run(command2, root)
    run1, forces1 = _summarise_run("one_rank", command1[1:], completed1, 1, args.steps)
    run2, forces2 = _summarise_run("two_rank", command2[1:], completed2, 2, args.steps)
    deviation = _max_relative_fx_deviation(forces1, forces2)
    tolerance = 1e-5
    passed = (
        run1["returncode"] == 0
        and run2["returncode"] == 0
        and run1["n_sres"] == 1
        and run2["n_sres"] == 2
        and run1["n_fx"] == args.steps
        and run2["n_fx"] == args.steps
        and run1["finite_all"]
        and run2["finite_all"]
        and run1["steps_complete"]
        and run2["steps_complete"]
        and math.isfinite(deviation)
        and deviation <= tolerance
    )
    result = {
        "schema": "multinode-smoke/v1",
        "case": {"L": args.L, "steps": args.steps, "warm": args.warm, "threads": 1},
        "runs": [run1, run2],
        "max_relative_fx_deviation": deviation if math.isfinite(deviation) else None,
        "fx_tolerance": tolerance,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"passed": passed, "max_relative_fx_deviation": result["max_relative_fx_deviation"]}
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
