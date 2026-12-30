#!/usr/bin/env python3
"""Reproduce and gate the SUBOFF fast-CPU thread budget under a two-CPU affinity.

The parent pins each tiny solver invocation to two CPUs.  Eight predeclared
invalid cases request more threads than the per-rank budget; four valid cases
must remain finite and bitwise-stable against a pre-fix baseline.  The script
is site-free and uses only the generic ``taskset`` utility plus the repository
solver.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

SCHEMA = "suboff-fast-cpu-thread-budget-audit-v1"
AFFINITY_CPUS = 2
L = 4
STEPS = 1
TIMEOUT_S = 30

INVALID_CASES = [
    {"id": "p1_none_t3", "P": 1, "threads": 3, "pin": "none"},
    {"id": "p1_numa_t3", "P": 1, "threads": 3, "pin": "numa"},
    {"id": "p2_none_t2", "P": 2, "threads": 2, "pin": "none"},
    {"id": "p2_numa_t2", "P": 2, "threads": 2, "pin": "numa"},
    {"id": "p3_none_t1", "P": 3, "threads": 1, "pin": "none"},
    {"id": "p3_numa_t1", "P": 3, "threads": 1, "pin": "numa"},
    {"id": "p1_none_t4", "P": 1, "threads": 4, "pin": "none"},
    {"id": "p2_none_t3", "P": 2, "threads": 3, "pin": "none"},
]
VALID_CASES = [
    {"id": "p1_none_t1", "P": 1, "threads": 1, "pin": "none"},
    {"id": "p1_none_t2", "P": 1, "threads": 2, "pin": "none"},
    {"id": "p2_none_t1", "P": 2, "threads": 1, "pin": "none"},
    {"id": "p2_none_auto", "P": 2, "threads": 0, "pin": "none"},
]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_repo_root(), text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _worker(args: argparse.Namespace) -> int:
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    cfg = SuboffFastConfig(
        L=L,
        steps=STEPS,
        warm=0,
        P=args.P,
        threads=args.threads,
        pin=args.pin,
        init="uniform",
        log_every=1,
        max_wall=10.0,
        tag=args.case_id,
    )
    try:
        record = run_suboff_fast(cfg)
    except Exception as exc:  # structured probe result, not a hidden failure
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 2
    print(json.dumps({"ok": True, "record": record}, sort_keys=True), flush=True)
    return 0


def _parse_worker(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return {"ok": False, "error_type": "NoJSON", "error": "worker produced no JSON"}
    try:
        value = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {"ok": False, "error_type": "InvalidJSON", "error": str(exc)}
    return value if isinstance(value, dict) else {"ok": False, "error_type": "InvalidJSON"}


def _run_case(case: dict[str, Any], cpus: list[int]) -> dict[str, Any]:
    env = dict(os.environ)
    root = _repo_root()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TENSORLBM_GEMM_MM"] = "torch"
    requested = max(1, int(case["threads"]))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(requested)
    cmd = [
        "taskset",
        "-c",
        ",".join(str(cpu) for cpu in cpus),
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--case-id",
        case["id"],
        "--P",
        str(case["P"]),
        "--threads",
        str(case["threads"]),
        "--pin",
        case["pin"],
    ]
    completed = subprocess.run(
        cmd, cwd=root, env=env, text=True, capture_output=True, timeout=TIMEOUT_S, check=False
    )
    parsed = _parse_worker(completed.stdout)
    record = parsed.get("record") if parsed.get("ok") else None
    accepted = completed.returncode == 0 and isinstance(record, dict) and bool(record.get("finite"))
    threads = record.get("threads", []) if isinstance(record, dict) else []
    cpus_seen = record.get("cpus", []) if isinstance(record, dict) else []
    # ``record["threads"]`` is the sorted set of per-rank torch thread counts.
    # The conservative total budget is therefore ranks times the largest count.
    oversubscribed = bool(
        accepted
        and threads
        and cpus_seen
        and int(case["P"]) * max(int(value) for value in threads) > len(cpus)
    )
    return {
        "id": case["id"],
        "P": case["P"],
        "requested_threads": case["threads"],
        "pin": case["pin"],
        "returncode": completed.returncode,
        "accepted": accepted,
        "rejected_value_error": parsed.get("error_type") == "ValueError",
        "oversubscribed": oversubscribed,
        "worker": parsed,
        "stderr_tail": completed.stderr.splitlines()[-8:],
    }


def _relative_delta(left: float, right: float) -> float:
    return abs(left - right) / max(1.0e-12, abs(right))


def run_audit(compare_to: Path | None = None) -> dict[str, Any]:
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < AFFINITY_CPUS:
        raise RuntimeError("at least two CPUs must be available to the audit parent")
    cpus = affinity[:AFFINITY_CPUS]
    baseline: dict[str, Any] = {}
    if compare_to is not None:
        doc = json.loads(compare_to.read_text(encoding="utf-8"))
        for result in doc["results"]:
            worker = result["worker"]
            if result["id"] in {case["id"] for case in VALID_CASES} and worker.get("ok"):
                baseline[result["id"]] = worker["record"]
    results = []
    for case in INVALID_CASES + VALID_CASES:
        result = _run_case(case, cpus)
        if case in VALID_CASES and result["accepted"] and case["id"] in baseline:
            reference = baseline[case["id"]]
            current = result["worker"]["record"]
            result["baseline_fx_last"] = reference.get("fx_last")
            result["current_fx_last"] = current.get("fx_last")
            result["fx_abs_delta"] = abs(float(current["fx_last"]) - float(reference["fx_last"]))
            result["fx_rel_delta"] = _relative_delta(
                float(current["fx_last"]), float(reference["fx_last"])
            )
        results.append(result)
    invalid = results[: len(INVALID_CASES)]
    valid = results[len(INVALID_CASES) :]
    summary = {
        "affinity_cpus": len(cpus),
        "invalid_total": len(invalid),
        "invalid_accepted": sum(result["accepted"] for result in invalid),
        "invalid_rejected_value_error": sum(result["rejected_value_error"] for result in invalid),
        "invalid_oversubscribed": sum(result["oversubscribed"] for result in invalid),
        "valid_total": len(valid),
        "valid_accepted": sum(result["accepted"] for result in valid),
        "valid_finite": sum(result["accepted"] and result["worker"]["record"]["finite"] for result in valid),
        "valid_max_fx_rel_delta": max(
            (result.get("fx_rel_delta", 0.0) for result in valid), default=0.0
        ),
    }
    return {
        "schema": SCHEMA,
        "generated_at": _utc_now(),
        "source_commit": _source_commit(),
        "affinity_cpu_ids": cpus,
        "case_contract": {
            "L": L,
            "steps": STEPS,
            "warm": 0,
            "invalid": INVALID_CASES,
            "valid": VALID_CASES,
            "fx_rel_tolerance": 1.0e-12,
        },
        "results": results,
        "summary": summary,
    }


def check_audit(path: Path) -> list[str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if doc.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(doc.get("source_commit", ""))):
        errors.append("source_commit must be a full lowercase hexadecimal SHA")
    summary = doc.get("summary", {})
    expected = {
        "affinity_cpus": AFFINITY_CPUS,
        "invalid_total": len(INVALID_CASES),
        "invalid_accepted": 0,
        "invalid_rejected_value_error": len(INVALID_CASES),
        "invalid_oversubscribed": 0,
        "valid_total": len(VALID_CASES),
        "valid_accepted": len(VALID_CASES),
        "valid_finite": len(VALID_CASES),
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            errors.append(f"{key}: expected {value}, got {summary.get(key)}")
    if summary.get("valid_max_fx_rel_delta", float("inf")) > 1.0e-12:
        errors.append("valid fx drift exceeds 1e-12")
    for result in doc.get("results", []):
        if result["id"] in {case["id"] for case in INVALID_CASES}:
            if result["accepted"] or not result["rejected_value_error"]:
                errors.append(f"{result['id']}: invalid case was not rejected with ValueError")
        else:
            if not result["accepted"] or result["oversubscribed"]:
                errors.append(f"{result['id']}: valid case failed or oversubscribed")
            record = result.get("worker", {}).get("record", {})
            budget = record.get("thread_budget")
            required_budget = {
                "requested",
                "allowed_per_rank",
                "effective",
                "affinity_cpus",
                "ranks",
                "placement",
                "total_allowed_cpus",
            }
            if not isinstance(budget, dict) or not required_budget.issubset(budget):
                errors.append(f"{result['id']}: thread_budget is missing or incomplete")
            else:
                if budget["ranks"] != result["P"]:
                    errors.append(f"{result['id']}: thread_budget rank count mismatch")
                if budget["effective"] != max(record.get("threads", [0])):
                    errors.append(f"{result['id']}: effective thread budget mismatch")
                if budget["effective"] > budget["allowed_per_rank"]:
                    errors.append(f"{result['id']}: effective threads exceed allowed budget")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case-id", default="probe")
    parser.add_argument("--P", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--pin", choices=["numa", "none"], default="none")
    args = parser.parse_args(argv)
    if args.worker:
        return _worker(args)
    if args.check is not None:
        errors = check_audit(args.check)
        print(json.dumps({"ok": not errors, "errors": errors}, sort_keys=True))
        return 0 if not errors else 1
    if args.output is None:
        parser.error("--output is required unless --worker or --check is used")
    doc = run_audit(args.compare_to)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(args.output), "summary": doc["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
