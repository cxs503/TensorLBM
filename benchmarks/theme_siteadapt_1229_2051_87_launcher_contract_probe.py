"""Synthetic contract probe for the full-node launcher.

The probe runs only tiny local child processes.  It records the environment
seen by each child and the launcher return code so that startup-contract
regressions are reproducible without a distributed job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "tensorlbm.siteadapt.launcher-contract-probe/v1"

NUMACTL_SHIM = """#!/bin/bash
shift 2
exec "$@"
"""

CHILD_SOURCE = """import json
import os
import sys

marker, exit_map = sys.argv[1], json.loads(sys.argv[2])
row = {
    "rank": int(os.environ.get("RANK", "-1")),
    "local_rank": int(os.environ.get("LOCAL_RANK", "-1")),
    "node_rank": int(os.environ.get("NODE_RANK", "-1")),
    "world_size": int(os.environ.get("WORLD_SIZE", "-1")),
    "nnodes": int(os.environ.get("NNODES", "-1")),
    "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
    "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
}
payload = (json.dumps(row, sort_keys=True) + "\\n").encode()
fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
try:
    os.write(fd, payload)
finally:
    os.close(fd)
sys.exit(int(exit_map.get(str(row["local_rank"]), 0)))
"""

FAKE_LAUNCHER_SOURCE = """import pathlib
import sys

pathlib.Path(sys.argv[1]).write_text("called\\n", encoding="utf-8")
"""


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def run_case(
    script: Path,
    name: str,
    launcher_args: list[str],
    exit_by_local_rank: dict[int, int] | None = None,
    use_launcher: bool = False,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Run one synthetic launcher case and return raw observations."""
    script = script.resolve()
    exit_by_local_rank = exit_by_local_rank or {}
    with tempfile.TemporaryDirectory(prefix="launcher_contract_") as tmp:
        root = Path(tmp)
        shim_dir = root / "shim"
        shim_dir.mkdir()
        _write_executable(shim_dir / "numactl", NUMACTL_SHIM)
        child = root / "child.py"
        child.write_text(CHILD_SOURCE, encoding="utf-8")
        marker = root / "children.jsonl"
        registry = root / "registry"
        launcher_marker = root / "launcher.txt"
        fake_launcher = root / "fake_launcher.py"
        fake_launcher.write_text(FAKE_LAUNCHER_SOURCE, encoding="utf-8")

        command = ["bash", str(script), *launcher_args]
        if use_launcher:
            command += ["--launcher", f"{sys.executable} {fake_launcher} {launcher_marker}"]
        command += [
            "--registry",
            str(registry),
            "--",
            sys.executable,
            str(child),
            str(marker),
            json.dumps({str(k): v for k, v in exit_by_local_rank.items()}, sort_keys=True),
        ]

        env = os.environ.copy()
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NNODES"):
            env.pop(key, None)
        env["NODE_RANK"] = "0"
        env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
        completed = subprocess.run(
            command,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        children = _read_json_lines(marker)
        return {
            "name": name,
            "argv": command[2:],
            "returncode": completed.returncode,
            "stdout": completed.stdout[-2000:],
            "stderr": completed.stderr[-2000:],
            "children": children,
            "launcher_called": launcher_marker.exists(),
        }


def _invalid_cases() -> list[tuple[str, list[str]]]:
    cases = []
    for flag, values in (
        ("--nodes", ("0", "-1", "not-an-int", "1.5", "")),
        ("--procs-per-node", ("0", "-1", "not-an-int", "1.5", "")),
        ("--threads", ("-1", "not-an-int", "1.5", "1e2", "")),
    ):
        for value in values:
            cases.append((f"invalid_{flag[2:].replace('-', '_')}_{len(cases)}", [flag, value]))
    return cases


def _evaluate_fixed(case: dict[str, Any]) -> tuple[bool, list[str]]:
    name = case["name"]
    rc = int(case["returncode"])
    children = case["children"]
    failures = []
    if name.startswith("invalid_"):
        if rc != 2:
            failures.append(f"returncode={rc}, expected 2")
        if children:
            failures.append(f"child_count={len(children)}, expected 0")
    elif name == "multinode_without_launcher":
        if rc != 2:
            failures.append(f"returncode={rc}, expected 2")
        if children:
            failures.append(f"child_count={len(children)}, expected 0")
    elif name == "valid_local":
        ranks = sorted(row["local_rank"] for row in children)
        if rc != 0:
            failures.append(f"returncode={rc}, expected 0")
        if ranks != [0, 1]:
            failures.append(f"local_ranks={ranks}, expected [0, 1]")
        if any(row["world_size"] != 2 or row["nnodes"] != 1 for row in children):
            failures.append("child world_size/nnodes mismatch")
        if any(row["omp_num_threads"] != "1" for row in children):
            failures.append("child thread environment mismatch")
    elif name == "single_child_failure":
        if rc != 9:
            failures.append(f"returncode={rc}, expected 9")
        if len(children) != 2:
            failures.append(f"child_count={len(children)}, expected 2")
    elif name == "dual_child_failure":
        if rc != 7:
            failures.append(f"returncode={rc}, expected first failure 7")
        if len(children) != 2:
            failures.append(f"child_count={len(children)}, expected 2")
    elif name == "launcher_mode":
        if rc != 0:
            failures.append(f"returncode={rc}, expected 0")
        if not case["launcher_called"]:
            failures.append("launcher was not called")
        if children:
            failures.append(f"child_count={len(children)}, expected 0")
    else:  # pragma: no cover - defensive for future cases
        failures.append("unknown case")
    return not failures, failures


def run_suite(script: Path, suite: str) -> dict[str, Any]:
    script = script.resolve()
    if suite == "baseline":
        specs = [
            (
                "multinode_without_launcher",
                ["--nodes", "2", "--procs-per-node", "1", "--threads", "1"],
                {},
                False,
            ),
            (
                "dual_child_failure",
                ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
                {0: 7, 1: 9},
                False,
            ),
            ("valid_local", ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"], {}, False),
        ]
    elif suite == "fixed":
        specs = [
            (
                "multinode_without_launcher",
                ["--nodes", "2", "--procs-per-node", "1", "--threads", "1"],
                {},
                False,
            ),
            ("valid_local", ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"], {}, False),
            (
                "single_child_failure",
                ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
                {1: 9},
                False,
            ),
            (
                "dual_child_failure",
                ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
                {0: 7, 1: 9},
                False,
            ),
            (
                "launcher_mode",
                ["--nodes", "2", "--procs-per-node", "2", "--threads", "1"],
                {},
                True,
            ),
        ]
        specs += [(name, args, {}, False) for name, args in _invalid_cases()]
    else:
        raise ValueError("suite must be baseline or fixed")

    rows = []
    for name, args, exits, use_launcher in specs:
        row = run_case(script, name, args, exits, use_launcher=use_launcher)
        if suite == "fixed":
            passed, failures = _evaluate_fixed(row)
            row["passed"] = passed
            row["failures"] = failures
        rows.append(row)

    passed = sum(bool(row.get("passed", False)) for row in rows) if suite == "fixed" else 0
    return {
        "schema": SCHEMA,
        "suite": suite,
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "cases": rows,
        "summary": {
            "total": len(rows),
            "passed": passed,
            "failed": len(rows) - passed if suite == "fixed" else None,
            "contract_passed": passed == len(rows) if suite == "fixed" else False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--suite", choices=("baseline", "fixed"), default="fixed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_suite(args.script, args.suite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["contract_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
