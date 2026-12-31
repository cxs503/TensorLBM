#!/usr/bin/env python3
"""X296: regenerate the X119 confirmation-budget planner artifact on current main.

Verification-debt follow-up to X289 (merged as m37421): the committed X119
artifact (``docs/suboff_accuracy/X119_confirm_budget.json`` / ``.md``) binds the
sha256 of ``src/tensorlbm/suboff_fast_cpu.py``.  After that source moved, the
planner's own fail-closed gate ``x119_confirm_budget.py --check`` fails (rc=1)
on current main.  This tool codifies the rebuild process X289 called for:

  1. reproduce the staleness (``--check`` on the committed artifact -> rc=1);
  2. regenerate the artifact into NEW X296-prefixed files (never touching the
     existing X119 files);
  3. verify the regenerated artifact passes ``--check`` (rc=0);
  4. verify fail-closed is preserved (``validated_cheapest`` null,
     ``n_selection_eligible`` 0, row-0 ``source_hash_match`` false,
     ``status`` NO_VALIDATED_CHEAPEST_PATH) -- i.e. the rebuild does NOT launder
     stale throughput into current-source evidence;
  5. emit a minimal unified patch that updates the existing X119 files, and
     verify it applies cleanly (``git apply --check`` rc=0) for the
     coordinator to decide the merge path.

Static container work: 0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours.
The tool reuses the X119 planner as a subprocess (no reimplementation), so the
regenerated artifact is byte-identical to what the planner itself would write.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

PLANNER = "tools/suboff_accuracy/x119_confirm_budget.py"
COMMITTED_JSON = "docs/suboff_accuracy/X119_confirm_budget.json"
COMMITTED_MD = "docs/suboff_accuracy/X119_confirm_budget.md"
REGEN_JSON = "docs/suboff_accuracy/X296_x119_regen.json"
REGEN_MD = "docs/suboff_accuracy/X296_x119_regen.md"
PATCH = "docs/suboff_accuracy/X296_x119_regen.patch"
EVIDENCE_JSON = "docs/suboff_accuracy/X296_x119_evidence_regen.json"


def _run(repo: Path, planner_args: list[str]) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    proc = subprocess.run(
        [sys.executable, str(repo / PLANNER), *planner_args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def reproduce_staleness(repo: Path) -> dict:
    """Run --check on the committed artifact; expect rc=1 (stale)."""
    rc, out, err = _run(repo, ["--check"])
    return {
        "rc": rc,
        "expected_rc": 1,
        "pass": rc == 1,
        "stdout_tail": out.strip().splitlines()[-1:] if out.strip() else [],
        "stderr_tail": err.strip().splitlines()[-1:] if err.strip() else [],
    }


def regenerate(repo: Path) -> dict:
    """Write-mode build into the NEW X296 files."""
    rc, out, err = _run(
        repo,
        [
            "--output", REGEN_JSON,
            "--markdown", REGEN_MD,
        ],
    )
    return {
        "rc": rc,
        "expected_rc": 0,
        "pass": rc == 0,
        "stdout_tail": out.strip().splitlines()[-1:] if out.strip() else [],
        "stderr_tail": err.strip().splitlines()[-1:] if err.strip() else [],
    }


def verify_regen_check(repo: Path) -> dict:
    """--check against the regenerated X296 files; expect rc=0."""
    rc, out, err = _run(
        repo,
        [
            "--check",
            "--output", REGEN_JSON,
            "--markdown", REGEN_MD,
        ],
    )
    return {
        "rc": rc,
        "expected_rc": 0,
        "pass": rc == 0,
        "stdout_tail": out.strip().splitlines()[-1:] if out.strip() else [],
        "stderr_tail": err.strip().splitlines()[-1:] if err.strip() else [],
    }


def verify_fail_closed(repo: Path) -> dict:
    """The rebuild must NOT promote stale throughput to a selectable row."""
    payload = json.loads((repo / REGEN_JSON).read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    rows = payload.get("evidence_rows", [])
    row0 = rows[0] if rows else {}
    checks = {
        "validated_cheapest_is_null": payload.get("summary", {}).get("validated_cheapest") is None,
        "n_selection_eligible_zero": summary.get("n_selection_eligible") == 0,
        "status_no_validated_cheapest": payload.get("status") == "NO_VALIDATED_CHEAPEST_PATH",
        "row0_source_hash_match_false": row0.get("source_hash_match") is False,
        "row0_measured_sha": row0.get("measured_source_sha256"),
        "row0_current_sha": row0.get("current_source_sha256"),
    }
    checks["pass"] = all(
        [
            checks["validated_cheapest_is_null"],
            checks["n_selection_eligible_zero"],
            checks["status_no_validated_cheapest"],
            checks["row0_source_hash_match_false"],
        ]
    )
    return checks


def _unified_diff(old_text: str, new_text: str, old_path: str, new_path: str) -> str:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{old_path}",
        tofile=f"b/{new_path}",
    )
    return "".join(diff)


def make_patch(repo: Path) -> dict:
    """Diff committed X119 files -> regenerated X296 files; write the patch."""
    chunks = []
    for committed, regen in ((COMMITTED_JSON, REGEN_JSON), (COMMITTED_MD, REGEN_MD)):
        old_text = (repo / committed).read_text(encoding="utf-8")
        new_text = (repo / regen).read_text(encoding="utf-8")
        chunks.append(_unified_diff(old_text, new_text, committed, committed))
    patch_text = "".join(chunks)
    (repo / PATCH).write_text(patch_text, encoding="utf-8")
    return {
        "patch_path": PATCH,
        "patch_bytes": len(patch_text.encode("utf-8")),
        "n_hunks": patch_text.count("@@"),
    }


def verify_patch_applies(repo: Path) -> dict:
    """git apply --check on the emitted patch; expect rc=0."""
    proc = subprocess.run(
        ["git", "apply", "--check", PATCH],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    return {
        "rc": proc.returncode,
        "expected_rc": 0,
        "pass": proc.returncode == 0,
        "stderr_tail": proc.stderr.strip().splitlines()[-3:] if proc.stderr.strip() else [],
    }


def build_evidence(repo: Path) -> dict:
    evidence = {
        "lane": "X296",
        "kind": "verification_debt_followup",
        "target": "X119 (db4fcfd81) / X289 (m37421)",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "reproduce_staleness": reproduce_staleness(repo),
        "regenerate": regenerate(repo),
        "verify_regen_check": verify_regen_check(repo),
        "verify_fail_closed": verify_fail_closed(repo),
        "make_patch": make_patch(repo),
        "verify_patch_applies": verify_patch_applies(repo),
    }
    gates = [
        evidence["reproduce_staleness"]["pass"],
        evidence["regenerate"]["pass"],
        evidence["verify_regen_check"]["pass"],
        evidence["verify_fail_closed"]["pass"],
        evidence["verify_patch_applies"]["pass"],
    ]
    evidence["all_gates_pass"] = all(gates)
    evidence["n_gates_pass"] = sum(1 for g in gates if g)
    evidence["n_gates_total"] = len(gates)
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--output", type=Path, default=None,
        help="evidence JSON path (default docs/suboff_accuracy/X296_x119_evidence_regen.json)",
    )
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    out = args.output or (repo / EVIDENCE_JSON)
    evidence = build_evidence(repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"X296 wrote {out}")
    print(
        f"X296 gates: {evidence['n_gates_pass']}/{evidence['n_gates_total']} pass, "
        f"all_gates_pass={evidence['all_gates_pass']}"
    )
    return 0 if evidence["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
