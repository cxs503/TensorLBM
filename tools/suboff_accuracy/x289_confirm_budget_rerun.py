"""X289 - verification-debt re-run of the X119 confirmation-budget planner.

Re-runs the X119 planner (x119_confirm_budget.py) on the current checkout,
recomputes the key budget numbers, diffs the fresh payload against the
committed artifact, traces the solver-source hash drift, and checks the
X37 dimension-completion supplement's source provenance.

Static audit only: 0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours.
Produces docs/suboff_accuracy/X289_confirm_budget_rerun.json (machine-readable).

Usage:
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x289_confirm_budget_rerun.py \
        --repo . --output docs/suboff_accuracy/X289_confirm_budget_rerun.json
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x289_confirm_budget_rerun.py --check
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

X119_TOOL = "tools/suboff_accuracy/x119_confirm_budget.py"
X119_TEST = "tools/suboff_accuracy/x119_test_confirm_budget.py"
X119_JSON = "docs/suboff_accuracy/X119_confirm_budget.json"
SOLVER_SOURCE = "src/tensorlbm/suboff_fast_cpu.py"
# X37 ledger row (blackboard) claims this source path for its dimension-completion
# supplement (L=240 fast P=16 total_h=16.49h seg=66).
X37_CLAIMED_SOURCE = "tools/suboff_accuracy/x37_confirm_budget.py"

# Key numbers frozen by X119's findings (docs/suboff_accuracy/X119_confirm_budget.md).
EXPECTED = {
    "s_per_step": 0.615219,
    "wall_h": 41.0146,
    "low_wall_h": 38.9685,
    "high_wall_h": 43.2043,
    "n_rows": 5,
    "n_eligible": 0,
    "validated_cheapest_is_null": True,
}
REL_TOL = 1e-9


def _load_x119(repo: Path):
    path = repo / X119_TOOL
    if not path.is_file():
        raise FileNotFoundError(f"missing X119 tool: {path}")
    spec = importlib.util.spec_from_file_location("x119_confirm_budget", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rel_diff(a: Any, b: Any) -> float:
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def _field_diff(a: Any, b: Any, path: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append({"path": f"{path}/{k}", "kind": "only_committed", "committed": b[k]})
            elif k not in b:
                out.append({"path": f"{path}/{k}", "kind": "only_fresh", "fresh": a[k]})
            else:
                out.extend(_field_diff(a[k], b[k], f"{path}/{k}"))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path, "kind": "len_diff", "fresh": len(a), "committed": len(b)})
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_field_diff(x, y, f"{path}[{i}]"))
    else:
        if a != b:
            out.append({"path": path, "kind": "val_diff", "fresh": a, "committed": b})
    return out


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_x119_tests(repo: Path) -> dict[str, Any]:
    test_path = repo / X119_TEST
    if not test_path.is_file():
        return {"ran": False, "reason": "test file missing"}
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(repo / "src")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(test_path), "-q"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return {"ran": True, "rc": None, "passed": None, "failed": None, "reason": "timeout"}
    tail = (proc.stdout or "")[-400:]
    passed = failed = None
    m = re.search(r"(\d+) passed", tail)
    if m:
        passed = int(m.group(1))
    m = re.search(r"(\d+) failed", tail)
    if m:
        failed = int(m.group(1))
    # Sanitize: drop wall-clock timing so the audit JSON is deterministic.
    tail = re.sub(r" in [0-9.]+s", "", tail).strip()
    return {"ran": True, "rc": proc.returncode, "passed": passed, "failed": failed, "tail": tail}


def build_audit(repo: Path) -> dict[str, Any]:
    x119 = _load_x119(repo)
    fresh_payload = x119.build_payload(repo.resolve())
    fresh_text = x119._serialize(fresh_payload)

    committed_path = repo / X119_JSON
    committed_text = committed_path.read_text(encoding="utf-8") if committed_path.is_file() else None
    committed_payload = json.loads(committed_text) if committed_text else None

    diffs = _field_diff(fresh_payload, committed_payload) if committed_payload else []

    # Key-number reproduction (row 0 = l240_single_node_six_repeats).
    row0 = fresh_payload["evidence_rows"][0]
    checks: dict[str, Any] = {}
    checks["s_per_step"] = {
        "fresh": row0["s_per_step"],
        "expected": EXPECTED["s_per_step"],
        "rel_diff": _rel_diff(row0["s_per_step"], EXPECTED["s_per_step"]),
        "pass": _rel_diff(row0["s_per_step"], EXPECTED["s_per_step"]) <= REL_TOL,
    }
    checks["wall_h"] = {
        "fresh": row0["budget"]["wall_h"],
        "expected": EXPECTED["wall_h"],
        "rel_diff": _rel_diff(row0["budget"]["wall_h"], EXPECTED["wall_h"]),
        "pass": _rel_diff(row0["budget"]["wall_h"], EXPECTED["wall_h"]) <= REL_TOL,
    }
    # Published envelope values are rounded to 4 dp; use absolute tolerance 5e-5.
    checks["low_wall_h"] = {
        "fresh": row0["budget_envelope"]["low_wall_h"],
        "expected": EXPECTED["low_wall_h"],
        "abs_diff": abs(row0["budget_envelope"]["low_wall_h"] - EXPECTED["low_wall_h"]),
        "pass": abs(row0["budget_envelope"]["low_wall_h"] - EXPECTED["low_wall_h"]) <= 5e-5,
    }
    checks["high_wall_h"] = {
        "fresh": row0["budget_envelope"]["high_wall_h"],
        "expected": EXPECTED["high_wall_h"],
        "abs_diff": abs(row0["budget_envelope"]["high_wall_h"] - EXPECTED["high_wall_h"]),
        "pass": abs(row0["budget_envelope"]["high_wall_h"] - EXPECTED["high_wall_h"]) <= 5e-5,
    }
    eligible = [r["id"] for r in fresh_payload["evidence_rows"] if r.get("coverage", {}).get("eligible")]
    checks["n_rows"] = {
        "fresh": len(fresh_payload["evidence_rows"]),
        "expected": EXPECTED["n_rows"],
        "pass": len(fresh_payload["evidence_rows"]) == EXPECTED["n_rows"],
    }
    checks["n_eligible"] = {
        "fresh": len(eligible),
        "expected": EXPECTED["n_eligible"],
        "pass": len(eligible) == EXPECTED["n_eligible"],
    }
    checks["validated_cheapest_is_null"] = {
        "fresh": fresh_payload.get("validated_cheapest") is None,
        "expected": EXPECTED["validated_cheapest_is_null"],
        "pass": (fresh_payload.get("validated_cheapest") is None)
        == EXPECTED["validated_cheapest_is_null"],
    }

    # Source-hash drift trace.
    solver = repo / SOLVER_SOURCE
    current_hash = _sha256(solver)
    committed_hash = (
        committed_payload["evidence_rows"][0].get("current_source_sha256")
        if committed_payload
        else None
    )
    measured_hash = row0.get("measured_source_sha256")
    drift = {
        "solver_source": SOLVER_SOURCE,
        "measured_source_sha256": measured_hash,
        "committed_current_source_sha256": committed_hash,
        "current_source_sha256": current_hash,
        "drifted_since_commit": committed_hash is not None and current_hash != committed_hash,
        "source_hash_match": row0.get("source_hash_match"),
    }

    # X37 provenance check.
    x37_path = repo / X37_CLAIMED_SOURCE
    x37 = {
        "claimed_source_path": X37_CLAIMED_SOURCE,
        "exists_in_repo": x37_path.is_file(),
        "reproducible_from_repo": x37_path.is_file(),
    }

    # X119 test suite.
    tests = _run_x119_tests(repo)

    all_checks_pass = all(c.get("pass") for c in checks.values())
    return {
        "lane": "X289",
        "kind": "verification_debt_rerun",
        "target": "X119",
        "scope": "static re-run of the X119 confirmation-budget planner on the current checkout",
        "key_number_checks": checks,
        "all_key_numbers_reproduce": all_checks_pass,
        "field_diffs_fresh_vs_committed": diffs,
        "n_field_diffs": len(diffs),
        "source_hash_drift": drift,
        "x37_provenance": x37,
        "x119_tests": tests,
        "eligible_rows": eligible,
        "validated_cheapest": fresh_payload.get("validated_cheapest"),
        "resource": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "status": "PASS" if all_checks_pass else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/suboff_accuracy/X289_confirm_budget_rerun.json")
    )
    parser.add_argument("--check", action="store_true", help="audit without writing")
    args = parser.parse_args(argv)
    audit = build_audit(args.repo.resolve())
    text = json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        committed = args.output
        if committed.is_file() and committed.read_text(encoding="utf-8") == text:
            print("X289 --check PASS")
            return 0
        print("X289 --check FAIL: committed JSON differs from a fresh audit")
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"X289 wrote {args.output}; status={audit['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
