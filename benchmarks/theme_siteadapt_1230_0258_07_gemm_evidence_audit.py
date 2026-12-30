"""Adversarial mutation audit for the GEMM backend equivalence evidence gate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.theme_siteadapt_1230_0003_31_gemm_backend_consistency import (
    SCHEMA_VERSION,
    SOURCE_FILES,
    EvidenceError,
    run_case,
    verify_evidence,
)

AUDIT_SCHEMA = "theme-siteadapt-gemm-evidence-audit/1"
AUDIT_SOURCE = "benchmarks/theme_siteadapt_1230_0258_07_gemm_evidence_audit.py"

_MUTATIONS: list[dict[str, Any]] = [
    {
        "name": "cd_history_perturbed",
        "path": ["backends", "torch", "paths", "split", "cd", 0],
        "value": "__scale_1p01__",
    },
    {
        "name": "energy_history_perturbed",
        "path": ["backends", "torch", "paths", "split", "kinetic_energy", 0],
        "value": "__scale_1p01__",
    },
    {
        "name": "cross_backend_cd_history_perturbed",
        "path": ["backends", "smallk", "paths", "split", "cd", 0],
        "value": "__scale_1p01__",
    },
    {
        "name": "smallk_probe_shape_changed",
        "path": ["smallk_probe", "calls", 0, "shape"],
        "value": [999, 999, 999],
    },
    {
        "name": "metric_definition_changed",
        "path": ["metric_definitions", "cd"],
        "value": "arbitrary definition",
    },
    {
        "name": "extra_source_key",
        "path": ["source_sha256", "extra.py"],
        "value": "0" * 64,
    },
    {
        "name": "argmax_step_changed",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "cd", "argmax_rel_step_1based"],
        "value": "__other_valid_step__",
    },
    {
        "name": "history_max_abs_changed",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "cd", "max_abs"],
        "value": 1.0e100,
    },
    {
        "name": "cross_backend_hash_changed_with_zero_metric",
        "path": ["backends", "smallk", "paths", "split", "final_state_sha256"],
        "value": "__different_valid_hash__",
    },
    {
        "name": "equal_hash_with_nonzero_final_metric",
        "path": ["backends", "torch", "paths", "split", "final_state_sha256"],
        "value": "__eager_hash__",
    },
    {
        "name": "extra_backend_contract_key",
        "path": ["backend_contract", "extra"],
        "value": True,
    },
    {
        "name": "extra_smallk_probe_call_key",
        "path": ["smallk_probe", "calls", 0, "extra"],
        "value": True,
    },
    {
        "name": "extra_path_key",
        "path": ["backends", "torch", "paths", "split", "extra"],
        "value": True,
    },
    {
        "name": "extra_comparison_key",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "extra"],
        "value": True,
    },
    {
        "name": "nan_history",
        "path": ["backends", "torch", "paths", "split", "cd", 0],
        "value": float("nan"),
    },
    {
        "name": "zero_cd",
        "path": ["backends", "torch", "paths", "split", "cd", 0],
        "value": 0.0,
    },
    {
        "name": "negative_energy",
        "path": ["backends", "torch", "paths", "split", "kinetic_energy", 0],
        "value": -1.0,
    },
    {
        "name": "bad_final_state_hash",
        "path": ["backends", "torch", "paths", "split", "final_state_sha256"],
        "value": "bad",
    },
    {
        "name": "metric_over_threshold",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "cd", "max_rel"],
        "value": 1.0e-9,
    },
    {
        "name": "metric_check_false",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "checks", "cd"],
        "value": False,
    },
    {
        "name": "cross_pass_false",
        "path": ["comparisons_cross_backend", "split", "pass"],
        "value": False,
    },
    {
        "name": "smallk_unavailable",
        "path": ["smallk_probe", "available"],
        "value": False,
    },
    {
        "name": "smallk_dispatch_fallback",
        "path": ["backends", "smallk", "smallk_dispatch", "fallback"],
        "value": 1,
    },
    {
        "name": "source_hash_mismatch",
        "path": ["source_sha256", "src/tensorlbm/gemm_step.py"],
        "value": "0" * 64,
    },
    {
        "name": "short_history",
        "path": ["backends", "torch", "paths", "split", "cd"],
        "value": "__pop_list__",
    },
    {
        "name": "nonfinite_metric",
        "path": ["comparisons_cross_backend", "split", "final_state", "max_abs"],
        "value": float("inf"),
    },
    {
        "name": "invalid_argmax",
        "path": ["backends", "torch", "comparisons_vs_eager", "split", "cd", "argmax_rel_step_1based"],
        "value": "__steps_plus_one__",
    },
    {
        "name": "missing_backend",
        "path": ["backends", "smallk"],
        "value": "__delete__",
    },
    {
        "name": "threshold_changed",
        "path": ["threshold_max_rel"],
        "value": 1.0e-6,
    },
    {
        "name": "schema_version_changed",
        "path": ["schema_version"],
        "value": SCHEMA_VERSION + 1,
    },
    {
        "name": "physical_validation_claimed",
        "path": ["physical_validation"],
        "value": True,
    },
    {
        "name": "requested_backend_mismatch",
        "path": ["backends", "torch", "requested_backend"],
        "value": "smallk",
    },
    {
        "name": "resolved_backend_mismatch",
        "path": ["backends", "smallk", "resolved_backend"],
        "value": "torch",
    },
    {
        "name": "zero_threads",
        "path": ["threads"],
        "value": 0,
    },
]


def _source_hashes() -> dict[str, str]:
    relatives = list(dict.fromkeys([*SOURCE_FILES, AUDIT_SOURCE]))
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in relatives
    }


def _resolve_value(data: dict, value: Any) -> Any:
    if value == "__scale_1p01__":
        return "__scale_1p01__"
    if value == "__other_valid_step__":
        row = data["backends"]["torch"]["comparisons_vs_eager"]["split"]["cd"]
        current = row["argmax_rel_step_1based"]
        return 1 if current != 1 else 2
    if value == "__different_valid_hash__":
        return "f" * 64
    if value == "__eager_hash__":
        return data["backends"]["torch"]["paths"]["eager"]["final_state_sha256"]
    if value == "__steps_plus_one__":
        return data["case"]["steps"] + 1
    if value == "__pop_list__":
        return "__pop_list__"
    return value


def _apply_mutation(data: dict, mutation: dict[str, Any]) -> None:
    path = mutation["path"]
    value = _resolve_value(data, mutation["value"])
    cursor: Any = data
    for key in path[:-1]:
        cursor = cursor[key]
    if value == "__delete__":
        del cursor[path[-1]]
    elif value == "__pop_list__":
        target: Any = data
        for key in path:
            target = target[key]
        target.pop()
    elif value == "__scale_1p01__":
        cursor[path[-1]] *= 1.01
    else:
        cursor[path[-1]] = value


def run_audit(*, threads: int = 1) -> dict:
    """Run the frozen case and apply every predeclared evidence mutation."""
    evidence = run_case(threads=threads)
    try:
        verify_evidence(evidence)
    except EvidenceError as exc:
        valid_accepted = False
        valid_error = str(exc)
    else:
        valid_accepted = True
        valid_error = None

    rows = []
    for mutation in _MUTATIONS:
        corrupted = copy.deepcopy(evidence)
        _apply_mutation(corrupted, mutation)
        try:
            verify_evidence(corrupted)
        except EvidenceError as exc:
            accepted = False
            error = str(exc)
        else:
            accepted = True
            error = None
        rows.append({"name": mutation["name"], "accepted": accepted, "error": error})

    accepted = [row["name"] for row in rows if row["accepted"]]
    return {
        "schema_version": 1,
        "audit_schema": AUDIT_SCHEMA,
        "case": copy.deepcopy(evidence["case"]),
        "threads": threads,
        "valid_evidence_accepted": valid_accepted,
        "valid_evidence_error": valid_error,
        "mutation_count": len(rows),
        "mutations": rows,
        "accepted_mutations": accepted,
        "rejected_mutation_count": len(rows) - len(accepted),
        "all_mutations_rejected": not accepted,
        "source_sha256": _source_hashes(),
    }


def verify_audit(data: object) -> dict:
    """Validate an audit artifact against the current implementation."""
    if not isinstance(data, dict):
        raise EvidenceError("audit root must be an object")
    if data.get("schema_version") != 1 or data.get("audit_schema") != AUDIT_SCHEMA:
        raise EvidenceError("audit schema is unsupported")
    if data.get("valid_evidence_accepted") is not True:
        raise EvidenceError("valid evidence was not accepted")
    if data.get("valid_evidence_error") is not None:
        raise EvidenceError("valid evidence error must be null")
    rows = data.get("mutations")
    if not isinstance(rows, list) or len(rows) != len(_MUTATIONS):
        raise EvidenceError("audit mutation list is incomplete")
    expected_names = [row["name"] for row in _MUTATIONS]
    if [row.get("name") for row in rows if isinstance(row, dict)] != expected_names:
        raise EvidenceError("audit mutation names or order do not match the contract")
    if any(not isinstance(row, dict) or row.get("accepted") is not False for row in rows):
        raise EvidenceError("one or more evidence mutations were accepted")
    if any(not isinstance(row.get("error"), str) or not row["error"] for row in rows):
        raise EvidenceError("every rejected mutation must include an error")
    if data.get("mutation_count") != len(_MUTATIONS):
        raise EvidenceError("mutation_count is inconsistent")
    if data.get("accepted_mutations") != []:
        raise EvidenceError("accepted_mutations must be empty")
    if data.get("rejected_mutation_count") != len(_MUTATIONS):
        raise EvidenceError("rejected_mutation_count is inconsistent")
    if data.get("all_mutations_rejected") is not True:
        raise EvidenceError("all_mutations_rejected must be true")
    sources = data.get("source_sha256")
    expected = _source_hashes()
    if not isinstance(sources, dict) or set(sources) != set(expected):
        raise EvidenceError("audit source hash keys do not match the contract")
    for relative, digest in expected.items():
        if sources.get(relative) != digest:
            raise EvidenceError(f"audit source hash mismatch for {relative}")
    return {
        "check": "PASS",
        "audit_schema": AUDIT_SCHEMA,
        "mutation_count": len(_MUTATIONS),
        "rejected_mutation_count": len(_MUTATIONS),
        "source_files": len(expected),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write a newly generated audit artifact")
    parser.add_argument("--check", type=Path, help="verify an existing audit artifact")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            data = json.loads(args.check.read_text(encoding="utf-8"))
            summary = verify_audit(data)
        except (OSError, json.JSONDecodeError, EvidenceError) as exc:
            print(json.dumps({"check": "FAIL", "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.out is None:
        parser.error("--out is required unless --check is used")
    result = run_audit(threads=args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "valid_evidence_accepted": result["valid_evidence_accepted"],
                "accepted_mutations": result["accepted_mutations"],
                "rejected_mutation_count": result["rejected_mutation_count"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
