#!/usr/bin/env python3
"""Cumulative strict gate for T08 CPU GEMM regression evidence.

The existing raw-JSON gate rejects duplicate keys and several exact-type
violations, while the independent T08 audit reconstructs the complete
18-row semantic contract.  This tool composes both checks so a report must
satisfy the raw-JSON and semantic contracts before regression comparison.

``--check`` replays a predeclared residual mutation battery against the
committed clean archive.  It records which mutations the preceding strict
gate accepts and verifies that this cumulative gate rejects all of them.
The audit never imports torch and never changes the archive.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
STRICT_PATH = REPO / "tools" / "theme-siteadapt-1230-0824-47_t08_strict_evidence_gate.py"
AUDIT_PATH = REPO / "tools" / "theme_siteadapt_1229_1733_34_t08_audit.py"
DEFAULT_ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"
DEFAULT_OUT_DIR = REPO / "docs" / "theme-siteadapt-1230-1729-21"

TOOL_NAME = "theme_siteadapt_1230_1729_21_t08_cumulative_strict_gate"
TOOL_VERSION = "1.0.0"
RESULT_SCHEMA = "tensorlbm.siteadapt.t08.cumulative_strict.v1"
MUTATION_COUNT = 16
CONTROL_COUNT = 4


class CumulativeGateError(ValueError):
    """Raised when an input cannot be evaluated safely."""


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CumulativeGateError(f"cannot load required gate: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRICT = _load_module("t08_raw_strict_for_cumulative_gate", STRICT_PATH)
AUDIT = _load_module("t08_semantic_audit_for_cumulative_gate", AUDIT_PATH)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path.resolve())


def _is_finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _thresholds(max_ratio: float, min_delta_ns: int, require_disjoint: bool) -> dict[str, object]:
    if not _is_finite_number(max_ratio) or max_ratio <= 1.0:
        raise ValueError("max_ratio must be a finite number greater than 1")
    if type(min_delta_ns) is not int or min_delta_ns < 0:
        raise ValueError("min_delta_ns must be a non-negative integer")
    if type(require_disjoint) is not bool:
        raise ValueError("require_disjoint must be boolean")
    return {
        "max_ratio": float(max_ratio),
        "min_delta_ns": min_delta_ns,
        "require_disjoint": require_disjoint,
    }


def validate_report_cumulative(report: object) -> list[str]:
    """Return raw-JSON/type problems plus full semantic-contract problems."""

    problems = list(STRICT.validate_report_strict(report))
    try:
        AUDIT.validate_contract(report)
    except AUDIT.AuditError as exc:
        problems.append(f"semantic contract: {exc}")
    except Exception as exc:  # malformed input must fail closed, not crash
        problems.append(f"semantic validator raised {exc.__class__.__name__}")
    return problems


def _invalid_result(
    baseline_problems: list[str],
    candidate_problems: list[str],
    thresholds: dict[str, object],
) -> dict[str, Any]:
    return {
        "gate_schema_version": STRICT.LEGACY.GATE_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": thresholds,
        "baseline": None,
        "candidate": None,
        "validation": {
            "baseline_problems": baseline_problems,
            "candidate_problems": candidate_problems,
        },
        "comparability": {"comparable": False, "reasons": []},
        "rows": [],
        "notes": [],
        "summary": {
            "status": STRICT.LEGACY.STATUS_INVALID,
            "row_count": 0,
            "compared_count": 0,
            "skipped_count": 0,
            "regressed_count": 0,
            "improved_count": 0,
            "stable_count": 0,
            "max_ratio": None,
            "min_ratio": None,
            "median_ratio": None,
        },
    }


def evaluate_cumulative(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_ratio: float = STRICT.LEGACY.DEFAULT_MAX_RATIO,
    min_delta_ns: int = STRICT.LEGACY.DEFAULT_MIN_DELTA_NS,
    require_disjoint: bool = True,
    baseline_source: str | None = None,
    candidate_source: str | None = None,
) -> dict[str, Any]:
    """Evaluate only after both reports pass the cumulative contract."""

    thresholds = _thresholds(max_ratio, min_delta_ns, require_disjoint)
    baseline_problems = validate_report_cumulative(baseline)
    candidate_problems = validate_report_cumulative(candidate)
    if baseline_problems or candidate_problems:
        return _invalid_result(baseline_problems, candidate_problems, thresholds)
    result = STRICT.evaluate_strict(
        baseline,
        candidate,
        max_ratio=max_ratio,
        min_delta_ns=min_delta_ns,
        require_disjoint=require_disjoint,
        baseline_source=baseline_source,
        candidate_source=candidate_source,
    )
    result["tool"] = TOOL_NAME
    result["tool_version"] = TOOL_VERSION
    result["semantic_contract"] = "t08_micro_independent_audit.v1"
    return result


def _first_available(report: dict[str, Any], precision: str | None = None) -> dict[str, Any]:
    for row in report["rows"]:
        if row["available"] and (precision is None or row["precision"] == precision):
            return row
    raise ValueError("mutation requires an available row")


def _swap_rows(report: dict[str, Any], left: int, right: int) -> None:
    report["rows"][left], report["rows"][right] = report["rows"][right], report["rows"][left]
    report["control_table"][left], report["control_table"][right] = (
        report["control_table"][right],
        report["control_table"][left],
    )


def _rotate_first_group_order(report: dict[str, Any]) -> None:
    rows = report["rows"][:3]
    rotated = rows[0]["route_order"][1:] + rows[0]["route_order"][:1]
    for row in rows:
        row["route_order"] = list(rotated)
        row["order_index"] = rotated.index(row["route"])


def _mutations() -> list[dict[str, object]]:
    return [
        {
            "id": "missing_small_k_sve",
            "description": "remove required kernels.small_k.sve",
            "mutate": lambda report: report["kernels"]["small_k"].pop("sve"),
        },
        {
            "id": "extra_small_k_flag",
            "description": "add undeclared kernels.small_k.bogus",
            "mutate": lambda report: report["kernels"]["small_k"].__setitem__("bogus", True),
        },
        {
            "id": "missing_sme_f64_enabled",
            "description": "remove required kernels.sme_f64.enabled",
            "mutate": lambda report: report["kernels"]["sme_f64"].pop("enabled"),
        },
        {
            "id": "missing_sme_f64_available",
            "description": "remove required kernels.sme_f64.available",
            "mutate": lambda report: report["kernels"]["sme_f64"].pop("available"),
        },
        {
            "id": "extra_sme_f64_flag",
            "description": "add undeclared kernels.sme_f64.bogus",
            "mutate": lambda report: report["kernels"]["sme_f64"].__setitem__("bogus", False),
        },
        {
            "id": "extra_kernel",
            "description": "add undeclared kernels.bogus",
            "mutate": lambda report: report["kernels"].__setitem__("bogus", {"available": True}),
        },
        {
            "id": "invalid_machine_class",
            "description": "replace machine_class with an unsupported value",
            "mutate": lambda report: report["environment"].__setitem__("machine_class", "quantum"),
        },
        {
            "id": "fp64_dtype_mismatch",
            "description": "label an FP64 route output as float32",
            "mutate": lambda report: report["rows"][0].__setitem__("output_dtype", "float32"),
        },
        {
            "id": "bf16_dtype_mismatch",
            "description": "label the torch BF16 route output as float32",
            "mutate": lambda report: report["rows"][9].__setitem__("output_dtype", "float32"),
        },
        {
            "id": "fp64_tolerance_mismatch",
            "description": "relax the FP64 tolerance without changing the error",
            "mutate": lambda report: report["rows"][0].__setitem__(
                "tolerance", report["rows"][0]["tolerance"] * 2.0
            ),
        },
        {
            "id": "bf16_tolerance_mismatch",
            "description": "relax the BF16 tolerance without changing the error",
            "mutate": lambda report: report["rows"][9].__setitem__(
                "tolerance", report["rows"][9]["tolerance"] * 2.0
            ),
        },
        {
            "id": "small_k_availability_conflict",
            "description": "mark small_k unavailable while an available row uses it",
            "mutate": lambda report: report["kernels"]["small_k"].__setitem__("available", False),
        },
        {
            "id": "order_index_cycle",
            "description": "add one full route_order cycle to order_index",
            "mutate": lambda report: report["rows"][0].__setitem__(
                "order_index",
                report["rows"][0]["order_index"] + len(report["rows"][0]["route_order"]),
            ),
        },
        {
            "id": "route_order_rotation",
            "description": "rotate the first group route_order and repair order_index",
            "mutate": _rotate_first_group_order,
        },
        {
            "id": "swap_same_group_rows",
            "description": "swap two rows and controls inside one route group",
            "mutate": lambda report: _swap_rows(report, 0, 1),
        },
        {
            "id": "swap_cross_group_rows",
            "description": "swap two rows and controls across route groups",
            "mutate": lambda report: _swap_rows(report, 0, 3),
        },
    ]


def _legal_controls() -> list[dict[str, object]]:
    return [
        {
            "id": "null_git_sha",
            "description": "schema-permitted absent git identity",
            "mutate": lambda report: report.__setitem__("git_sha", None),
        },
        {
            "id": "alternate_timestamp",
            "description": "another non-empty creation timestamp",
            "mutate": lambda report: report.__setitem__(
                "created_utc", "2026-12-30T00:00:00+00:00"
            ),
        },
        {
            "id": "alternate_seed",
            "description": "another valid integer seed",
            "mutate": lambda report: report["config"].__setitem__("seed", 1),
        },
        {
            "id": "alternate_machine_class",
            "description": "another schema-supported machine class",
            "mutate": lambda report: report["environment"].__setitem__("machine_class", "x86-64"),
        },
    ]


def _outcome(report: dict[str, Any], *, cumulative: bool) -> dict[str, Any]:
    if cumulative:
        problems = validate_report_cumulative(report)
        evaluator = evaluate_cumulative
    else:
        problems = STRICT.validate_report_strict(report)
        evaluator = STRICT.evaluate_strict
    if problems:
        return {"status": "REJECT", "problems": problems}
    try:
        result = evaluator(report, report)
    except Exception as exc:
        return {"status": "ERROR", "error": exc.__class__.__name__}
    status = result["summary"]["status"]
    return {
        "status": "ACCEPT" if status == STRICT.LEGACY.STATUS_PASS else "NON_PASS",
        "gate_status": status,
    }


def _dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_check(archive: Path = DEFAULT_ARCHIVE, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    clean = STRICT.load_report_strict(archive)
    canonical = _outcome(clean, cumulative=True)
    mutation_rows: list[dict[str, Any]] = []
    for spec in _mutations():
        broken = copy.deepcopy(clean)
        mutator: Callable[[dict[str, Any]], object] = spec["mutate"]  # type: ignore[assignment]
        mutator(broken)
        mutation_rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "preceding_strict": _outcome(broken, cumulative=False),
                "cumulative": _outcome(broken, cumulative=True),
            }
        )

    control_rows: list[dict[str, Any]] = []
    for spec in _legal_controls():
        control = copy.deepcopy(clean)
        mutator: Callable[[dict[str, Any]], object] = spec["mutate"]  # type: ignore[assignment]
        mutator(control)
        control_rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "cumulative": _outcome(control, cumulative=True),
            }
        )

    strict_false_accepts = sum(
        row["preceding_strict"]["status"] == "ACCEPT" for row in mutation_rows
    )
    cumulative_rejects = sum(row["cumulative"]["status"] == "REJECT" for row in mutation_rows)
    legal_accepts = sum(row["cumulative"]["status"] == "ACCEPT" for row in control_rows)
    overall = (
        canonical["status"] == "ACCEPT"
        and strict_false_accepts == MUTATION_COUNT
        and cumulative_rejects == MUTATION_COUNT
        and legal_accepts == CONTROL_COUNT
    )
    sources = {
        "archive": {"path": _display_path(archive), "sha256": _sha256_file(archive)},
        "preceding_strict_gate": {
            "path": _display_path(STRICT_PATH),
            "sha256": _sha256_file(STRICT_PATH),
        },
        "semantic_audit": {"path": _display_path(AUDIT_PATH), "sha256": _sha256_file(AUDIT_PATH)},
        "cumulative_gate": {
            "path": _display_path(Path(__file__)),
            "sha256": _sha256_file(Path(__file__)),
        },
    }
    result = {
        "schema_version": RESULT_SCHEMA,
        "kind": "t08_cumulative_strict_residual_audit",
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "canonical": canonical,
        "mutation_summary": {
            "total": len(mutation_rows),
            "preceding_strict_false_accepts": strict_false_accepts,
            "cumulative_rejects": cumulative_rejects,
        },
        "mutations": mutation_rows,
        "control_summary": {"total": len(control_rows), "cumulative_accepts": legal_accepts},
        "controls": control_rows,
        "independence_limitations": [
            "same-process mutation audit; no independent model review yet",
            "no remote throughput or physical SUBOFF run performed",
        ],
        "checks_not_run": ["remote hardware throughput", "physical SUBOFF validation"],
        "overstated_claims": ["no engineering performance or physical accuracy claim is made"],
        "overall": "PASS" if overall else "FAIL",
    }
    verdict = {
        "schema_version": RESULT_SCHEMA,
        "kind": "t08_cumulative_strict_verdict",
        "status": result["overall"],
        "mutation_total": len(mutation_rows),
        "preceding_strict_false_accepts": strict_false_accepts,
        "cumulative_rejects": cumulative_rejects,
        "control_total": len(control_rows),
        "cumulative_control_accepts": legal_accepts,
        "canonical_status": canonical["status"],
        "sources": sources,
        "disposition": "pending independent review",
    }
    _dump_json(out_dir / "theme_siteadapt_1230_1729_21_results.json", result)
    _dump_json(out_dir / "theme_siteadapt_1230_1729_21_verdict.json", verdict)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run the residual mutation audit")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    compare_requested = args.baseline is not None or args.candidate is not None or args.out is not None
    if args.check and compare_requested:
        parser.error("--check cannot be combined with comparison outputs")
    if compare_requested and (args.baseline is None or args.candidate is None or args.out is None):
        parser.error("comparison mode requires --baseline, --candidate, and --out")

    if compare_requested:
        baseline = STRICT.load_report_strict(args.baseline)
        candidate = STRICT.load_report_strict(args.candidate)
        result = evaluate_cumulative(
            baseline,
            candidate,
            baseline_source=_display_path(args.baseline),
            candidate_source=_display_path(args.candidate),
        )
        _dump_json(args.out, result)
        print(
            json.dumps(
                {"status": result["summary"]["status"], "out": _display_path(args.out)},
                ensure_ascii=False,
            )
        )
        return 0 if result["summary"]["status"] == STRICT.LEGACY.STATUS_PASS else 1

    result = run_check(args.archive, args.out_dir)
    print(
        json.dumps(
            {
                "overall": result["overall"],
                "preceding_strict_false_accepts": result["mutation_summary"][
                    "preceding_strict_false_accepts"
                ],
                "cumulative_rejects": result["mutation_summary"]["cumulative_rejects"],
                "control_accepts": result["control_summary"]["cumulative_accepts"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
