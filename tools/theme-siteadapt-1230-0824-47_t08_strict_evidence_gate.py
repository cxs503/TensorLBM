#!/usr/bin/env python3
"""Strict raw-JSON evidence gate for the T08 CPU GEMM regression report.

The legacy T08 gate validates numeric self-consistency, but its JSON loader
accepts duplicate object keys and a few summary/control fields are compared by
value equality rather than exact JSON type.  This wrapper keeps the legacy
numerical semantics while failing closed on ambiguous or type-coerced input.

``--check`` replays a predeclared mutation battery against the committed clean
archive and writes machine-readable results plus a verdict.  It never changes
the archive and never imports torch.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
LEGACY_PATH = REPO / "tools" / "theme_siteadapt_1229_1902_15_t08_regression_gate.py"
DEFAULT_ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"
DEFAULT_OUT_DIR = REPO / "docs" / "theme-siteadapt-1230-0824-47"

TOOL_NAME = "theme-siteadapt-1230-0824-47_t08_strict_evidence_gate"
TOOL_VERSION = "1.0.0"
RESULT_SCHEMA = "tensorlbm.siteadapt.t08.strict_evidence.v1"
MAX_INPUT_BYTES = 8 * 1024 * 1024
MUTATION_COUNT = 16
CONTROL_COUNT = 4


class StrictReportError(ValueError):
    """Raised when raw JSON is ambiguous, non-finite, oversized, or invalid."""


def _load_legacy() -> Any:
    spec = importlib.util.spec_from_file_location("t08_legacy_gate_for_strict_wrapper", LEGACY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the legacy T08 gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEGACY = _load_legacy()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path.resolve())


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictReportError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(constant: str) -> Any:
    raise StrictReportError(f"non-finite JSON constant {constant!r} is not allowed")


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise StrictReportError(f"non-finite JSON number {text!r} is not allowed")
    return value


def load_report_strict(path: str | Path, *, max_bytes: int = MAX_INPUT_BYTES) -> dict[str, Any]:
    """Load one report, rejecting duplicate keys at every object depth."""

    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise StrictReportError(f"cannot read report: {exc.__class__.__name__}") from exc
    if len(raw) > max_bytes:
        raise StrictReportError(
            f"report is {len(raw)} bytes, exceeding max_bytes={max_bytes}"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StrictReportError("report is not valid UTF-8") from exc
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except StrictReportError:
        raise
    except (ValueError, RecursionError) as exc:
        raise StrictReportError(f"cannot decode report: {exc.__class__.__name__}") from exc
    if type(data) is not dict:
        raise StrictReportError("report must be a JSON object")
    return data


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def validate_report_strict(report: object) -> list[str]:
    """Return all legacy problems plus exact-type problems it misses."""

    if type(report) is not dict:
        return ["report must be a JSON object"]
    try:
        problems = list(LEGACY.validate_report(report))
    except Exception as exc:  # malformed types must fail closed, not crash
        return [f"legacy validator raised {exc.__class__.__name__}"]
    if problems:
        return problems

    exact: list[str] = []
    summary = report["summary"]
    for field in ("row_count", "available_count", "unavailable_count"):
        if not _is_int(summary[field]):
            exact.append(f"summary.{field} must be an exact JSON integer")

    for index, control in enumerate(report["control_table"]):
        path = f"control_table[{index}]"
        if type(control["precision"]) is not str:
            exact.append(f"{path}.precision must be a string")
        shape = control["shape"]
        if (
            type(shape) is not list
            or len(shape) != 3
            or any(not _is_int(size) or size < 1 for size in shape)
        ):
            exact.append(f"{path}.shape must contain three exact JSON integers")
        if type(control["route"]) is not str:
            exact.append(f"{path}.route must be a string")
        if type(control["available"]) is not bool:
            exact.append(f"{path}.available must be a JSON boolean")
        for field in ("latency_ratio_vs_control", "speedup_vs_control"):
            value = control[field]
            if value is not None and not _is_finite_number(value):
                exact.append(f"{path}.{field} must be null or a finite JSON number")

    return problems + exact


def _thresholds(max_ratio: float, min_delta_ns: int, require_disjoint: bool) -> dict[str, Any]:
    if not _is_finite_number(max_ratio) or max_ratio <= 1.0:
        raise ValueError("max_ratio must be a finite number greater than 1")
    if not _is_int(min_delta_ns) or min_delta_ns < 0:
        raise ValueError("min_delta_ns must be a non-negative integer")
    if type(require_disjoint) is not bool:
        raise ValueError("require_disjoint must be boolean")
    return {
        "max_ratio": float(max_ratio),
        "min_delta_ns": min_delta_ns,
        "require_disjoint": require_disjoint,
    }


def _invalid_result(
    baseline_problems: list[str],
    candidate_problems: list[str],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    return {
        "gate_schema_version": LEGACY.GATE_SCHEMA_VERSION,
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
            "status": LEGACY.STATUS_INVALID,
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


def evaluate_strict(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_ratio: float = LEGACY.DEFAULT_MAX_RATIO,
    min_delta_ns: int = LEGACY.DEFAULT_MIN_DELTA_NS,
    require_disjoint: bool = True,
    baseline_source: str | None = None,
    candidate_source: str | None = None,
) -> dict[str, Any]:
    """Evaluate only after both reports pass the strict raw-data contract."""

    thresholds = _thresholds(max_ratio, min_delta_ns, require_disjoint)
    baseline_problems = validate_report_strict(baseline)
    candidate_problems = validate_report_strict(candidate)
    if baseline_problems or candidate_problems:
        return _invalid_result(baseline_problems, candidate_problems, thresholds)
    return LEGACY.evaluate(
        baseline,
        candidate,
        max_ratio=max_ratio,
        min_delta_ns=min_delta_ns,
        require_disjoint=require_disjoint,
        baseline_source=baseline_source,
        candidate_source=candidate_source,
    )


def _dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _legacy_outcome(raw_text: str, directory: Path) -> dict[str, Any]:
    path = directory / "legacy_input.json"
    path.write_text(raw_text, encoding="utf-8")
    try:
        report = LEGACY.load_report(path)
        problems = LEGACY.validate_report(report)
        if problems:
            return {"status": "REJECT", "problems": problems}
        result = LEGACY.evaluate(report, report)
        status = result["summary"]["status"]
        return {
            "status": "ACCEPT" if status == LEGACY.STATUS_PASS else "NON_PASS",
            "gate_status": status,
        }
    except Exception as exc:
        return {"status": "ERROR", "error": exc.__class__.__name__}


def _strict_outcome(raw_text: str, directory: Path) -> dict[str, Any]:
    path = directory / "strict_input.json"
    path.write_text(raw_text, encoding="utf-8")
    try:
        report = load_report_strict(path)
        problems = validate_report_strict(report)
        if problems:
            return {"status": "REJECT", "problems": problems}
        result = evaluate_strict(report, report)
        status = result["summary"]["status"]
        return {
            "status": "ACCEPT" if status == LEGACY.STATUS_PASS else "NON_PASS",
            "gate_status": status,
        }
    except StrictReportError as exc:
        return {"status": "REJECT", "problems": [str(exc)]}
    except Exception as exc:
        return {"status": "ERROR", "error": exc.__class__.__name__}


def _json_text(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _duplicate_top(clean_text: str, key: str, invalid_json: str) -> str:
    if not clean_text.startswith("{"):
        raise ValueError("clean report must start with an object")
    return "{" + json.dumps(key) + ":" + invalid_json + "," + clean_text[1:]


def _mutation_payloads(clean: dict[str, Any], clean_text: str) -> list[dict[str, str]]:
    """Return the predeclared 16 raw-JSON mutations.

    The first eleven create duplicate keys whose last value is the valid clean
    value.  The remaining five preserve all numeric relationships but change
    exact JSON types in fields the legacy validator compares by equality.
    """

    mutations: list[dict[str, str]] = [
        {
            "id": "dup_top_schema_version",
            "class": "duplicate_key",
            "raw": _duplicate_top(
                clean_text, "schema_version", json.dumps("invalid.schema")
            ),
        },
        {
            "id": "dup_top_kind",
            "class": "duplicate_key",
            "raw": _duplicate_top(clean_text, "kind", json.dumps("invalid.kind")),
        },
        {
            "id": "dup_top_summary",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"summary": {', '"summary": {"row_count": -1}, "summary": {', 1
            ),
        },
        {
            "id": "dup_top_config",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"config": {', '"config": {"threads": 0}, "config": {', 1
            ),
        },
        {
            "id": "dup_top_rows",
            "class": "duplicate_key",
            "raw": clean_text.replace('"rows": [', '"rows": [], "rows": [', 1),
        },
        {
            "id": "dup_top_control_table",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"control_table": [', '"control_table": [], "control_table": [', 1
            ),
        },
        {
            "id": "dup_nested_summary_row_count",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"row_count": ' + str(clean["summary"]["row_count"]),
                '"row_count": -1, "row_count": ' + str(clean["summary"]["row_count"]),
                1,
            ),
        },
        {
            "id": "dup_nested_config_threads",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"threads": ' + str(clean["config"]["threads"]),
                '"threads": 0, "threads": ' + str(clean["config"]["threads"]),
                1,
            ),
        },
        {
            "id": "dup_nested_row_available",
            "class": "duplicate_key",
            "raw": clean_text.replace(
                '"available": true', '"available": false, "available": true', 1
            ),
        },
    ]

    control_marker = '"control_table": ['
    if control_marker not in clean_text:
        raise ValueError("clean report has no control_table marker")
    before, after = clean_text.split(control_marker, 1)
    mutations.append(
        {
            "id": "dup_nested_control_available",
            "class": "duplicate_key",
            "raw": before
            + control_marker
            + after.replace(
                '"available": true', '"available": false, "available": true', 1
            ),
        }
    )
    ratio_field = "latency_ratio_vs_control"
    ratio_literal = json.dumps(clean["control_table"][0][ratio_field])
    ratio_needle = f'"{ratio_field}": {ratio_literal}'
    if ratio_needle not in after:
        raise ValueError("clean report has no control latency ratio marker")
    mutations.append(
        {
            "id": "dup_nested_control_ratio",
            "class": "duplicate_key",
            "raw": before
            + control_marker
            + after.replace(
                ratio_needle,
                f'"{ratio_field}": 999, {ratio_needle}',
                1,
            ),
        }
    )

    type_mutations = [
        ("summary_row_count_float", "summary_count_float"),
        ("summary_available_count_float", "summary_count_float"),
        ("summary_unavailable_count_float", "summary_count_float"),
        ("control_shape_float", "control_shape_float"),
        ("control_available_int", "control_available_int"),
    ]
    for mutation_id, kind in type_mutations:
        report = copy.deepcopy(clean)
        if kind == "summary_count_float":
            field = mutation_id.removeprefix("summary_").removesuffix("_float")
            report["summary"][field] = float(report["summary"][field])
        elif kind == "control_shape_float":
            report["control_table"][0]["shape"] = [
                float(value) for value in report["control_table"][0]["shape"]
            ]
        elif kind == "control_available_int":
            report["control_table"][0]["available"] = int(
                report["control_table"][0]["available"]
            )
        else:  # pragma: no cover - defensive
            raise AssertionError(kind)
        mutations.append(
            {"id": mutation_id, "class": "type_coercion", "raw": _json_text(report)}
        )

    if len(mutations) != MUTATION_COUNT:
        raise AssertionError(f"predeclared {MUTATION_COUNT} mutations, built {len(mutations)}")
    return mutations


def _control_payloads(clean: dict[str, Any], clean_text: str) -> list[dict[str, str]]:
    reordered = {key: clean[key] for key in reversed(list(clean))}
    integral_ratios = copy.deepcopy(clean)
    for control in integral_ratios["control_table"]:
        for field in ("latency_ratio_vs_control", "speedup_vs_control"):
            value = control[field]
            if isinstance(value, float) and value.is_integer():
                control[field] = int(value)
    controls = [
        {"id": "clean_archive", "raw": clean_text},
        {"id": "indented_json", "raw": json.dumps(clean, indent=4, allow_nan=False) + "\n"},
        {"id": "reordered_keys", "raw": _json_text(reordered)},
        {"id": "integral_ratio_numbers", "raw": _json_text(integral_ratios)},
    ]
    if len(controls) != CONTROL_COUNT:
        raise AssertionError(f"predeclared {CONTROL_COUNT} controls, built {len(controls)}")
    return controls


def run_check(archive: Path, out_dir: Path) -> dict[str, Any]:
    """Replay the mutation battery and write results.json plus verdict.json."""

    archive_raw = archive.read_bytes()
    clean_text = archive_raw.decode("utf-8")
    clean = load_report_strict(archive)

    mutations = _mutation_payloads(clean, clean_text)
    controls = _control_payloads(clean, clean_text)
    mutation_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="t08_strict_check_") as temporary:
        temp_dir = Path(temporary)
        clean_legacy = _legacy_outcome(clean_text, temp_dir)
        clean_strict = _strict_outcome(clean_text, temp_dir)
        for mutation in mutations:
            mutation_results.append(
                {
                    "id": mutation["id"],
                    "class": mutation["class"],
                    "legacy": _legacy_outcome(mutation["raw"], temp_dir),
                    "strict": _strict_outcome(mutation["raw"], temp_dir),
                }
            )
        control_results: list[dict[str, Any]] = []
        for control in controls:
            control_results.append(
                {
                    "id": control["id"],
                    "legacy": _legacy_outcome(control["raw"], temp_dir),
                    "strict": _strict_outcome(control["raw"], temp_dir),
                }
            )

    legacy_false_accepts = sum(
        row["legacy"]["status"] == "ACCEPT" for row in mutation_results
    )
    strict_rejects = sum(row["strict"]["status"] == "REJECT" for row in mutation_results)
    strict_control_accepts = sum(
        row["strict"]["status"] == "ACCEPT" for row in control_results
    )
    unexpected: list[str] = []
    for row in mutation_results:
        if row["legacy"]["status"] != "ACCEPT":
            unexpected.append(f"{row['id']}: legacy did not false-accept")
        if row["strict"]["status"] != "REJECT":
            unexpected.append(f"{row['id']}: strict did not reject")
    for row in control_results:
        if row["strict"]["status"] != "ACCEPT":
            unexpected.append(f"{row['id']}: strict did not accept legal control")
    if clean_legacy["status"] != "ACCEPT" or clean_strict["status"] != "ACCEPT":
        unexpected.append("clean archive self-check failed")

    verdict = "PASS" if not unexpected else "FAIL"
    result = {
        "schema_version": RESULT_SCHEMA,
        "task_key": "theme-siteadapt-1230-0824-47",
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "archive": {
            "path": _display_path(archive),
            "sha256": _sha256_bytes(archive_raw),
            "bytes": len(archive_raw),
        },
        "legacy_gate": {
            "path": _display_path(LEGACY_PATH),
            "sha256": _sha256_file(LEGACY_PATH),
        },
        "strict_gate": {
            "path": _display_path(Path(__file__).resolve()),
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "predeclared": {
            "mutation_count": MUTATION_COUNT,
            "control_count": CONTROL_COUNT,
            "required_legacy_false_accepts": MUTATION_COUNT,
            "required_strict_rejects": MUTATION_COUNT,
            "required_strict_control_accepts": CONTROL_COUNT,
        },
        "clean_self": {"legacy": clean_legacy, "strict": clean_strict},
        "mutations": mutation_results,
        "controls": control_results,
        "summary": {
            "mutation_count": len(mutation_results),
            "legacy_false_accept_count": legacy_false_accepts,
            "strict_reject_count": strict_rejects,
            "control_count": len(control_results),
            "strict_control_accept_count": strict_control_accepts,
            "unexpected": unexpected,
        },
        "verdict": verdict,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _dump_json(out_dir / "results.json", result)
    _dump_json(
        out_dir / "verdict.json",
        {
            "task_key": result["task_key"],
            "verdict": verdict,
            "mutation_count": len(mutation_results),
            "legacy_false_accept_count": legacy_false_accepts,
            "strict_reject_count": strict_rejects,
            "control_count": len(control_results),
            "strict_control_accept_count": strict_control_accepts,
            "unexpected": unexpected,
        },
    )
    return result


def _write_invalid_load_result(
    out_json: Path | None, thresholds: dict[str, Any], message: str
) -> None:
    result = _invalid_result([message], [], thresholds)
    result["validation"] = {"load_error": message}
    if out_json is not None:
        _dump_json(out_json, result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", help="baseline T08 microbenchmark report JSON")
    parser.add_argument("--candidate", help="candidate T08 microbenchmark report JSON")
    parser.add_argument("--out-json", help="write the gate result JSON here")
    parser.add_argument("--max-ratio", type=float, default=LEGACY.DEFAULT_MAX_RATIO)
    parser.add_argument("--min-delta-ns", type=int, default=LEGACY.DEFAULT_MIN_DELTA_NS)
    parser.add_argument("--no-require-disjoint", action="store_true")
    parser.add_argument("--check", action="store_true", help="replay the predeclared evidence battery")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)

    try:
        thresholds = _thresholds(
            args.max_ratio, args.min_delta_ns, not args.no_require_disjoint
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.check:
        if args.baseline or args.candidate:
            parser.error("--check cannot be combined with --baseline/--candidate")
        result = run_check(Path(args.archive), Path(args.out_dir))
        print(
            json.dumps(
                {
                    "verdict": result["verdict"],
                    "legacy_false_accepts": result["summary"]["legacy_false_accept_count"],
                    "strict_rejects": result["summary"]["strict_reject_count"],
                    "strict_control_accepts": result["summary"]["strict_control_accept_count"],
                    "out_dir": str(Path(args.out_dir)),
                },
                allow_nan=False,
            )
        )
        return 0 if result["verdict"] == "PASS" else 1

    if not args.baseline or not args.candidate:
        parser.error("--baseline and --candidate are required unless --check is used")
    try:
        baseline = load_report_strict(args.baseline)
        candidate = load_report_strict(args.candidate)
    except StrictReportError as exc:
        out_json = Path(args.out_json) if args.out_json else None
        _write_invalid_load_result(out_json, thresholds, str(exc))
        print(json.dumps({"status": LEGACY.STATUS_INVALID, "error": str(exc)}, allow_nan=False))
        return LEGACY.exit_code_for(LEGACY.STATUS_INVALID)

    result = evaluate_strict(
        baseline,
        candidate,
        max_ratio=args.max_ratio,
        min_delta_ns=args.min_delta_ns,
        require_disjoint=not args.no_require_disjoint,
        baseline_source=Path(args.baseline).name,
        candidate_source=Path(args.candidate).name,
    )
    if args.out_json:
        _dump_json(Path(args.out_json), result)
    summary = result["summary"]
    print(
        json.dumps(
            {
                "status": summary["status"],
                "compared": summary["compared_count"],
                "regressed": summary["regressed_count"],
                "improved": summary["improved_count"],
                "max_ratio": summary["max_ratio"],
                "min_ratio": summary["min_ratio"],
            },
            allow_nan=False,
        )
    )
    return LEGACY.exit_code_for(str(summary["status"]))


if __name__ == "__main__":
    raise SystemExit(main())
