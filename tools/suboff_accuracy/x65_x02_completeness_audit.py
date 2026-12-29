#!/usr/bin/env python3
"""Independent completeness and semantic audit of the X02 SUBOFF C_T table.

The audit is read-only with respect to solver code and archived evidence.  It
scans explicit total-drag-coefficient fields, binds every X02 row back to its
JSON pointer, recomputes the table's summary and gate semantics, and exercises
predeclared mutations against a fail-closed validator.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.suboff_accuracy import x02_literature_table as x02  # noqa: E402

SCHEMA = "suboff-accuracy-x65-x02-completeness-audit/v1"
X02_TABLE = "docs/suboff_accuracy/X02_literature_table.json"
X02_GENERATOR = "tools/suboff_accuracy/x02_literature_table.py"
DEFAULT_OUTPUT = "docs/suboff_accuracy/X65_x02_completeness_audit.json"
DEFAULT_MARKDOWN = "docs/suboff_accuracy/X65_x02_completeness_audit.md"
SCAN_ROOTS = ("benchmarks", "docs", "runs", "artifacts")

SIM_KEYS = {
    "ct",
    "cttotal",
    "ctsim",
    "ctsimprimary",
    "ctsimcv",
    "cdtotal",
    "cdtot",
    "totaldragcoefficient",
    "dragcoefficient",
    "cd",
    "ctv",
    "ctmean",
    "meanct",
    "ctavg",
    "averagect",
}
REF_KEYS = {
    "ctref",
    "ctreference",
    "ctexp",
    "ctexperimental",
    "referencect",
    "ctrefaff1",
    "ctrefs0",
    "ctreferences0",
    "ctreferenceaff8",
}
STATIONARITY_METRICS = (
    "warmup_flow_through",
    "sample_fraction",
    "half_mean_drift_pct",
    "linear_trend_pct",
    "ci95_pct",
)
STATIONARITY_THRESHOLDS = {
    "warmup_flow_through": (2.0, "min"),
    "sample_fraction": (0.20, "min"),
    "half_mean_drift_pct": (2.0, "max"),
    "linear_trend_pct": (1.0, "max"),
    "ci95_pct": (1.0, "max"),
}


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _safe_source(root: Path, source: str) -> Path | None:
    if not isinstance(source, str) or not source:
        return None
    pure = PurePosixPath(source)
    if pure.is_absolute() or ".." in pure.parts:
        return None
    candidate = (root / Path(*pure.parts)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _resolve_pointer(data: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return data
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise KeyError("pointer must start with slash")
    node = data
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(token)]
        elif isinstance(node, dict):
            node = node[token]
        else:
            raise KeyError(token)
    return node


def _walk_nonfinite(value: Any, pointer: str = "") -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if isinstance(value, float) and not math.isfinite(value):
        found.append((pointer or "/", value))
    elif isinstance(value, dict):
        for key, child in value.items():
            found.extend(_walk_nonfinite(child, f"{pointer}/{_escape(str(key))}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_walk_nonfinite(child, f"{pointer}/{index}"))
    return found


def _stationarity_expectation(stat: dict[str, Any]) -> tuple[list[str], list[str], str]:
    failed: list[str] = []
    missing: list[str] = []
    for name in STATIONARITY_METRICS:
        value = stat.get(name)
        threshold, direction = STATIONARITY_THRESHOLDS[name]
        if value is None:
            missing.append(name)
        elif not _is_number(value):
            missing.append(name)
        elif direction == "min" and value < threshold:
            failed.append(f"{name}<{threshold}")
        elif direction == "max" and value > threshold:
            failed.append(f"{name}>{threshold}")
    if failed:
        status = "未定常"
    elif missing:
        status = "WITHHELD"
    else:
        status = "定常"
    return failed, missing, status


def validate_table(table: Any, root: Path = ROOT) -> list[dict[str, str]]:
    """Return severity-ranked semantic findings; an empty list means valid."""

    findings: list[dict[str, str]] = []

    def add(check_id: str, severity: str, message: str) -> None:
        findings.append({"check_id": check_id, "severity": severity, "message": message})

    if not isinstance(table, dict):
        return [{"check_id": "schema.root", "severity": "HIGH", "message": "table root is not an object"}]
    for pointer, _ in _walk_nonfinite(table):
        add("json.finite", "HIGH", f"non-finite number at {pointer}")

    expected_schema = "suboff-accuracy-x02-literature-table/v1"
    if table.get("schema") != expected_schema:
        add("schema.name", "HIGH", "unexpected table schema")

    generator = _safe_source(root, X02_GENERATOR)
    if generator is None or not generator.exists():
        add("schema.generator_path", "HIGH", "generator path is unavailable")
    elif table.get("generator_sha256") != _sha256_file(generator):
        add("schema.generator_hash", "HIGH", "generator hash does not match")

    reference = table.get("reference")
    anchors = table.get("experimental_anchors")
    rows = table.get("simulation_rows")
    sources = table.get("sources")
    summary = table.get("summary")
    hazards = table.get("source_selection_hazards")

    if not isinstance(reference, dict):
        add("reference.object", "HIGH", "reference is not an object")
        reference = {}
    if not isinstance(anchors, list) or not anchors:
        add("reference.anchors", "HIGH", "experimental anchors are missing")
        anchors = anchors if isinstance(anchors, list) else []
    if not isinstance(rows, list) or not rows:
        add("rows.object", "HIGH", "simulation rows are missing")
        rows = rows if isinstance(rows, list) else []
    if not isinstance(sources, list):
        add("sources.object", "HIGH", "sources is not a list")
        sources = []
    if not isinstance(summary, dict):
        add("summary.object", "HIGH", "summary is not an object")
        summary = {}
    if not isinstance(hazards, dict):
        add("hazards.object", "HIGH", "source_selection_hazards is not an object")
        hazards = {}

    if reference.get("gate_C_T") != 0.003142:
        add("reference.gate_ct", "HIGH", "frozen gate C_T changed")
    if reference.get("gate_Re") != 1.1647e7:
        add("reference.gate_re", "HIGH", "frozen gate Re changed")

    anchor_sources: list[str] = []
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            add("reference.anchor_object", "HIGH", f"anchor {index} is not an object")
            continue
        source = anchor.get("source")
        if not isinstance(source, dict):
            add("reference.anchor_source", "HIGH", f"anchor {index} has no source object")
            continue
        path = source.get("path")
        pointer = source.get("pointer")
        anchor_sources.append(path) if isinstance(path, str) else None
        safe = _safe_source(root, path) if isinstance(path, str) else None
        if safe is None or not safe.exists():
            add("reference.anchor_path", "HIGH", f"anchor {index} source path is unsafe or missing")
            continue
        if source.get("sha256") != _sha256_file(safe):
            add("reference.anchor_hash", "HIGH", f"anchor {index} source hash mismatch")
        try:
            point = _resolve_pointer(_load_json(safe), pointer)
        except Exception as exc:  # defensive: malformed evidence must become a finding
            add("reference.anchor_pointer", "HIGH", f"anchor {index} pointer failed: {type(exc).__name__}")
            continue
        if not isinstance(point, dict):
            add("reference.anchor_pointer", "HIGH", f"anchor {index} pointer does not resolve to an object")
            continue
        for field in ("Re", "C_T", "speed_knots"):
            if not _is_number(anchor.get(field)) or anchor.get(field) != point.get(field):
                add("reference.anchor_value", "HIGH", f"anchor {index} {field} is not pointer-bound")

    if anchors and isinstance(anchors[0], dict):
        first = anchors[0]
        if reference.get("transcribed_P1_Re") != first.get("Re"):
            add("reference.p1_re", "HIGH", "transcribed P1 Re does not match anchor 0")
        if reference.get("transcribed_P1_C_T") != first.get("C_T"):
            add("reference.p1_ct", "HIGH", "transcribed P1 C_T does not match anchor 0")
        if reference.get("source") != first.get("source"):
            add("reference.p1_source", "HIGH", "reference source does not match anchor 0")
        if _is_number(first.get("C_T")):
            expected_delta = (first["C_T"] - 0.003142) / 0.003142 * 100.0
            if not _is_number(reference.get("transcribed_P1_minus_gate_pct")) or not math.isclose(
                reference.get("transcribed_P1_minus_gate_pct"), expected_delta, rel_tol=0.0, abs_tol=1e-12
            ):
                add("reference.p1_delta", "HIGH", "transcribed P1 delta arithmetic is wrong")
        else:
            add("reference.p1_delta", "HIGH", "transcribed P1 C_T is not finite numeric")

    row_ids: set[str] = set()
    row_sources: list[str] = []
    comparable_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    stationary_rows: list[dict[str, Any]] = []
    withheld_rows: list[dict[str, Any]] = []
    eligible_rows: list[dict[str, Any]] = []
    benchmark_areas: list[float] = []

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            add("rows.row_object", "HIGH", f"row {index} is not an object")
            continue
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id:
            add("rows.row_id", "HIGH", f"row {index} has invalid row_id")
        elif row_id in row_ids:
            add("rows.row_id_unique", "HIGH", f"duplicate row_id {row_id}")
        else:
            row_ids.add(row_id)

        ct = row.get("C_T")
        if not _is_number(ct) or ct <= 0:
            add("rows.ct", "HIGH", f"row {row_id} C_T must be finite and positive")
        re_value = row.get("Re")
        if re_value is not None and (not _is_number(re_value) or re_value <= 0):
            add("rows.re", "HIGH", f"row {row_id} Re must be finite and positive when present")
        if not isinstance(row.get("appendages"), bool):
            add("rows.appendages_type", "HIGH", f"row {row_id} appendages is not boolean")
        if not isinstance(row.get("gate_eligible"), bool):
            add("rows.gate_eligible_type", "HIGH", f"row {row_id} gate_eligible is not boolean")
        if not isinstance(row.get("comparable_to_main_anchor"), bool):
            add("rows.comparable_type", "HIGH", f"row {row_id} comparable flag is not boolean")

        source = row.get("source")
        if not isinstance(source, dict):
            add("rows.source", "HIGH", f"row {row_id} has no source object")
            source = {}
        path = source.get("path")
        pointer = source.get("pointer")
        if isinstance(path, str):
            row_sources.append(path)
        safe = _safe_source(root, path) if isinstance(path, str) else None
        if safe is None or not safe.exists():
            add("rows.source_path", "HIGH", f"row {row_id} source path is unsafe or missing")
        else:
            if source.get("sha256") != _sha256_file(safe):
                add("rows.source_hash", "HIGH", f"row {row_id} source hash mismatch")
            try:
                source_value = _resolve_pointer(_load_json(safe), pointer)
            except Exception as exc:
                add("rows.source_pointer", "HIGH", f"row {row_id} pointer failed: {type(exc).__name__}")
            else:
                if source_value != ct:
                    add("rows.source_value", "HIGH", f"row {row_id} C_T is not pointer-bound")

        provenance = row.get("field_provenance")
        if not isinstance(provenance, dict):
            add("rows.provenance", "HIGH", f"row {row_id} field_provenance is not an object")
        else:
            for field, item in provenance.items():
                if not isinstance(item, dict):
                    add("rows.provenance_item", "HIGH", f"row {row_id} provenance {field} is invalid")
                    continue
                if "derived_from" in item:
                    inputs = item.get("derived_from")
                    if not isinstance(inputs, dict) or not inputs:
                        add("rows.derived_inputs", "HIGH", f"row {row_id} derived field {field} has no inputs")
                    continue
                prov_source = item.get("source")
                prov_pointer = item.get("pointer")
                prov_safe = _safe_source(root, prov_source) if isinstance(prov_source, str) else None
                if prov_safe is None or not prov_safe.exists():
                    add("rows.provenance_path", "HIGH", f"row {row_id} field {field} source is unsafe or missing")
                    continue
                try:
                    prov_value = _resolve_pointer(_load_json(prov_safe), prov_pointer)
                except Exception as exc:
                    add("rows.provenance_pointer", "HIGH", f"row {row_id} field {field} pointer failed: {type(exc).__name__}")
                else:
                    if field not in row or prov_value != row[field]:
                        add("rows.provenance_value", "HIGH", f"row {row_id} field {field} is not pointer-bound")

        if _is_number(ct):
            expected_error = (ct - 0.003142) / 0.003142 * 100.0
            if not _is_number(row.get("rel_err_pct")) or not math.isclose(
                row.get("rel_err_pct"), expected_error, rel_tol=0.0, abs_tol=1e-12
            ):
                add("rows.rel_err", "HIGH", f"row {row_id} relative error arithmetic is wrong")
            if row.get("within_5pct_arithmetic") is not (abs(expected_error) <= 5.0):
                add("rows.within5", "HIGH", f"row {row_id} 5 percent flag is wrong")
            if row.get("within_3pct_arithmetic") is not (abs(expected_error) <= 3.0):
                add("rows.within3", "HIGH", f"row {row_id} 3 percent flag is wrong")

        stat = row.get("stationarity")
        if not isinstance(stat, dict):
            add("rows.stationarity", "HIGH", f"row {row_id} stationarity is not an object")
            stat = {}
        for metric in STATIONARITY_METRICS:
            value = stat.get(metric)
            if value is not None and not _is_number(value):
                add("rows.stationarity_finite", "HIGH", f"row {row_id} stationarity {metric} is not finite numeric")
        expected_thresholds = {
            "min_warmup_flow_through": 2.0,
            "min_sample_fraction": 0.20,
            "max_half_mean_drift_pct": 2.0,
            "max_linear_trend_pct": 1.0,
            "max_ci95_pct": 1.0,
        }
        if stat.get("thresholds") != expected_thresholds:
            add("rows.stationarity_thresholds", "HIGH", f"row {row_id} stationarity thresholds changed")
        failed, missing, status = _stationarity_expectation(stat)
        if stat.get("failed_checks") != failed:
            add("rows.stationarity_failed", "HIGH", f"row {row_id} failed checks are inconsistent")
        if stat.get("missing_checks") != missing:
            add("rows.stationarity_missing", "HIGH", f"row {row_id} missing checks are inconsistent")
        if stat.get("status") != status:
            add("rows.stationarity_status", "HIGH", f"row {row_id} stationarity status is inconsistent")

        reasons: list[str] = []
        if row.get("hull_type") != "bare_hull":
            reasons.append("hull configuration is not AFF-1 bare hull")
        if row.get("appendages") is True:
            reasons.append("appendages are present")
        if row.get("normalization_class") != "analytic_bare_wetted_area":
            reasons.append("C_T normalization is not the analytic bare-hull wetted area")
        if re_value is None:
            reasons.append("Re is missing")
        elif not _is_number(re_value) or not _is_number(reference.get("transcribed_P1_Re")) or not math.isclose(
            float(re_value), float(reference["transcribed_P1_Re"]), rel_tol=1e-6, abs_tol=0.0
        ):
            reasons.append("Re does not match the main anchor")
        expected_comparable = not reasons
        if row.get("comparability_reasons") != reasons:
            add("rows.comparability_reasons", "HIGH", f"row {row_id} comparability reasons are inconsistent")
        if row.get("comparable_to_main_anchor") is not expected_comparable:
            add("rows.comparable", "HIGH", f"row {row_id} comparability flag is inconsistent")
        expected_eligible = bool(expected_comparable and status == "定常" and _is_number(ct) and abs((ct - 0.003142) / 0.003142 * 100.0) <= 5.0)
        if row.get("gate_eligible") is not expected_eligible:
            add("rows.gate_eligible", "HIGH", f"row {row_id} gate eligibility is inconsistent")

        if row.get("comparable_to_main_anchor") is True:
            comparable_rows.append(row)
            if isinstance(row_id, str) and row_id.endswith(":primary"):
                primary_rows.append(row)
        if status == "定常":
            stationary_rows.append(row)
        elif status == "WITHHELD":
            withheld_rows.append(row)
        if row.get("gate_eligible") is True:
            eligible_rows.append(row)
        if row.get("family") == "LBM-SUBOFF-BENCH" and _is_number(row.get("reference_area_m2")):
            benchmark_areas.append(float(row["reference_area_m2"]))

    actual_source_paths = [
        item.get("path") for item in sources if isinstance(item, dict) and isinstance(item.get("path"), str)
    ]
    if len(actual_source_paths) != len(set(actual_source_paths)):
        add("sources.unique", "HIGH", "sources contains duplicate paths")
    expected_source_paths = set(row_sources) | set(anchor_sources)
    if set(actual_source_paths) != expected_source_paths:
        add("sources.coverage", "HIGH", "sources does not exactly cover row and anchor sources")
    for index, item in enumerate(sources):
        if not isinstance(item, dict):
            add("sources.item", "HIGH", f"source {index} is not an object")
            continue
        safe = _safe_source(root, item.get("path")) if isinstance(item.get("path"), str) else None
        if safe is None or not safe.exists():
            add("sources.path", "HIGH", f"source {index} path is unsafe or missing")
        elif item.get("sha256") != _sha256_file(safe):
            add("sources.hash", "HIGH", f"source {index} hash mismatch")

    def row_configuration(row: dict[str, Any]) -> str:
        row_id = row.get("row_id")
        if isinstance(row_id, str) and ":" in row_id:
            return row_id.split(":")[1]
        return ""

    def row_stationarity_status(row: Any) -> Any:
        if not isinstance(row, dict) or not isinstance(row.get("stationarity"), dict):
            return None
        return row["stationarity"].get("status")

    expected_summary = {
        "n_simulation_rows": len(rows),
        "n_simulation_sources": len(set(row_sources)),
        "n_experimental_anchors": len(anchors),
        "n_experimental_anchor_sources": len(set(anchor_sources)),
        "n_comparable_main_anchor_rows": len(comparable_rows),
        "n_comparable_main_anchor_configurations": len({row_configuration(row) for row in comparable_rows}),
        "n_stationary_rows": len(stationary_rows),
        "n_withheld_stationarity_rows": len(withheld_rows),
        "n_not_stationary_rows": sum(row_stationarity_status(row) == "未定常" for row in rows),
        "n_gate_eligible_rows": len(eligible_rows),
        "n_arithmetic_within_5pct": sum(isinstance(row, dict) and row.get("within_5pct_arithmetic") is True for row in rows),
        "n_arithmetic_within_3pct": sum(isinstance(row, dict) and row.get("within_3pct_arithmetic") is True for row in rows),
        "benchmark_reference_areas_m2": sorted(set(benchmark_areas)),
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            add("summary.value", "HIGH", f"summary {key} is inconsistent")

    comparable_with_error = [row for row in comparable_rows if _is_number(row.get("rel_err_pct"))]
    if comparable_with_error:
        closest = min(comparable_with_error, key=lambda row: abs(row["rel_err_pct"]))
        expected_closest = {
            "row_id": closest.get("row_id"),
            "C_T": closest.get("C_T"),
            "rel_err_pct": closest.get("rel_err_pct"),
            "stationarity": row_stationarity_status(closest),
        }
        if summary.get("closest_comparable_row") != expected_closest:
            add("summary.closest_comparable", "HIGH", "closest comparable row is inconsistent")
    elif comparable_rows:
        add("summary.closest_comparable", "HIGH", "comparable rows have no finite relative error")

    primary_with_error = [row for row in primary_rows if _is_number(row.get("rel_err_pct"))]
    if primary_with_error:
        closest_primary = min(primary_with_error, key=lambda row: abs(row["rel_err_pct"]))
        expected_closest_primary = {
            "row_id": closest_primary.get("row_id"),
            "C_T": closest_primary.get("C_T"),
            "rel_err_pct": closest_primary.get("rel_err_pct"),
            "stationarity": row_stationarity_status(closest_primary),
        }
        if summary.get("closest_comparable_primary_row") != expected_closest_primary:
            add("summary.closest_primary", "HIGH", "closest comparable primary row is inconsistent")
    elif primary_rows:
        add("summary.closest_primary", "HIGH", "comparable primary rows have no finite relative error")

    rows_with_error = [row for row in rows if isinstance(row, dict) and _is_number(row.get("rel_err_pct"))]
    if rows_with_error:
        closest_arithmetic = min(rows_with_error, key=lambda row: abs(row["rel_err_pct"]))
        expected_arithmetic = {
            "row_id": closest_arithmetic.get("row_id"),
            "C_T": closest_arithmetic.get("C_T"),
            "rel_err_pct": closest_arithmetic.get("rel_err_pct"),
            "comparable": closest_arithmetic.get("comparable_to_main_anchor"),
        }
        if summary.get("closest_arithmetic_row") != expected_arithmetic:
            add("summary.closest_arithmetic", "HIGH", "closest arithmetic row is inconsistent")
    elif rows:
        add("summary.closest_arithmetic", "HIGH", "rows have no finite relative error")

    discrepancies = hazards.get("primary_vs_runner")
    if not isinstance(discrepancies, list):
        add("hazards.discrepancies", "HIGH", "primary/runner discrepancies are missing")
        discrepancies = []
    by_id = {row.get("row_id"): row for row in rows if isinstance(row, dict)}
    for index, item in enumerate(discrepancies):
        if not isinstance(item, dict):
            add("hazards.discrepancy_object", "HIGH", f"discrepancy {index} is not an object")
            continue
        primary = by_id.get(f"bench:{item.get('run_id')}:primary")
        runner = by_id.get(f"bench:{item.get('run_id')}:runner_full_window")
        if primary is None or runner is None:
            add("hazards.discrepancy_rows", "HIGH", f"discrepancy {index} has no matching rows")
            continue
        if (
            not _is_number(primary.get("C_T"))
            or not _is_number(runner.get("C_T"))
            or item.get("primary_C_T") != primary.get("C_T")
            or item.get("runner_full_window_C_T") != runner.get("C_T")
        ):
            add("hazards.discrepancy_values", "HIGH", f"discrepancy {index} values are not row-bound")
        if not _is_number(primary.get("C_T")) or not _is_number(runner.get("C_T")) or runner["C_T"] == 0:
            add("hazards.discrepancy_arithmetic", "HIGH", f"discrepancy {index} has invalid row C_T")
            continue
        expected = (primary["C_T"] - runner["C_T"]) / runner["C_T"] * 100.0
        if not _is_number(item.get("primary_minus_runner_pct")) or not math.isclose(item.get("primary_minus_runner_pct"), expected, rel_tol=0.0, abs_tol=1e-12):
            add("hazards.discrepancy_arithmetic", "HIGH", f"discrepancy {index} arithmetic is wrong")
    if discrepancies:
        s0a1 = next((item for item in discrepancies if item.get("run_id") == "S0-A1"), None)
        if s0a1 is None or summary.get("S0_A1_primary_minus_runner_pct") != s0a1.get("primary_minus_runner_pct"):
            add("summary.s0a1", "HIGH", "S0-A1 discrepancy summary is inconsistent")

    return findings


def _candidate_role(key: str, pointer: str) -> str:
    normalized = _norm_key(key)
    if normalized in REF_KEYS:
        return "reference"
    if normalized in {"ct", "c"} and any(
        marker in pointer.lower() for marker in ("/anchor_points/", "/reference_recomputation/", "/reference/")
    ):
        return "reference"
    return "simulation_candidate"


def scan_corpus(
    root: Path = ROOT,
    scan_roots: tuple[str, ...] = SCAN_ROOTS,
    x02_table_path: str = X02_TABLE,
    exclude_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Scan explicit scalar total-coefficient fields without guessing physics."""

    exclude_paths = exclude_paths or set()
    table = _load_json(root / x02_table_path)
    covered = {
        (row["source"]["path"], row["source"]["pointer"])
        for row in table["simulation_rows"]
    }
    covered_values_by_source: dict[str, set[float]] = {}
    for row in table["simulation_rows"]:
        covered_values_by_source.setdefault(row["source"]["path"], set()).add(float(row["C_T"]))

    files: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    series: list[dict[str, Any]] = []

    for root_name in scan_roots:
        base = root / root_name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.json")):
            rel = path.relative_to(root).as_posix()
            if rel in exclude_paths or any(part in {".git", "__pycache__"} for part in path.parts):
                continue
            try:
                raw = path.read_bytes()
                text = raw.decode("utf-8")
            except Exception as exc:
                files.append({"path": rel, "included": False, "read_error": type(exc).__name__})
                continue
            if "suboff" not in rel.lower() and "suboff" not in text.lower():
                continue
            file_entry: dict[str, Any] = {
                "path": rel,
                "included": True,
                "sha256": _sha256_bytes(raw),
                "candidate_count": 0,
                "series_count": 0,
            }
            try:
                data = json.loads(text)
            except Exception as exc:
                file_entry["parse_error"] = type(exc).__name__
                files.append(file_entry)
                continue

            def walk(node: Any, pointer: str = "", key: str = "") -> None:
                if isinstance(node, dict):
                    for child_key, child in node.items():
                        walk(child, f"{pointer}/{_escape(str(child_key))}", str(child_key))
                    return
                if isinstance(node, list):
                    if _norm_key(key) in SIM_KEYS | REF_KEYS:
                        series.append(
                            {
                                "path": rel,
                                "pointer": pointer,
                                "key": key,
                                "length": len(node),
                                "reason": "candidate key holds a series; scalar elements are not aggregate C_T rows",
                            }
                        )
                        file_entry["series_count"] += 1
                        return
                    for index, child in enumerate(node):
                        walk(child, f"{pointer}/{index}", key)
                    return
                if not isinstance(node, (int, float)) or isinstance(node, bool):
                    return
                normalized = _norm_key(key)
                if normalized not in SIM_KEYS | REF_KEYS:
                    return
                finite = math.isfinite(node)
                role = _candidate_role(key, pointer)
                value = float(node) if finite else None
                item: dict[str, Any] = {
                    "path": rel,
                    "pointer": pointer,
                    "key": key,
                    "value": value,
                    "role": role,
                    "finite": finite,
                    "positive": bool(finite and value > 0),
                    "covered_by_x02": (rel, pointer) in covered,
                    "duplicate_value_in_covered_source": bool(
                        finite
                        and role == "simulation_candidate"
                        and value > 0
                        and (rel, pointer) not in covered
                        and value in covered_values_by_source.get(rel, set())
                    ),
                    "derived_audit_like": rel.startswith(("docs/suboff_accuracy/", "docs/survey/", "docs/theme-")),
                }
                item["omitted"] = bool(
                    item["role"] == "simulation_candidate"
                    and item["positive"]
                    and not item["covered_by_x02"]
                    and not item["duplicate_value_in_covered_source"]
                )
                item["primary_result_like"] = bool(
                    item["omitted"]
                    and "suboff" in rel.lower()
                    and Path(rel).name.startswith("result")
                )
                candidates.append(item)
                file_entry["candidate_count"] += 1

            walk(data)
            files.append(file_entry)

    positive_sim = [
        item for item in candidates if item["role"] == "simulation_candidate" and item["positive"]
    ]
    omitted = [item for item in candidates if item["omitted"]]
    primary = [item for item in candidates if item["primary_result_like"]]
    summary = {
        "files_scanned": len(files),
        "files_parse_failed": sum("parse_error" in item for item in files),
        "scalar_candidates": len(candidates),
        "series_containers": len(series),
        "positive_simulation_candidates": len(positive_sim),
        "reference_candidates": sum(item["role"] == "reference" for item in candidates),
        "nonpositive_simulation_candidates": sum(
            item["role"] == "simulation_candidate" and item["finite"] and not item["positive"]
            for item in candidates
        ),
        "nonfinite_candidates": sum(not item["finite"] for item in candidates),
        "x02_covered_pointers": sum(item["covered_by_x02"] for item in positive_sim),
        "omitted_pointers": len(omitted),
        "omitted_source_files": len({item["path"] for item in omitted}),
        "same_file_duplicate_values": sum(item["duplicate_value_in_covered_source"] for item in candidates),
        "primary_result_like_pointers": len(primary),
        "primary_result_like_files": len({item["path"] for item in primary}),
    }
    primary_by_file: dict[str, list[dict[str, Any]]] = {}
    for item in primary:
        primary_by_file.setdefault(item["path"], []).append(item)
    return {
        "scan_roots": list(scan_roots),
        "selection_rule": (
            "JSON files under the declared roots are included when suboff appears in the relative path or content; "
            "only finite scalar fields with explicit total-coefficient key names are candidates"
        ),
        "candidate_keys": sorted(SIM_KEYS | REF_KEYS),
        "summary": summary,
        "files": files,
        "candidates": candidates,
        "series": series,
        "omitted_primary_result_files": [
            {"path": path, "count": len(items), "pointers": items}
            for path, items in sorted(primary_by_file.items())
        ],
    }


def reproduce_x02_stationarity_defects(root: Path = ROOT) -> dict[str, Any]:
    """Execute the unmodified X02 helpers on invalid diagnostics."""

    nan = float("nan")
    nan_stat = x02._assess_stationarity(
        warmup_flow_through=nan,
        sample_fraction=nan,
        half_mean_drift_pct=nan,
        linear_trend_pct=nan,
        ci95_pct=nan,
    )
    bool_stat = x02._assess_stationarity(
        warmup_flow_through=2.0,
        sample_fraction=True,
        half_mean_drift_pct=True,
        linear_trend_pct=True,
        ci95_pct=True,
    )
    row = x02._new_row("x65-nan-probe", "probe", "probe")
    row.update({"C_T": x02.GATE_CT, "Re": x02.GATE_RE, "stationarity": nan_stat})
    finalized = x02._finalize_row(
        row,
        source=x02.RESULTS,
        pointer="/solver_runs/0/Ct_sim_primary",
        hull_type="bare_hull",
        appendages=False,
        normalization_class="analytic_bare_wetted_area",
        normalization="probe only; no solver run",
        reference_re=x02.GATE_RE,
    )
    return {
        "nan_stationarity": {
            "status": nan_stat["status"],
            "failed_checks": nan_stat["failed_checks"],
            "missing_checks": nan_stat["missing_checks"],
            "gate_eligible_after_finalize": finalized["gate_eligible"],
        },
        "boolean_stationarity": {
            "status": bool_stat["status"],
            "failed_checks": bool_stat["failed_checks"],
            "missing_checks": bool_stat["missing_checks"],
        },
        "scope": "Direct helper execution only; the committed X02 table contains no non-finite or boolean diagnostics.",
    }


def _set_row_field(table: dict[str, Any], field: str, value: Any) -> None:
    table["simulation_rows"][0][field] = value


def _mutation_duplicate_row_id(table: dict[str, Any]) -> None:
    table["simulation_rows"][1]["row_id"] = table["simulation_rows"][0]["row_id"]


def _mutation_missing_row(table: dict[str, Any]) -> None:
    table["simulation_rows"].pop()


def _mutation_extra_row(table: dict[str, Any]) -> None:
    table["simulation_rows"].append(copy.deepcopy(table["simulation_rows"][0]))


def _mutation_ct_drift(table: dict[str, Any]) -> None:
    _set_row_field(table, "C_T", table["simulation_rows"][0]["C_T"] * 1.01)


def _mutation_rel_err_drift(table: dict[str, Any]) -> None:
    _set_row_field(table, "rel_err_pct", table["simulation_rows"][0]["rel_err_pct"] + 1.0)


def _mutation_within_flag(table: dict[str, Any]) -> None:
    row = table["simulation_rows"][0]
    row["within_5pct_arithmetic"] = not row["within_5pct_arithmetic"]


def _mutation_stationarity_status(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["stationarity"]["status"] = "定常"


def _mutation_failed_checks(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["stationarity"]["failed_checks"] = []


def _mutation_missing_checks(table: dict[str, Any]) -> None:
    row = next(row for row in table["simulation_rows"] if row["stationarity"]["status"] == "WITHHELD")
    row["stationarity"]["missing_checks"] = []


def _mutation_comparable_flag(table: dict[str, Any]) -> None:
    row = table["simulation_rows"][0]
    row["comparable_to_main_anchor"] = not row["comparable_to_main_anchor"]


def _mutation_comparability_reasons(table: dict[str, Any]) -> None:
    row = next(row for row in table["simulation_rows"] if row["comparability_reasons"])
    row["comparability_reasons"] = []


def _mutation_gate_eligible(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["gate_eligible"] = True


def _mutation_summary_count(table: dict[str, Any]) -> None:
    table["summary"]["n_simulation_rows"] += 1


def _mutation_closest_row(table: dict[str, Any]) -> None:
    table["summary"]["closest_comparable_row"]["row_id"] = "bogus"


def _mutation_source_hash(table: dict[str, Any]) -> None:
    table["sources"][0]["sha256"] = "0" * 64


def _mutation_source_pointer(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["source"]["pointer"] = "/bogus"


def _mutation_source_traversal(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["source"]["path"] = "../outside.json"


def _mutation_provenance_pointer(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["field_provenance"]["C_T"]["pointer"] = "/bogus"


def _mutation_gate_reference(table: dict[str, Any]) -> None:
    table["reference"]["gate_C_T"] += 1e-6


def _mutation_anchor_ct(table: dict[str, Any]) -> None:
    table["experimental_anchors"][0]["C_T"] += 1e-6


def _mutation_string_boolean(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["gate_eligible"] = "false"


def _mutation_nan_ct(table: dict[str, Any]) -> None:
    table["simulation_rows"][0]["C_T"] = float("nan")


def _mutation_nan_stationarity(table: dict[str, Any]) -> None:
    stat = table["simulation_rows"][0]["stationarity"]
    for metric in STATIONARITY_METRICS:
        stat[metric] = float("nan")
    stat["status"] = "定常"
    stat["failed_checks"] = []
    stat["missing_checks"] = []


def _mutation_boolean_stationarity(table: dict[str, Any]) -> None:
    stat = table["simulation_rows"][0]["stationarity"]
    stat["warmup_flow_through"] = 2.0
    for metric in STATIONARITY_METRICS[1:]:
        stat[metric] = True
    stat["status"] = "定常"
    stat["failed_checks"] = []
    stat["missing_checks"] = []


MUTATIONS: list[tuple[str, str, Callable[[dict[str, Any]], None]]] = [
    ("duplicate_row_id", "duplicate a row identity", _mutation_duplicate_row_id),
    ("missing_row", "remove a simulation row", _mutation_missing_row),
    ("extra_row", "append an extra simulation row", _mutation_extra_row),
    ("ct_without_error_update", "change C_T without updating derived error", _mutation_ct_drift),
    ("rel_err_drift", "change relative error", _mutation_rel_err_drift),
    ("within_flag", "flip the arithmetic 5 percent flag", _mutation_within_flag),
    ("stationarity_status", "promote an unstationary row", _mutation_stationarity_status),
    ("failed_checks_cleared", "clear failed stationarity checks", _mutation_failed_checks),
    ("missing_checks_cleared", "clear missing stationarity evidence", _mutation_missing_checks),
    ("comparable_flag", "flip main-anchor comparability", _mutation_comparable_flag),
    ("comparability_reasons_cleared", "clear comparability reasons", _mutation_comparability_reasons),
    ("gate_eligible_true", "force gate eligibility", _mutation_gate_eligible),
    ("summary_count", "change a summary count", _mutation_summary_count),
    ("closest_row", "change the closest-row identity", _mutation_closest_row),
    ("source_hash", "change a source hash", _mutation_source_hash),
    ("source_pointer", "change a source pointer", _mutation_source_pointer),
    ("source_path_traversal", "use a parent-traversal source path", _mutation_source_traversal),
    ("provenance_pointer", "change a field provenance pointer", _mutation_provenance_pointer),
    ("gate_reference", "change the frozen gate reference", _mutation_gate_reference),
    ("anchor_ct", "change an experimental anchor", _mutation_anchor_ct),
    ("string_boolean", "replace a boolean with a string", _mutation_string_boolean),
    ("nan_ct", "replace C_T with NaN", _mutation_nan_ct),
    ("nan_stationarity", "replace stationarity diagnostics with NaN", _mutation_nan_stationarity),
    ("boolean_stationarity", "replace stationarity diagnostics with booleans", _mutation_boolean_stationarity),
]


def run_mutation_audit(table: dict[str, Any], root: Path = ROOT) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for mutation_id, description, mutate in MUTATIONS:
        mutated = copy.deepcopy(table)
        setup_error: str | None = None
        try:
            mutate(mutated)
        except Exception as exc:
            setup_error = type(exc).__name__
        validator_error: str | None = None
        findings: list[dict[str, str]] = []
        if setup_error is None:
            try:
                findings = validate_table(mutated, root)
            except Exception as exc:
                validator_error = type(exc).__name__
        results.append(
            {
                "mutation_id": mutation_id,
                "description": description,
                "setup_error": setup_error,
                "validator_error": validator_error,
                "rejected": bool(findings) and validator_error is None and setup_error is None,
                "finding_count": len(findings),
                "finding_checks": sorted({item["check_id"] for item in findings}),
            }
        )
    return results


def run_x02_checker_mutation_comparison(table: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Compare the unmodified X02 exact-artifact checker on the same mutations."""

    results: list[dict[str, Any]] = []
    real_markdown = root / "docs/suboff_accuracy/X02_literature_table.md"
    with tempfile.TemporaryDirectory(prefix="x65_x02_check_") as tmp:
        tmp_json = Path(tmp) / "mutated.json"
        for mutation_id, _description, mutate in MUTATIONS:
            mutated = copy.deepcopy(table)
            mutate(mutated)
            tmp_json.write_text(json.dumps(mutated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                rc = x02.main(["--check", "--output", str(tmp_json), "--markdown", str(real_markdown)])
            results.append(
                {
                    "mutation_id": mutation_id,
                    "x02_check_rc": rc,
                    "rejected": rc != 0,
                }
            )
    return {
        "n_mutations": len(results),
        "n_rejected": sum(item["rejected"] for item in results),
        "results": results,
        "scope": "Exact-artifact --check comparison only; this is not an in-memory semantic validator.",
    }


def build_evidence(root: Path = ROOT, output_rel: str = DEFAULT_OUTPUT) -> dict[str, Any]:
    table = _load_json(root / X02_TABLE)
    real_findings = validate_table(table, root)
    scan = scan_corpus(
        root=root,
        exclude_paths={output_rel, "docs/suboff_accuracy/X65_prereg_snapshot.json"},
    )
    mutations = run_mutation_audit(table, root)
    x02_checker = run_x02_checker_mutation_comparison(table, root)
    defects = reproduce_x02_stationarity_defects(root)
    return {
        "schema": SCHEMA,
        "generator_sha256": _sha256_file(Path(__file__)),
        "reviewed_x02": {
            "path": X02_TABLE,
            "sha256": _sha256_file(root / X02_TABLE),
            "generator": X02_GENERATOR,
            "generator_sha256": _sha256_file(root / X02_GENERATOR),
        },
        "independence_limitations": [
            "Same-agent implementation and execution; no second-model or external review has been performed.",
            "The scan enumerates explicit coefficient fields but does not prove that every candidate is a valid physical run.",
            "No solver was run and no source record was independently re-simulated.",
        ],
        "x02_semantic_validation": {
            "findings": real_findings,
            "passed": not real_findings,
        },
        "x02_stationarity_defect_reproduction": defects,
        "x02_checker_mutation_comparison": x02_checker,
        "corpus_scan": scan,
        "mutation_audit": {
            "n_mutations": len(mutations),
            "n_rejected": sum(item["rejected"] for item in mutations),
            "n_setup_errors": sum(item["setup_error"] is not None for item in mutations),
            "n_validator_errors": sum(item["validator_error"] is not None for item in mutations),
            "results": mutations,
        },
        "findings": [
            {
                "id": "X65-F1",
                "severity": "HIGH",
                "title": "NaN stationarity diagnostics are reported as steady and can pass the gate",
                "evidence": "x02_stationarity_defect_reproduction.nan_stationarity",
                "affected_scope": "Latent X02 helper defect; not present in the committed table.",
            },
            {
                "id": "X65-F2",
                "severity": "HIGH",
                "title": "Boolean stationarity diagnostics are accepted as numeric and reported as steady",
                "evidence": "x02_stationarity_defect_reproduction.boolean_stationarity",
                "affected_scope": "Latent X02 helper defect; not present in the committed table.",
            },
            {
                "id": "X65-F3",
                "severity": "MEDIUM",
                "title": "The curated X02 table does not cover the explicit in-repository coefficient corpus",
                "evidence": "corpus_scan.summary and corpus_scan.omitted_primary_result_files",
                "affected_scope": "Completeness/labeling of the T14 table; included rows remain pointer-bound.",
            },
        ],
        "disposition": "request changes",
        "remediation": [
            "Reject non-finite and boolean stationarity inputs before applying thresholds.",
            "Label X02 as a curated subset or extend it with pointer-bound rows from the omitted result-like files.",
            "Keep raw candidate counts separate from validated physical-run counts; do not promote derived duplicates.",
        ],
        "overstated_claims_to_avoid": [
            f"The {scan['summary']['omitted_pointers']} omitted pointers are not that many valid independent simulations; many are derived summaries or duplicate serializations.",
            f"X02 --check rejected {x02_checker['n_rejected']}/{x02_checker['n_mutations']} mutated artifacts; no exact-artifact checker bypass was found.",
            f"The committed {scan['summary']['x02_covered_pointers']} X02 rows are pointer-bound and internally consistent; no new physical C_T accuracy claim is made.",
        ],
        "checks_not_run": [
            "No remote compute, GPU job, solver step, grid refinement, or time-convergence study.",
            "No primary-source re-transcription and no independent physical validation of omitted candidates.",
            "No second-model review; disposition remains pending independent review.",
        ],
    }


def render_json(evidence: dict[str, Any]) -> str:
    return json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_md(evidence: dict[str, Any]) -> str:
    scan = evidence["corpus_scan"]["summary"]
    mutation = evidence["mutation_audit"]
    defects = evidence["x02_stationarity_defect_reproduction"]
    lines: list[str] = []
    add = lines.append
    add("# X65：X02 文献对照表完备性与语义对抗审计")
    add("")
    add(
        f"**DONE —** 复现 X02 的 {scan['x02_covered_pointers']} 条指针绑定；"
        f"扫描 {scan['files_scanned']} 个 JSON，发现 {scan['primary_result_like_pointers']} 条未覆盖的 "
        f"SUBOFF result-like 系数指针（{scan['primary_result_like_files']} 个文件）；"
        f"X65 拒绝 {mutation['n_rejected']}/{mutation['n_mutations']} 类预声明变异。"
    )
    add("")
    add("状态：**待独立复核**。本单不运行求解器，不产生新的物理 C_T。")
    add("")
    add("## 1. 审计对象与独立性限制")
    add("")
    add("- 对象：`docs/suboff_accuracy/X02_literature_table.json` 及其生成器。")
    add("- 独立性限制：同一执行者完成实现与运行；没有第二模型或外部复核。")
    add("- 扫描只证明显式字段的存在与指针覆盖，不证明每个候选都是有效物理算例。")
    add("")
    add("## 2. 方法")
    add("")
    add("1. 在 `benchmarks/`、`docs/`、`runs/`、`artifacts/` 中递归读取路径或内容含 SUBOFF 的 JSON。")
    add("2. 仅接受键名属于显式总系数集合的有限标量；候选键下的时间序列只登记容器，不把每个时间步当汇总行。")
    add("3. 将每个候选与 X02 的 `(source.path, source.pointer)` 对账，并区分同文件同数值的重复序列化。")
    add("4. 独立复算 X02 的指针、哈希、误差、定常性、可比性、门资格与汇总。")
    add(f"5. 对真实表施加 {mutation['n_mutations']} 类预声明语义变异，要求 X65 全部拒绝且校验器不崩溃。")
    add("")
    add("## 3. 结果")
    add("")
    add("| 指标 | 数值 |")
    add("|---|---:|")
    for key, value in scan.items():
        add(f"| {key} | {_md_cell(value)} |")
    add("")
    add("### 3.1 X02 真实表语义校验")
    add("")
    validation = evidence["x02_semantic_validation"]
    add(f"- 通过：**{validation['passed']}**；发现数：{len(validation['findings'])}。")
    add(f"- 结论：已提交的 {scan['x02_covered_pointers']} 行本身指针、算术与汇总一致；本单没有发现已提交行的语义错误。")
    add("")
    add("### 3.2 两个潜在假放行路径")
    add("")
    add("| 输入 | X02 状态 | failed | missing | 后续门资格 |")
    add("|---|---|---:|---:|---|")
    nan = defects["nan_stationarity"]
    boolean = defects["boolean_stationarity"]
    add(
        "| 五项均为 NaN | "
        + nan["status"]
        + f" | {len(nan['failed_checks'])} | {len(nan['missing_checks'])} | {nan['gate_eligible_after_finalize']} |"
    )
    add(
        "| 布尔诊断 + warmup=2 | "
        + boolean["status"]
        + f" | {len(boolean['failed_checks'])} | {len(boolean['missing_checks'])} | 未构造 |"
    )
    add("")
    add("X02 的阈值比较对 NaN 返回 false，对布尔值按 0/1 比较，因此两类无效输入都能得到“定常”。")
    add("")
    add("### 3.3 X02 原校验器对照")
    add("")
    checker = evidence["x02_checker_mutation_comparison"]
    add(f"- X02 `--check` 拒绝 {checker['n_rejected']}/{checker['n_mutations']} 个变异工件；未发现精确工件校验绕过。")
    add("- 该对照不替代语义校验：`--check` 只比较重新生成的工件文本。")
    add("")
    add("### 3.4 X65 语义变异审计")
    add("")
    add(f"- 预声明变异：{mutation['n_mutations']}；拒绝：{mutation['n_rejected']}；建立错误：{mutation['n_setup_errors']}；校验器异常：{mutation['n_validator_errors']}。")
    add("")
    add("| mutation | rejected | finding checks |")
    add("|---|---|---|")
    for item in mutation["results"]:
        add(f"| {item['mutation_id']} | {item['rejected']} | {', '.join(item['finding_checks'])} |")
    add("")
    add("## 4. 高优先级遗漏样本")
    add("")
    add("以下只列 SUBOFF 命名且文件名以 `result` 开头的未覆盖文件；数值仍须物理复核。")
    add("")
    add("| 文件 | 候选指针数 |")
    add("|---|---:|")
    for item in evidence["corpus_scan"]["omitted_primary_result_files"]:
        add(f"| {item['path']} | {item['count']} |")
    add("")
    add("## 5. 误差判定与适用范围")
    add("")
    add("- 本单不产生新的 C_T，因此没有“是否 <3%”的新物理解答。")
    add("- X02 已提交表的主锚结论仍为：0 条过门；最近可比主值相对误差 2700.443345688%，未定常。")
    add(f"- 原始遗漏计数包含派生审计、汇总和重复序列化；不得把 {scan['omitted_pointers']} 个指针直接解释为 {scan['omitted_pointers']} 个独立有效算例。")
    add("- 只报告总系数；不使用压差/摩擦分解作为判据。")
    add("")
    add("## 6. 夸大声明边界、处置与未做项")
    add("")
    add("**处置：请求改进。** 先修复 X02 的非有限/布尔定常输入，再将 X02 明确标为 curated subset 或扩展其指针语料。")
    add("")
    add("### 6.1 不得夸大的声明")
    add("")
    for item in evidence["overstated_claims_to_avoid"]:
        add(f"- {item}")
    add("")
    add("### 6.2 未执行检查")
    add("")
    for item in evidence["checks_not_run"]:
        add(f"- {item}")
    add("")
    add("## 7. 复现")
    add("")
    add("```bash")
    add("python tools/suboff_accuracy/x65_x02_completeness_audit.py --check")
    add("pytest -q tools/suboff_accuracy/x65_test_x02_completeness_audit.py")
    add("```")
    add("")
    add("证据：`docs/suboff_accuracy/X65_x02_completeness_audit.json`；本报告为同源渲染。")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true", help="verify committed artifacts without writing")
    args = parser.parse_args(argv)
    evidence = build_evidence(output_rel=args.output)
    json_text = render_json(evidence)
    md_text = render_md(evidence)
    if args.check:
        ok = True
        for rel, expected in ((args.output, json_text), (args.markdown, md_text)):
            path = ROOT / rel
            actual = path.read_text(encoding="utf-8") if path.exists() else None
            if actual != expected:
                print(f"MISMATCH {rel}")
                ok = False
            else:
                print(f"OK {rel}")
        scan = evidence["corpus_scan"]["summary"]
        mutation = evidence["mutation_audit"]
        print(
            f"files={scan['files_scanned']} primary_result_like={scan['primary_result_like_pointers']} "
            f"mutations_rejected={mutation['n_rejected']}/{mutation['n_mutations']}"
        )
        return 0 if ok else 1
    for rel, text in ((args.output, json_text), (args.markdown, md_text)):
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"WROTE {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
