#!/usr/bin/env python3
"""X189 adversarial audit of the X185 confirmation-budget strict gate.

Ten single-concept mutations are applied to a fully bound X143 control row.
The audit observes X185 directly and evaluates an independently implemented
fail-closed gate. No flow solver is run and no physical C_T accuracy is claimed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X189_x185_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X189_x185_adversarial_audit.md")
TARGET_COMMIT = "abf6d81686afc46c70ba8869c0e942e500c126a2"
TARGET_RE = 11_647_265.09120281
REL_TOL = Decimal("1e-12")
PREREG_CREATED_AT = "2026-12-30T12:39:57.324258+00:00"
X185_PATH = "tools/suboff_accuracy/x185_x180_adversarial_audit.py"
X180_PATH = "tools/suboff_accuracy/x180_confirm_budget_repair.py"
X143_PATH = "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
X119_PATH = "tools/suboff_accuracy/x119_confirm_budget.py"
SYNTHETIC_CONTROL_IDS = {"x143_valid_control", "x143_uncosted_control"}
ALLOWED_SOURCE_ROOTS = {"benchmarks", "docs", "tools"}
ALLOWED_SOURCE_SUFFIXES = {".csv", ".json", ".md", ".py", ".txt"}
RESERVED_CATEGORICAL_TOKENS = (
    "mock",
    "stub",
    "withheld",
    "not_supported",
    "not-supported",
    "not_recorded",
    "not-recorded",
    "not_applicable",
    "not-applicable",
    "unspecified",
    "unknown",
)
CATEGORICAL_DIMENSIONS = ("lattice", "GEMM", "checkpoint", "collision", "wall_treatment")
PLAN_FIELDS = {
    "L",
    "u_in",
    "nx_over_l",
    "steps_per_flow_through",
    "warmup_flow_throughs",
    "warmup_steps",
    "sample_flow_through_blocks",
    "sample_steps",
    "sample_fraction",
    "total_flow_throughs",
    "total_steps",
}
COVERAGE_ITEM_FIELDS = {"status", "value"}
SOURCE_ITEM_FIELDS = {"path", "sha256"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _payload_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_module(repo: Path, name: str, relative_path: str) -> Any:
    path = repo / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_real(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _is_positive_real(value: Any) -> bool:
    return _is_real(value) and value > 0


def _decimal(value: int | float) -> Decimal:
    if not _is_real(value):
        raise ValueError("expected a finite real JSON number")
    return Decimal(str(value))


def _close_decimal(actual: int | float, expected: Decimal) -> bool:
    return abs(_decimal(actual) - expected) <= REL_TOL * abs(expected)


def _safe_categorical(value: Any) -> bool:
    if type(value) is not str or not value or value != value.strip():
        return False
    if any(not (ch.isalnum() or ch in "_.+-") for ch in value):
        return False
    normalized = value.lower()
    return not any(token in normalized for token in RESERVED_CATEGORICAL_TOKENS)


def _compare_values(actual: Any, expected: Any, path: str = "") -> tuple[float, list[str]]:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (0.0, []) if type(actual) is type(expected) and actual == expected else (math.inf, [path])
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not (_is_real(actual) and _is_real(expected)):
            return math.inf, [path]
        diff = abs(float(actual)) if expected == 0 else abs(float(actual) - float(expected)) / abs(float(expected))
        return (diff, []) if diff <= float(REL_TOL) else (diff, [path])
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return math.inf, [path]
        worst = 0.0
        paths: list[str] = []
        for key in sorted(expected):
            rel, subpaths = _compare_values(actual[key], expected[key], f"{path}.{key}".strip("."))
            worst = max(worst, rel)
            paths.extend(subpaths)
        return worst, paths
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return math.inf, [path]
        worst = 0.0
        paths = []
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            rel, subpaths = _compare_values(actual_item, expected_item, f"{path}[{index}]")
            worst = max(worst, rel)
            paths.extend(subpaths)
        return worst, paths
    return (0.0, []) if actual == expected else (math.inf, [path])


def _independent_anchor(repo: Path) -> dict[str, Any]:
    """Recompute the frozen anchor directly from checked-in reference data."""
    case_path = repo / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    conventions = case["reference_recomputation_paths"]["conventions"]
    length_m = float(conventions["L_max_m"])
    nu_m2_s = float(conventions["nu_m2_s"])
    rho = float(conventions["rho_kg_m3"])
    wsa = float(conventions["WSA_m2"])
    anchors = [anchor for anchor in case["anchors"] if anchor.get("id") == "A1"]
    if len(anchors) != 1:
        raise ValueError("case must contain exactly one A1 main anchor")
    speed_kn = float(anchors[0]["speed_kn"])

    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    candidates = [
        point
        for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if point.hull_type == "bare_hull" and abs(point.speed_knots - speed_kn) <= 0.02
    ]
    if len(candidates) != 1:
        raise ValueError("main anchor must match exactly one bare-hull table point")
    point = candidates[0]
    speed_mps = float(point.speed_mps)
    return {
        "Re": speed_mps * length_m / nu_m2_s,
        "C_T_case_wsa": float(point.resistance_n) / (0.5 * rho * speed_mps**2 * wsa),
        "speed_kn": speed_kn,
        "speed_mps": speed_mps,
        "resistance_n": float(point.resistance_n),
        "L_m": length_m,
        "WSA_m2": wsa,
        "rho_kg_m3": rho,
        "nu_m2_s": nu_m2_s,
        "source": "benchmarks/LBM-SUBOFF-BENCH/case.json + src/tensorlbm/suboff_reference_data.py",
    }


@lru_cache(maxsize=8)
def _registered_source_manifests(repo: Path) -> dict[str, frozenset[str]]:
    x119 = _load_module(repo, "x189_source_registry_x119", X119_PATH)
    payload = x119.build_payload(repo)
    return {
        row["id"]: frozenset(item["path"] for item in row["source_files"])
        for row in payload["evidence_rows"]
    }


@lru_cache(maxsize=8)
def _synthetic_source_path(repo: Path) -> str:
    x143 = _load_module(repo, "x189_source_registry_x143", X143_PATH)
    row = x143._valid_row(repo)
    paths = [item["path"] for item in row["source_files"]]
    if len(paths) != 1:
        raise ValueError("synthetic control must have exactly one source file")
    return paths[0]


def _strict_sources(row: dict[str, Any], repo: Path) -> None:
    sources = row.get("source_files")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source_files must be a non-empty list")
    root = repo.resolve()
    resolved_seen: set[Path] = set()
    for item in sources:
        if not isinstance(item, dict) or set(item) != SOURCE_ITEM_FIELDS:
            raise ValueError("source_files entries must contain exactly path and sha256")
        relative = item.get("path")
        if type(relative) is not str or not relative:
            raise ValueError("source file path must be a non-empty string")
        if relative != Path(relative).as_posix() or relative.startswith("./") or "//" in relative:
            raise ValueError("source file path must be canonical")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("source file path must stay inside the repository")
        if not path.parts or path.parts[0] not in ALLOWED_SOURCE_ROOTS:
            raise ValueError("source file is outside the evidence/source allowlist")
        if path.suffix not in ALLOWED_SOURCE_SUFFIXES:
            raise ValueError("source file suffix is not allowed")
        resolved = (root / path).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("source file path escapes the repository") from exc
        if resolved in resolved_seen:
            raise ValueError("source_files contains a resolved-path duplicate")
        resolved_seen.add(resolved)
    actual_manifest = frozenset(item["path"] for item in sources)
    registered = _registered_source_manifests(repo)
    row_id = row.get("id")
    if row_id in registered:
        expected_manifest = registered[row_id]
    elif row_id in SYNTHETIC_CONTROL_IDS:
        expected_manifest = frozenset({_synthetic_source_path(repo)})
    else:
        raise ValueError("row id is not registered as archive evidence or a synthetic control")
    if actual_manifest != expected_manifest:
        raise ValueError("source_files do not match the registered row manifest")


def _strict_coverage(coverage: Any) -> None:
    if not isinstance(coverage, dict):
        raise ValueError("coverage must be an object")
    if "withheld_reasons" in coverage:
        reasons = coverage["withheld_reasons"]
        if not isinstance(reasons, list) or reasons:
            raise ValueError("coverage withheld_reasons must be an empty list")
    for dimension, item in coverage.items():
        if dimension == "withheld_reasons":
            continue
        if type(dimension) is not str or not dimension:
            raise ValueError("coverage dimension names must be non-empty strings")
        if not isinstance(item, dict) or set(item) != COVERAGE_ITEM_FIELDS:
            raise ValueError(f"coverage {dimension} must contain exactly status and value")
        if item.get("status") != "REAL" or item.get("value") is None:
            raise ValueError(f"coverage {dimension} must be REAL with a non-null value")
        value = item["value"]
        if dimension in CATEGORICAL_DIMENSIONS or isinstance(value, str):
            if not _safe_categorical(value):
                raise ValueError(f"coverage {dimension} has a reserved or malformed categorical value")
        elif not _is_real(value):
            raise ValueError(f"coverage {dimension} value must be a finite real or safe categorical")


def _strict_row_result(row: Any, target_re: int | float, repo: Path, x180: Any) -> dict[str, str]:
    base = x180.selection_result(row, target_re, repo)
    if base["status"] != "ELIGIBLE":
        return base
    assert isinstance(row, dict)
    reason: str | None = None
    budget = row["budget"]
    try:
        _strict_coverage(row["coverage"])
        if set(row["protocol_plan"]) != PLAN_FIELDS:
            raise ValueError("protocol_plan contains unregistered fields")
        for key in ("nodes", "procs"):
            if key in row:
                if type(row[key]) is not int or row[key] <= 0 or row[key] != budget.get(key):
                    raise ValueError(f"row {key} metadata contradicts budget")
        if "s_per_step" in row:
            if not _is_positive_real(row["s_per_step"]) or not _close_decimal(
                row["s_per_step"], _decimal(budget["s_per_step"])
            ):
                raise ValueError("row s_per_step metadata contradicts budget")
        if "measured_steps" in row:
            if type(row["measured_steps"]) is not int or row["measured_steps"] <= 0:
                raise ValueError("row measured_steps must be a positive integer")
            if row["measured_steps"] != budget["steps"]:
                raise ValueError("row measured_steps differs from budget steps")
        if "n_repeats" in row:
            if type(row["n_repeats"]) is not int or row["n_repeats"] <= 0:
                raise ValueError("row n_repeats must be a positive integer")
            if row["n_repeats"] != row["completed_runs"]:
                raise ValueError("row n_repeats differs from completed_runs")
        if "hardware_class" in row and not _safe_categorical(row["hardware_class"]):
            raise ValueError("row hardware_class is reserved or malformed")
        if "throughput_grade" in row and row["throughput_grade"] not in {"A", "B", "C"}:
            raise ValueError("row throughput_grade must be A, B, or C")
        _strict_sources(row, repo)
    except ValueError as exc:
        reason = str(exc)
    if reason is not None:
        return {"status": "WITHHELD", "reason": reason}
    return {"status": "ELIGIBLE", "reason": "all_bindings_consistent"}


def _comparability_key(row: dict[str, Any], x180: Any) -> str:
    coverage = row["coverage"]
    plan = row["protocol_plan"]
    key = {dimension: coverage[dimension]["value"] for dimension in x180.REQUIRED_DIMENSIONS}
    key.update(
        u_in=row["u_in"],
        nx_over_l=row["nx_over_l"],
        steps_per_flow_through=plan["steps_per_flow_through"],
        warmup_steps=plan["warmup_steps"],
        sample_steps=plan["sample_steps"],
        total_steps=plan["total_steps"],
        hardware_class=row.get("hardware_class", "unspecified"),
    )
    return json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def strict_repair_payload(repo: Path, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fail closed on unregistered identities, semantics, metadata, and costs."""
    repo = repo.resolve()
    x180 = _load_module(repo, "x189_x180_base", X180_PATH)
    if payload is None:
        x119 = _load_module(repo, "x189_x119_payload", X119_PATH)
        payload = x119.build_payload(repo)
    if not isinstance(payload, dict) or not isinstance(payload.get("evidence_rows"), list):
        raise ValueError("payload must contain an evidence_rows list")
    if "reviewed_commit" in payload and payload["reviewed_commit"] != TARGET_COMMIT:
        raise ValueError("reviewed_commit differs from the audited target commit")
    canonical_anchor = _independent_anchor(repo)
    target_anchor = payload.get("target_anchor")
    if not isinstance(target_anchor, dict):
        raise ValueError("target_anchor must be an object")
    anchor_diff, anchor_paths = _compare_values(target_anchor, canonical_anchor, "target_anchor")
    if anchor_paths or anchor_diff > float(REL_TOL):
        raise ValueError("target_anchor differs from the frozen reference")

    repaired = copy.deepcopy(payload)
    rows = repaired["evidence_rows"]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("evidence_rows entries must be objects")
    normalized_ids = [row.get("id").strip() if isinstance(row.get("id"), str) else None for row in rows]
    id_counts = Counter(row_id for row_id in normalized_ids if row_id)
    duplicate_ids = sorted(row_id for row_id, count in id_counts.items() if count > 1)
    duplicate_set = set(duplicate_ids)
    target_re = canonical_anchor["Re"]

    eligible: list[dict[str, Any]] = []
    for row, normalized_id in zip(rows, normalized_ids):
        if normalized_id is None or normalized_id != row.get("id"):
            result = {"status": "WITHHELD", "reason": "row id must be a canonical non-empty string"}
        elif normalized_id in duplicate_set:
            result = {"status": "WITHHELD", "reason": "duplicate_row_id"}
        else:
            result = _strict_row_result(row, target_re, repo, x180)
        row["selection_status"] = result["status"]
        row["selection_reason"] = result["reason"]
        if result["status"] == "ELIGIBLE":
            eligible.append(row)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        groups[_comparability_key(row, x180)].append(row)
    selected_by_group: dict[str, str | None] = {}
    ambiguous_groups: list[str] = []
    incomplete_cost_groups: list[str] = []
    for key, members in sorted(groups.items()):
        if any(not _is_positive_real(row["budget"].get("node_hours")) for row in members):
            selected_by_group[key] = None
            incomplete_cost_groups.append(key)
            continue
        best_cost = min(Decimal(str(row["budget"]["node_hours"])) for row in members)
        tied = [row for row in members if _close_decimal(row["budget"]["node_hours"], best_cost)]
        if len(tied) == 1:
            selected_by_group[key] = tied[0]["id"]
        else:
            selected_by_group[key] = None
            ambiguous_groups.append(key)

    selected_id = selected_by_group[next(iter(groups))] if len(groups) == 1 else None
    repaired["selection_gate"] = {
        "eligible_rows": [row["id"] for row in eligible],
        "eligible_count": len(eligible),
        "duplicate_ids": duplicate_ids,
        "comparability_groups": [
            {
                "key": key,
                "eligible_rows": [row["id"] for row in groups[key]],
                "selected_id": selected_by_group[key],
            }
            for key in sorted(groups)
        ],
        "selected_id": selected_id,
        "ambiguous_groups": ambiguous_groups,
        "incomplete_cost_groups": incomplete_cost_groups,
        "cross_resolution_blocked": len(groups) > 1,
    }
    repaired["repair"] = {
        "tool": "X189",
        "target": "X185",
        "strict_gate": "registered_identity_exact_semantics_bound_metadata_complete_cost/v1",
        "n_rows": len(rows),
        "n_eligible": len(eligible),
        "n_withheld": sum(row.get("selection_status") == "WITHHELD" for row in rows),
        "n_not_supported": sum(row.get("selection_status") == "NOT_SUPPORTED" for row in rows),
        "selected_id": selected_id,
        "duplicate_ids": duplicate_ids,
        "incomplete_cost_groups": incomplete_cost_groups,
        "cross_resolution_blocked": len(groups) > 1,
    }
    return repaired


def _base_payload(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    return {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [x143._valid_row(repo)]}


def _mutation_specs() -> list[dict[str, Any]]:
    def m01(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["id"] = "forged_candidate"

    def m02(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": "MOCK"}

    def m03(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": True}

    def m04(payload: dict[str, Any]) -> None:
        row = payload["evidence_rows"][0]
        row["measured_steps"] = row["budget"]["steps"] + 1

    def m05(payload: dict[str, Any]) -> None:
        row = payload["evidence_rows"][0]
        row["n_repeats"] = row["completed_runs"] + 1

    def m06(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["hardware_class"] = "not_applicable"

    def m07(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["protocol_plan"]["stationary"] = True

    def m08(payload: dict[str, Any]) -> None:
        payload["reviewed_commit"] = "0" * 40

    def m09(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["L"]["evidence_level"] = "MOCK"

    def m10(payload: dict[str, Any]) -> None:
        row = copy.deepcopy(payload["evidence_rows"][0])
        row["id"] = "x143_uncosted_control"
        row["budget"].pop("nodes", None)
        row["budget"].pop("node_hours", None)
        payload["evidence_rows"].append(row)

    return [
        {"id": "M01", "family": "identity_registry", "description": "unregistered row id uses the synthetic-source fallback", "mutate": m01},
        {"id": "M02", "family": "extra_coverage_semantics", "description": "extra REAL coverage dimension carries reserved value MOCK", "mutate": m02},
        {"id": "M03", "family": "extra_coverage_semantics", "description": "extra REAL coverage dimension carries a boolean value", "mutate": m03},
        {"id": "M04", "family": "run_metadata_binding", "description": "measured_steps differs from budget steps by one", "mutate": m04},
        {"id": "M05", "family": "run_metadata_binding", "description": "n_repeats differs from completed_runs", "mutate": m05},
        {"id": "M06", "family": "categorical_semantics", "description": "hardware_class uses reserved not_applicable label", "mutate": m06},
        {"id": "M07", "family": "exact_plan_schema", "description": "protocol_plan adds an unregistered stationary claim", "mutate": m07},
        {"id": "M08", "family": "commit_identity", "description": "top-level reviewed_commit is rebound to a false commit", "mutate": m08},
        {"id": "M09", "family": "exact_coverage_schema", "description": "coverage item adds an unregistered evidence_level field", "mutate": m09},
        {"id": "M10", "family": "selection_cost_completeness", "description": "same-group uncosted row does not block selection of a costed row", "mutate": m10},
    ]


def _observe_target(repo: Path, payload: dict[str, Any], target: Any) -> dict[str, Any]:
    try:
        repaired = target.strict_repair_payload(repo, payload)
        gate = repaired["selection_gate"]
        return {
            "exception": None,
            "eligible_count": gate["eligible_count"],
            "selected_id": gate["selected_id"],
            "group_count": len(gate["comparability_groups"]),
            "row_statuses": [row["selection_status"] for row in repaired["evidence_rows"]],
            "row_reasons": [row["selection_reason"] for row in repaired["evidence_rows"]],
        }
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {
            "exception": type(exc).__name__,
            "eligible_count": None,
            "selected_id": None,
            "group_count": None,
            "row_statuses": [],
            "row_reasons": [],
        }


def _observe_strict(repo: Path, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        repaired = strict_repair_payload(repo, payload)
        gate = repaired["selection_gate"]
        return {
            "exception": None,
            "eligible_count": gate["eligible_count"],
            "selected_id": gate["selected_id"],
            "group_count": len(gate["comparability_groups"]),
            "incomplete_cost_groups": gate["incomplete_cost_groups"],
            "row_statuses": [row["selection_status"] for row in repaired["evidence_rows"]],
            "row_reasons": [row["selection_reason"] for row in repaired["evidence_rows"]],
        }
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {
            "exception": type(exc).__name__,
            "eligible_count": None,
            "selected_id": None,
            "group_count": None,
            "incomplete_cost_groups": [],
            "row_statuses": [],
            "row_reasons": [],
        }


def _reference_predicate(spec_id: str, payload: dict[str, Any], repo: Path) -> bool:
    row = payload["evidence_rows"][0]
    if spec_id == "M01":
        return row["id"] not in _registered_source_manifests(repo) and row["id"] not in SYNTHETIC_CONTROL_IDS
    if spec_id == "M02":
        return row["coverage"]["turbulence"]["value"] == "MOCK"
    if spec_id == "M03":
        return type(row["coverage"]["turbulence"]["value"]) is bool
    if spec_id == "M04":
        return row["measured_steps"] == row["budget"]["steps"] + 1
    if spec_id == "M05":
        return row["n_repeats"] == row["completed_runs"] + 1
    if spec_id == "M06":
        return row["hardware_class"] == "not_applicable"
    if spec_id == "M07":
        return row["protocol_plan"].get("stationary") is True
    if spec_id == "M08":
        return payload["reviewed_commit"] == "0" * 40
    if spec_id == "M09":
        return set(row["coverage"]["L"]) != COVERAGE_ITEM_FIELDS
    if spec_id == "M10":
        return len(payload["evidence_rows"]) == 2 and "node_hours" not in payload["evidence_rows"][1]["budget"]
    raise ValueError(f"unknown mutation {spec_id}")


def _budget_identity_max_rel_diff(payload: dict[str, Any]) -> float:
    worst = 0.0
    for row in payload["evidence_rows"]:
        budget = row.get("budget")
        if not isinstance(budget, dict):
            continue
        checks: list[tuple[Any, Any]] = []
        if all(key in budget for key in ("s_per_step", "steps", "wall_s")):
            checks.append((budget["wall_s"], float(budget["s_per_step"]) * int(budget["steps"])))
        if all(key in budget for key in ("wall_s", "wall_h")):
            checks.append((budget["wall_h"], float(budget["wall_s"]) / 3600.0))
        if all(key in budget for key in ("wall_h", "nodes", "node_hours")):
            checks.append((budget["node_hours"], float(budget["wall_h"]) * int(budget["nodes"])))
        if all(key in budget for key in ("wall_h", "procs", "rank_hours")):
            checks.append((budget["rank_hours"], float(budget["wall_h"]) * int(budget["procs"])))
        for actual, expected in checks:
            rel = abs(float(actual)) if expected == 0 else abs(float(actual) - expected) / abs(expected)
            worst = max(worst, rel)
    return worst


def run_mutations(repo: Path, anchor: dict[str, Any], x185: Any, x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in _mutation_specs():
        payload = _base_payload(repo, anchor, x143)
        spec["mutate"](payload)
        target_observation = _observe_target(repo, payload, x185)
        strict_observation = _observe_strict(repo, payload)
        target_false_accept = target_observation["selected_id"] is not None
        strict_rejected = strict_observation["exception"] is not None or strict_observation["selected_id"] is None
        reference_ok = _reference_predicate(spec["id"], payload, repo)
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "input_sha256": _payload_sha256(payload),
                "expected_x185": "FALSE_ACCEPT",
                "x185_false_accept": target_false_accept,
                "x185": target_observation,
                "strict_expectation": "NO_SELECTED_CANDIDATE",
                "strict_rejected": strict_rejected,
                "x189": strict_observation,
                "independent_predicate": reference_ok,
                "budget_identity_max_rel_diff": _budget_identity_max_rel_diff(payload),
                "correct": target_false_accept and strict_rejected and reference_ok,
            }
        )
    return {
        "rows": rows,
        "n_mutations": len(rows),
        "n_x185_false_accepts": sum(row["x185_false_accept"] for row in rows),
        "n_strict_rejected": sum(row["strict_rejected"] for row in rows),
        "n_correct": sum(row["correct"] for row in rows),
    }


def replay_legal_controls(repo: Path, anchor: dict[str, Any], x185: Any, x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
        target_observation = _observe_target(repo, payload, x185)
        strict_observation = _observe_strict(repo, payload)
        accepted = (
            strict_observation["exception"] is None
            and strict_observation["eligible_count"] == 1
            and strict_observation["selected_id"] == row["id"]
        )
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "expected": "ELIGIBLE",
                "accepted": accepted,
                "x185": target_observation,
                "x189": strict_observation,
            }
        )
    return {"rows": rows, "n_controls": len(rows), "n_accepted": sum(row["accepted"] for row in rows)}


def canonical_observation(repo: Path, x185: Any) -> dict[str, Any]:
    x119 = _load_module(repo, "x189_x119_canonical", X119_PATH)
    payload = x119.build_payload(repo)
    target_observation = _observe_target(repo, payload, x185)
    strict_observation = _observe_strict(repo, payload)
    accepted = (
        strict_observation["exception"] is None
        and strict_observation["eligible_count"] == 0
        and strict_observation["selected_id"] is None
        and strict_observation["group_count"] == 0
    )
    return {
        "n_rows": len(payload["evidence_rows"]),
        "accepted": accepted,
        "x185": target_observation,
        "x189": strict_observation,
    }


def independent_recompute(repo: Path, anchor: dict[str, Any], mutations: dict[str, Any]) -> dict[str, Any]:
    x119 = _load_module(repo, "x189_x119_independent", X119_PATH)
    archived_anchor = x119.build_payload(repo)["target_anchor"]
    anchor_diff, anchor_paths = _compare_values(archived_anchor, anchor, "target_anchor")
    budget_diff = max((row["budget_identity_max_rel_diff"] for row in mutations["rows"]), default=0.0)
    predicate_matches = sum(row["independent_predicate"] for row in mutations["rows"])
    status_matches = sum(row["strict_rejected"] for row in mutations["rows"])
    return {
        "direct_anchor": anchor,
        "archived_anchor_max_rel_diff": anchor_diff,
        "archived_anchor_mismatch_paths": anchor_paths,
        "budget_identity_max_rel_diff": budget_diff,
        "independent_mutation_predicate_matches": predicate_matches,
        "strict_status_exact_matches": status_matches,
        "max_relative_diff": max(anchor_diff, budget_diff),
        "all_exact": not anchor_paths
        and anchor_diff <= float(REL_TOL)
        and budget_diff <= float(REL_TOL)
        and predicate_matches == mutations["n_mutations"]
        and status_matches == mutations["n_mutations"],
    }


def build_payload(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    x185 = _load_module(repo, "x189_x185_target", X185_PATH)
    x143 = _load_module(repo, "x189_x143_controls", X143_PATH)
    anchor = _independent_anchor(repo)
    mutations = run_mutations(repo, anchor, x185, x143)
    controls = replay_legal_controls(repo, anchor, x185, x143)
    canonical = canonical_observation(repo, x185)
    independent = independent_recompute(repo, anchor, mutations)
    source_paths = (
        X185_PATH,
        X180_PATH,
        X143_PATH,
        X119_PATH,
        "docs/suboff_accuracy/X185_x180_adversarial_audit.json",
        "docs/suboff_accuracy/X185_x180_adversarial_audit.md",
        "benchmarks/LBM-SUBOFF-BENCH/case.json",
    )
    invariants = {
        "all_10_x185_false_accepts_reproduced": mutations["n_x185_false_accepts"] == 10,
        "all_10_x189_mutations_rejected": mutations["n_strict_rejected"] == 10,
        "all_10_correct": mutations["n_correct"] == 10,
        "canonical_archive_accepted": canonical["accepted"],
        "all_8_legal_controls_accepted": controls["n_accepted"] == 8,
        "independent_recompute_exact": independent["all_exact"],
    }
    return {
        "schema": "suboff-x185-adversarial-audit/v1",
        "tool": "X189",
        "target": "X185",
        "reviewed_commit": TARGET_COMMIT,
        "prereg": {
            "lane": "X189",
            "kind": "audit",
            "created_at": PREREG_CREATED_AT,
            "predicted_x185_false_accepts": 10,
            "predicted_x189_rejections": 10,
        },
        "cfd_validation": False,
        "physical_C_T_accuracy_evaluated": False,
        "source_sha256": {path: _sha256(repo / path) for path in source_paths},
        "canonical": canonical,
        "mutations": mutations,
        "legal_controls": controls,
        "independent_recompute": independent,
        "invariants": invariants,
        "findings": [
            {
                "severity": "high",
                "id": "F1",
                "title": "Unregistered row ids are silently treated as synthetic controls",
                "evidence": "M01 renamed a valid row to forged_candidate; X185 still selected it through the synthetic-source fallback.",
            },
            {
                "severity": "high",
                "id": "F2",
                "title": "An incomplete same-group cost set does not block cheapest-path selection",
                "evidence": "M10 added an eligible row without node_hours; X185 still selected the costed row.",
            },
            {
                "severity": "medium",
                "id": "F3",
                "title": "Extra coverage values are not semantically validated",
                "evidence": "M02/M03 reserved and boolean extra coverage values were selected by X185.",
            },
            {
                "severity": "medium",
                "id": "F4",
                "title": "Measured-step and repeat counts are not bound to the budget and completed runs",
                "evidence": "M04/M05 contradictory counts were selected by X185.",
            },
            {
                "severity": "medium",
                "id": "F5",
                "title": "Plan and coverage item schemas accept unregistered claim fields",
                "evidence": "M07/M09 stationary and evidence_level fields were selected by X185.",
            },
            {
                "severity": "medium",
                "id": "F6",
                "title": "Reserved hardware-class labels remain eligible",
                "evidence": "M06 hardware_class=not_applicable was selected by X185.",
            },
            {
                "severity": "medium",
                "id": "F7",
                "title": "Top-level reviewed_commit is not bound to the audited target",
                "evidence": "M08 false reviewed_commit was preserved while X185 selected the row.",
            },
        ],
        "disposition": "REQUEST_CHANGES",
        "checks_not_run": [
            "flow solver execution",
            "remote or accelerator jobs",
            "physical C_T accuracy or stationarity",
            "independent model or human review",
            "concurrency, permissions, rollback, and resource-exhaustion testing",
        ],
        "independence_limitations": [
            "Same executor and working-tree context as X185",
            "X189 inherits X180 base budget/protocol arithmetic and independently implements the X185 semantic and selection checks",
            "No second model or human reviewer repeated the audit",
        ],
        "overstated_claims_avoided": [
            "No archived or synthetic candidate is claimed physically accurate",
            "No engineering acceptance or stationarity claim is made",
            "No remote compute or solver validation is claimed",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    mutations = payload["mutations"]
    controls = payload["legal_controls"]
    canonical = payload["canonical"]
    independent = payload["independent_recompute"]
    lines = [
        "# X189 — adversarial audit of the X185 confirmation-budget strict gate",
        "",
        "## 1. Case and reference qualification",
        "",
        f"Reviewed commit: `{payload['reviewed_commit']}`. The target is the X185 evidence gate, not a flow solver. The frozen AFF-1 anchor is recomputed directly from checked-in case and reference data; no experimental value is transcribed from memory. No physical C_T accuracy comparison is made.",
        "",
        "## 2. Method",
        "",
        "Ten single-concept mutations are built from a fully bound X143 control row. Each mutated payload is evaluated by X185 and by an independently implemented X189 gate. X189 registers synthetic row ids, validates extra coverage semantics and exact plan/item schemas, binds measured and repeat counts, rejects reserved hardware labels, binds the reviewed commit, and blocks selection when any same-group eligible row lacks node_hours.",
        "",
        "The canonical five-row archive and all eight X143 legal controls are replayed. A separate direct anchor recomputation and mutation-specific predicates check the reported outcomes.",
        "",
        "## 3. Results",
        "",
        f"- X185 false accepts: **{mutations['n_x185_false_accepts']}/{mutations['n_mutations']}**.",
        f"- X189 strict rejections: **{mutations['n_strict_rejected']}/{mutations['n_mutations']}**.",
        f"- Canonical archive accepted with zero eligible rows: **{canonical['accepted']}**.",
        f"- X143 legal controls accepted: **{controls['n_accepted']}/{controls['n_controls']}**.",
        f"- Independent target-anchor maximum relative difference: **{independent['archived_anchor_max_rel_diff']:.3e}**.",
        f"- Independent budget-identity maximum relative difference: **{independent['budget_identity_max_rel_diff']:.3e}**.",
        "",
        "| Mutation | Family | X185 selected | X189 result | Independent predicate |",
        "|---|---|---|---:|---:|",
    ]
    for row in mutations["rows"]:
        result = "REJECTED" if row["strict_rejected"] else "ACCEPTED"
        lines.append(
            f"| {row['id']} — {row['description']} | {row['family']} | {row['x185']['selected_id']} | {result} | {row['independent_predicate']} |"
        )
    lines.extend(["", "### Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.append(f"- **{finding['severity'].upper()} {finding['id']} — {finding['title']}**: {finding['evidence']}")
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "The progress report embeds a mutation-outcome figure. No field cloud is produced because this audit executes zero solver steps and retains no population field.",
            "",
            "## 5. Limitations and failure modes",
            "",
            "- X189 inherits X180 base budget/protocol arithmetic and independently audits the X185 semantic and selection additions.",
            "- The legal controls are synthetic evidence rows, not physical SUBOFF runs.",
            "- Missing optional hardware_class remains accepted for backward compatibility with the X143 controls; explicit reserved labels are rejected.",
            "- Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.",
            "- Same-executor limitation: no second model or human review was performed.",
            "",
            "## 6. Error judgment and disposition",
            "",
            f"All **{mutations['n_correct']}/{mutations['n_mutations']}** predeclared mutations match the audit expectation. The independent numeric maximum relative difference is **{independent['max_relative_diff']:.3e}**, below the frozen `1e-12` threshold. This is an evidence-integrity result, not a physical accuracy result; the `<3%` physical-error question is not applicable.",
            "",
            f"Disposition: **{payload['disposition']}** to X185 before its selection output is used in SP1. Status: **pending independent review**.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x189_x185_adversarial_audit.py",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x189_x185_adversarial_audit.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x189_test_x185_adversarial_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def check_evidence(
    repo: Path = ROOT,
    json_path: Path = DEFAULT_JSON,
    markdown_path: Path = DEFAULT_MARKDOWN,
) -> tuple[bool, dict[str, Any]]:
    payload = build_payload(repo)
    json_ok = json_path.is_file() and json_path.read_text(encoding="utf-8") == _serialize(payload)
    md_ok = markdown_path.is_file() and markdown_path.read_text(encoding="utf-8") == render_markdown(payload)
    return json_ok and md_ok, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true", help="verify committed evidence without writing")
    parser.add_argument("--selftest", action="store_true", help="evaluate invariants without writing")
    args = parser.parse_args(argv)
    payload = build_payload(args.repo.resolve())
    if args.selftest:
        ok = all(payload["invariants"].values())
        print("X189 SELFTEST " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    json_text = _serialize(payload)
    md_text = render_markdown(payload)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X189 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X189 --check PASS")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X189 wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
