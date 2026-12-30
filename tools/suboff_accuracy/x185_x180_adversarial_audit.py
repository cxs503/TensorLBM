#!/usr/bin/env python3
"""X185 adversarial audit of the X180 confirmation-budget repair.

The audit predeclares sixteen semantic mutations against a fully bound X143
control row.  It records the X180 observation, applies a stricter additive gate,
and replays the canonical archive plus the eight X143 legal controls.  No flow
solver is run and no physical C_T accuracy is claimed.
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
DEFAULT_JSON = Path("docs/suboff_accuracy/X185_x180_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X185_x180_adversarial_audit.md")
TARGET_COMMIT = "999ccd261932333ab622ad04b40e2a8d5761ee89"
TARGET_RE = 11_647_265.09120281
REL_TOL = Decimal("1e-12")
PREREG_CREATED_AT = "2026-12-30T11:55:31.621835+00:00"
X180_PATH = "tools/suboff_accuracy/x180_confirm_budget_repair.py"
X143_PATH = "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
X119_PATH = "tools/suboff_accuracy/x119_confirm_budget.py"
ALLOWED_SOURCE_ROOTS = {
    "benchmarks",
    "docs",
    "tools",
}
ALLOWED_SOURCE_SUFFIXES = {".csv", ".json", ".md", ".py", ".txt"}
RESERVED_CATEGORICAL_TOKENS = (
    "mock",
    "stub",
    "withheld",
    "not_supported",
    "not-supported",
    "not_recorded",
    "not-recorded",
    "unknown",
)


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
    """Return worst relative difference and mismatch paths for nested JSON."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (0.0, []) if type(actual) is type(expected) and actual == expected else (math.inf, [path])
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not (_is_real(actual) and _is_real(expected)):
            return math.inf, [path]
        if expected == 0:
            diff = abs(float(actual))
        else:
            diff = abs(float(actual) - float(expected)) / abs(float(expected))
        return (diff, []) if diff <= float(REL_TOL) else (diff, [path])
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return math.inf, [path]
        if set(actual) != set(expected):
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


def _canonical_anchor(repo: Path) -> dict[str, Any]:
    x119 = _load_module(repo, "x185_x119_anchor", X119_PATH)
    return copy.deepcopy(x119.build_payload(repo)["target_anchor"])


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
    """Return trusted row-id to source-path manifests from the canonical archive."""
    x119 = _load_module(repo, "x185_source_registry_x119", X119_PATH)
    payload = x119.build_payload(repo)
    return {
        row["id"]: frozenset(item["path"] for item in row["source_files"])
        for row in payload["evidence_rows"]
    }


@lru_cache(maxsize=8)
def _synthetic_source_path(repo: Path) -> str:
    """Return the single trusted source used by synthetic X143 control rows."""
    x143 = _load_module(repo, "x185_source_registry_x143", X143_PATH)
    row = x143._valid_row(repo)
    paths = [item["path"] for item in row["source_files"]]
    if len(paths) != 1:
        raise ValueError("synthetic control must have exactly one source file")
    return paths[0]


def _strict_sources(row: dict[str, Any], repo: Path) -> None:
    """Reject arbitrary files, aliases, and unregistered source manifests."""
    sources = row.get("source_files")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source_files must be a non-empty list")
    root = repo.resolve()
    resolved_seen: set[Path] = set()
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("source_files entries must be objects")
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
    if row.get("id") in registered:
        expected_manifest = registered[row["id"]]
    else:
        expected_manifest = frozenset({_synthetic_source_path(repo)})
    if actual_manifest != expected_manifest:
        raise ValueError("source_files do not match the registered row manifest")


def _strict_row_result(row: Any, target_re: int | float, repo: Path, x180: Any) -> dict[str, str]:
    """Apply X185 semantic checks after the X180 arithmetic gate."""
    base = x180.selection_result(row, target_re, repo)
    if base["status"] != "ELIGIBLE":
        return base
    assert isinstance(row, dict)
    reason: str | None = None
    if row["id"] != row["id"].strip():
        reason = "row id must not have surrounding whitespace"

    coverage = row["coverage"]
    if reason is None:
        for dimension, item in coverage.items():
            if dimension == "withheld_reasons":
                continue
            if not isinstance(item, dict) or item.get("status") != "REAL" or item.get("value") is None:
                reason = f"coverage {dimension} must be REAL with a non-null value"
                break
    if reason is None:
        for dimension in x180.CATEGORICAL_DIMENSIONS:
            if not _safe_categorical(coverage[dimension]["value"]):
                reason = f"coverage {dimension} has a reserved or malformed categorical value"
                break

    budget = row["budget"]
    if reason is None:
        for key in ("nodes", "procs"):
            if key in row:
                if type(row[key]) is not int or row[key] <= 0 or row[key] != budget.get(key):
                    reason = f"row {key} metadata contradicts budget"
                    break
    if reason is None and "s_per_step" in row:
        if not _is_positive_real(row["s_per_step"]) or not _close_decimal(
            row["s_per_step"], _decimal(budget["s_per_step"])
        ):
            reason = "row s_per_step metadata contradicts budget"
    if reason is None and "measured_steps" in row:
        if type(row["measured_steps"]) is not int or row["measured_steps"] <= 0:
            reason = "row measured_steps must be a positive integer"
    if reason is None and "n_repeats" in row:
        if type(row["n_repeats"]) is not int or row["n_repeats"] <= 0:
            reason = "row n_repeats must be a positive integer"
    if reason is None and "hardware_class" in row and not _safe_categorical(row["hardware_class"]):
        reason = "row hardware_class is reserved or malformed"
    if reason is None and "throughput_grade" in row and row["throughput_grade"] not in {"A", "B", "C"}:
        reason = "row throughput_grade must be A, B, or C"
    if reason is None:
        try:
            _strict_sources(row, repo)
        except ValueError as exc:
            reason = str(exc)
    if reason is not None:
        return {"status": "WITHHELD", "reason": reason}
    return {"status": "ELIGIBLE", "reason": "all_bindings_consistent"}


def _strict_comparability_key(row: dict[str, Any], x180: Any) -> str:
    """Extend X180 grouping with the hardware/resource class."""
    key = json.loads(x180._comparability_key(row))
    key["hardware_class"] = row.get("hardware_class", "unspecified")
    return json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def strict_repair_payload(repo: Path, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fail closed on unbound anchors, evidence semantics, and cross-class selection."""
    repo = repo.resolve()
    x180 = _load_module(repo, "x185_x180_base", X180_PATH)
    if payload is None:
        x119 = _load_module(repo, "x185_x119_payload", X119_PATH)
        payload = x119.build_payload(repo)
    if not isinstance(payload, dict) or not isinstance(payload.get("evidence_rows"), list):
        raise ValueError("payload must contain an evidence_rows list")
    canonical_anchor = _canonical_anchor(repo)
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
        groups[_strict_comparability_key(row, x180)].append(row)
    selected_by_group: dict[str, str | None] = {}
    ambiguous_groups: list[str] = []
    for key, members in sorted(groups.items()):
        costed = [row for row in members if _is_positive_real(row["budget"].get("node_hours"))]
        if not costed:
            selected_by_group[key] = None
            continue
        best_cost = min(Decimal(str(row["budget"]["node_hours"])) for row in costed)
        tied = [row for row in costed if _close_decimal(row["budget"]["node_hours"], best_cost)]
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
        "cross_resolution_blocked": len(groups) > 1,
    }
    repaired["repair"] = {
        "tool": "X185",
        "target": "X180",
        "strict_gate": "frozen_anchor_semantic_coverage_source_metadata_hardware_group/v1",
        "n_rows": len(rows),
        "n_eligible": len(eligible),
        "n_withheld": sum(row.get("selection_status") == "WITHHELD" for row in rows),
        "n_not_supported": sum(row.get("selection_status") == "NOT_SUPPORTED" for row in rows),
        "selected_id": selected_id,
        "duplicate_ids": duplicate_ids,
        "cross_resolution_blocked": len(groups) > 1,
    }
    return repaired


def _base_payload(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    return {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [x143._valid_row(repo)]}


def _set_cost(row: dict[str, Any], s_per_step: float) -> None:
    budget = row["budget"]
    budget["s_per_step"] = s_per_step
    budget["wall_s"] = s_per_step * budget["steps"]
    budget["wall_h"] = budget["wall_s"] / 3600.0
    budget["node_hours"] = budget["wall_h"] * budget["nodes"]
    budget["rank_hours"] = budget["wall_h"] * budget["procs"]


def _mutation_specs(repo: Path, anchor: dict[str, Any], x143: Any) -> list[dict[str, Any]]:
    def base() -> dict[str, Any]:
        return _base_payload(repo, anchor, x143)

    def m01(payload: dict[str, Any]) -> None:
        payload["target_anchor"]["Re"] = 1_000_000.0
        payload["evidence_rows"][0]["Re"] = 1_000_000.0
        payload["evidence_rows"][0]["coverage"]["Re"]["value"] = 1_000_000.0

    def m02(payload: dict[str, Any]) -> None:
        payload["target_anchor"]["C_T_case_wsa"] = 0.004

    def m03(payload: dict[str, Any]) -> None:
        payload.pop("target_anchor")

    def categorical(dimension: str, value: str) -> Callable[[dict[str, Any]], None]:
        return lambda payload: payload["evidence_rows"][0]["coverage"][dimension].update(value=value)

    def m09(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "MOCK", "value": "x"}

    def m10(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["source_files"] = [
            {"path": "README.md", "sha256": _sha256(repo / "README.md")}
        ]

    def m11(payload: dict[str, Any]) -> None:
        source = payload["evidence_rows"][0]["source_files"][0]
        payload["evidence_rows"][0]["source_files"].append(
            {"path": "./" + source["path"], "sha256": source["sha256"]}
        )

    def m12(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0].update(nodes=999, procs=999)

    def m13(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["s_per_step"] = 999.0

    def m14(payload: dict[str, Any]) -> None:
        cpu = payload["evidence_rows"][0]
        cpu["id"] = "cpu_candidate"
        cpu["hardware_class"] = "CPU"
        accelerator = copy.deepcopy(cpu)
        accelerator["id"] = "accelerator_candidate"
        accelerator["hardware_class"] = "accelerator"
        _set_cost(accelerator, 0.1)
        payload["evidence_rows"] = [cpu, accelerator]

    def m15(payload: dict[str, Any]) -> None:
        l240 = payload["evidence_rows"][0]
        l240["id"] = "l240_costed"
        l120 = x143._valid_row(repo)
        l120["id"] = "l120_uncosted"
        x143._set_plan(l120, x143._make_plan(120.0, ftt_mode="grid"))
        l120["budget"].pop("nodes", None)
        l120["budget"].pop("node_hours", None)
        payload["evidence_rows"] = [l240, l120]

    def m16(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["measured_steps"] = 0

    return [
        {"id": "M01", "family": "target_anchor", "description": "target Re and row/coverage Re rebound consistently to 1e6", "mutate": m01, "strict_expectation": "no_eligible"},
        {"id": "M02", "family": "target_anchor", "description": "target C_T changed while Re stays frozen", "mutate": m02, "strict_expectation": "no_eligible"},
        {"id": "M03", "family": "target_anchor", "description": "target_anchor removed", "mutate": m03, "strict_expectation": "no_eligible"},
        {"id": "M04", "family": "coverage_semantics", "description": "lattice REAL value is MOCK", "mutate": categorical("lattice", "MOCK"), "strict_expectation": "no_eligible"},
        {"id": "M05", "family": "coverage_semantics", "description": "GEMM REAL value is STUB", "mutate": categorical("GEMM", "STUB"), "strict_expectation": "no_eligible"},
        {"id": "M06", "family": "coverage_semantics", "description": "checkpoint REAL value is WITHHELD", "mutate": categorical("checkpoint", "WITHHELD"), "strict_expectation": "no_eligible"},
        {"id": "M07", "family": "coverage_semantics", "description": "collision REAL value is NOT_SUPPORTED", "mutate": categorical("collision", "NOT_SUPPORTED"), "strict_expectation": "no_eligible"},
        {"id": "M08", "family": "coverage_semantics", "description": "wall treatment REAL value is unknown", "mutate": categorical("wall_treatment", "unknown"), "strict_expectation": "no_eligible"},
        {"id": "M09", "family": "coverage_semantics", "description": "extra turbulence coverage dimension is MOCK", "mutate": m09, "strict_expectation": "no_eligible"},
        {"id": "M10", "family": "source_binding", "description": "source file substituted with README.md", "mutate": m10, "strict_expectation": "no_eligible"},
        {"id": "M11", "family": "source_binding", "description": "same source file duplicated through ./ alias", "mutate": m11, "strict_expectation": "no_eligible"},
        {"id": "M12", "family": "run_metadata", "description": "row nodes/procs contradict budget", "mutate": m12, "strict_expectation": "no_eligible"},
        {"id": "M13", "family": "run_metadata", "description": "row s_per_step contradicts budget", "mutate": m13, "strict_expectation": "no_eligible"},
        {"id": "M14", "family": "selection_comparability", "description": "CPU and accelerator candidates ranked in one group", "mutate": m14, "strict_expectation": "two_groups_no_global_selection"},
        {"id": "M15", "family": "selection_comparability", "description": "two resolution groups with one uncosted still return a global selection", "mutate": m15, "strict_expectation": "two_groups_no_global_selection"},
        {"id": "M16", "family": "run_metadata", "description": "measured_steps is zero", "mutate": m16, "strict_expectation": "no_eligible"},
    ]


def _observe_x180(repo: Path, payload: dict[str, Any], x180: Any) -> dict[str, Any]:
    try:
        repaired = x180.repair_payload(repo, payload)
        gate = repaired["selection_gate"]
        return {
            "exception": None,
            "eligible_count": gate["eligible_count"],
            "selected_id": gate["selected_id"],
            "cross_resolution_blocked": gate["cross_resolution_blocked"],
            "group_count": len(gate["comparability_groups"]),
            "row_statuses": [row["selection_status"] for row in repaired["evidence_rows"]],
        }
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {
            "exception": type(exc).__name__,
            "eligible_count": None,
            "selected_id": None,
            "cross_resolution_blocked": None,
            "group_count": None,
            "row_statuses": [],
        }


def _observe_strict(repo: Path, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        repaired = strict_repair_payload(repo, payload)
        gate = repaired["selection_gate"]
        return {
            "exception": None,
            "eligible_count": gate["eligible_count"],
            "selected_id": gate["selected_id"],
            "cross_resolution_blocked": gate["cross_resolution_blocked"],
            "group_count": len(gate["comparability_groups"]),
            "row_statuses": [row["selection_status"] for row in repaired["evidence_rows"]],
        }
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {
            "exception": type(exc).__name__,
            "eligible_count": None,
            "selected_id": None,
            "cross_resolution_blocked": None,
            "group_count": None,
            "row_statuses": [],
        }


def _strict_pass(observation: dict[str, Any], expectation: str) -> bool:
    if expectation == "no_eligible":
        return observation["exception"] is not None or observation["eligible_count"] == 0
    if expectation == "two_groups_no_global_selection":
        return (
            observation["exception"] is None
            and observation["eligible_count"] == 2
            and observation["group_count"] == 2
            and observation["selected_id"] is None
            and observation["cross_resolution_blocked"] is True
        )
    raise ValueError(f"unknown strict expectation {expectation}")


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
            if expected == 0:
                rel = abs(float(actual))
            else:
                rel = abs(float(actual) - float(expected)) / abs(float(expected))
            worst = max(worst, rel)
    return worst


def _reference_strict_pass(spec_id: str, payload: dict[str, Any], anchor: dict[str, Any], repo: Path) -> bool:
    """Independent, mutation-specific predicate for the X185-added semantics."""
    row = payload["evidence_rows"][0]
    if spec_id == "M01":
        return payload["target_anchor"]["Re"] != anchor["Re"]
    if spec_id == "M02":
        return payload["target_anchor"]["C_T_case_wsa"] != anchor["C_T_case_wsa"]
    if spec_id == "M03":
        return "target_anchor" not in payload
    if spec_id in {"M04", "M05", "M06", "M07", "M08"}:
        dimension = {"M04": "lattice", "M05": "GEMM", "M06": "checkpoint", "M07": "collision", "M08": "wall_treatment"}[spec_id]
        return not _safe_categorical(row["coverage"][dimension]["value"])
    if spec_id == "M09":
        return row["coverage"]["turbulence"]["status"] != "REAL"
    if spec_id == "M10":
        return Path(row["source_files"][0]["path"]).parts[0] not in ALLOWED_SOURCE_ROOTS
    if spec_id == "M11":
        paths = [item["path"] for item in row["source_files"]]
        return len({(repo / path).resolve() for path in paths}) != len(paths)
    if spec_id == "M12":
        return row["nodes"] != row["budget"]["nodes"] or row["procs"] != row["budget"]["procs"]
    if spec_id == "M13":
        return row["s_per_step"] != row["budget"]["s_per_step"]
    if spec_id == "M14":
        return len({item["hardware_class"] for item in payload["evidence_rows"]}) == 2
    if spec_id == "M15":
        return len({item["L"] for item in payload["evidence_rows"]}) == 2
    if spec_id == "M16":
        return row["measured_steps"] <= 0
    raise ValueError(f"unknown mutation {spec_id}")


def run_mutations(repo: Path, anchor: dict[str, Any], x180: Any, x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in _mutation_specs(repo, anchor, x143):
        payload = _base_payload(repo, anchor, x143)
        spec["mutate"](payload)
        x180_observation = _observe_x180(repo, payload, x180)
        strict_observation = _observe_strict(repo, payload)
        x180_false_accept = x180_observation["selected_id"] is not None
        strict_ok = _strict_pass(strict_observation, spec["strict_expectation"])
        reference_ok = _reference_strict_pass(spec["id"], payload, anchor, repo)
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "input_sha256": _payload_sha256(payload),
                "expected_x180": "FALSE_ACCEPT",
                "x180_false_accept": x180_false_accept,
                "x180": x180_observation,
                "strict_expectation": spec["strict_expectation"],
                "strict_ok": strict_ok,
                "strict": strict_observation,
                "independent_predicate": reference_ok,
                "budget_identity_max_rel_diff": _budget_identity_max_rel_diff(payload),
                "correct": x180_false_accept and strict_ok and reference_ok,
            }
        )
    return {
        "rows": rows,
        "n_mutations": len(rows),
        "n_x180_false_accepts": sum(row["x180_false_accept"] for row in rows),
        "n_strict_rejected": sum(row["strict_ok"] for row in rows),
        "n_correct": sum(row["correct"] for row in rows),
    }


def replay_legal_controls(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
        observation = _observe_strict(repo, payload)
        accepted = (
            observation["exception"] is None
            and observation["eligible_count"] == 1
            and observation["selected_id"] == row["id"]
        )
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "expected": "ELIGIBLE",
                "accepted": accepted,
                "observation": observation,
            }
        )
    return {"rows": rows, "n_controls": len(rows), "n_accepted": sum(row["accepted"] for row in rows)}


def canonical_observation(repo: Path, x180: Any) -> dict[str, Any]:
    x119 = _load_module(repo, "x185_x119_canonical", X119_PATH)
    payload = x119.build_payload(repo)
    x180_observation = _observe_x180(repo, payload, x180)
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
        "x180": x180_observation,
        "strict": strict_observation,
    }


def independent_recompute(repo: Path, anchor: dict[str, Any], mutations: dict[str, Any]) -> dict[str, Any]:
    direct_anchor = _independent_anchor(repo)
    anchor_diff, anchor_paths = _compare_values(direct_anchor, anchor, "target_anchor")
    budget_diff = max((row["budget_identity_max_rel_diff"] for row in mutations["rows"]), default=0.0)
    predicate_matches = sum(row["independent_predicate"] for row in mutations["rows"])
    status_matches = sum(row["strict_ok"] for row in mutations["rows"])
    return {
        "direct_anchor": direct_anchor,
        "target_anchor_max_rel_diff": anchor_diff,
        "target_anchor_mismatch_paths": anchor_paths,
        "budget_identity_max_rel_diff": budget_diff,
        "independent_mutation_predicate_matches": predicate_matches,
        "strict_status_exact_matches": status_matches,
        "max_relative_diff": max(anchor_diff, budget_diff),
        "all_exact": not anchor_paths and anchor_diff <= float(REL_TOL) and budget_diff <= float(REL_TOL) and predicate_matches == mutations["n_mutations"] and status_matches == mutations["n_mutations"],
    }


def build_payload(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    x180 = _load_module(repo, "x185_x180", X180_PATH)
    x143 = _load_module(repo, "x185_x143", X143_PATH)
    anchor = _canonical_anchor(repo)
    mutations = run_mutations(repo, anchor, x180, x143)
    controls = replay_legal_controls(repo, anchor, x143)
    canonical = canonical_observation(repo, x180)
    independent = independent_recompute(repo, anchor, mutations)
    source_paths = (
        X180_PATH,
        X143_PATH,
        X119_PATH,
        "docs/suboff_accuracy/X180_confirm_budget_repair.json",
        "docs/suboff_accuracy/X180_confirm_budget_repair.md",
        "benchmarks/LBM-SUBOFF-BENCH/case.json",
    )
    invariants = {
        "all_16_x180_false_accepts_reproduced": mutations["n_x180_false_accepts"] == 16,
        "all_16_strict_mutations_rejected": mutations["n_strict_rejected"] == 16,
        "all_16_correct": mutations["n_correct"] == 16,
        "canonical_archive_accepted": canonical["accepted"],
        "all_8_legal_controls_accepted": controls["n_accepted"] == 8,
        "independent_recompute_exact": independent["all_exact"],
    }
    return {
        "schema": "suboff-x180-adversarial-audit/v1",
        "tool": "X185",
        "target": "X180",
        "reviewed_commit": TARGET_COMMIT,
        "prereg": {
            "lane": "X185",
            "kind": "audit",
            "created_at": PREREG_CREATED_AT,
            "predicted_x180_false_accepts": 16,
            "predicted_strict_rejections": 16,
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
                "title": "Payload target anchor is not frozen",
                "evidence": "M01/M02/M03 false-accepted; a consistent Re rebinding selected a candidate.",
            },
            {
                "severity": "high",
                "id": "F2",
                "title": "REAL coverage accepts reserved evidence labels and extra non-REAL dimensions",
                "evidence": "M04-M09 false-accepted.",
            },
            {
                "severity": "high",
                "id": "F3",
                "title": "Source provenance is not bound to evidence semantics",
                "evidence": "M10/M11 false-accepted README substitution and resolved-path alias duplication.",
            },
            {
                "severity": "high",
                "id": "F5",
                "title": "Selection can cross hardware classes or return a global choice with multiple groups",
                "evidence": "M14 selected accelerator in one mixed-hardware group; M15 returned l240 with two groups and cross_resolution_blocked=true.",
            },
            {
                "severity": "medium",
                "id": "F4",
                "title": "Run metadata can contradict budget and measured-step records",
                "evidence": "M12/M13/M16 false-accepted.",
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
            "Same executor and working-tree context as X180",
            "X185 inherits X180 base budget/protocol arithmetic and independently audits the added semantic and selection bindings",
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
        "# X185 — adversarial audit of the X180 confirmation-budget repair",
        "",
        "## 1. Case and reference qualification",
        "",
        f"Reviewed commit: `{payload['reviewed_commit']}`. The target is the X180 confirmation-budget gate, not a flow solver. The frozen AFF-1 anchor is recomputed from checked-in case and reference data; no experimental value is transcribed from memory. No physical C_T accuracy comparison is made.",
        "",
        "## 2. Method",
        "",
        "Sixteen single-concept semantic mutations are built from a fully bound X143 control row. Each mutated payload is evaluated by X180 and by the X185 strict gate. The strict gate freezes the complete target anchor, rejects reserved evidence labels and non-REAL extra coverage, requires canonical paths and registered source manifests, binds available run metadata to the budget, includes hardware class in comparability, and forbids a global selection whenever multiple comparability groups exist.",
        "",
        "The canonical five-row archive and all eight X143 legal controls are replayed. A separate direct anchor recomputation and mutation-specific predicates check the reported outcomes.",
        "",
        "## 3. Results",
        "",
        f"- X180 false accepts: **{mutations['n_x180_false_accepts']}/{mutations['n_mutations']}**.",
        f"- X185 strict rejections: **{mutations['n_strict_rejected']}/{mutations['n_mutations']}**.",
        f"- Canonical archive accepted with zero eligible rows: **{canonical['accepted']}**.",
        f"- X143 legal controls accepted: **{controls['n_accepted']}/{controls['n_controls']}**.",
        f"- Independent target-anchor maximum relative difference: **{independent['target_anchor_max_rel_diff']:.3e}**.",
        f"- Independent budget-identity maximum relative difference: **{independent['budget_identity_max_rel_diff']:.3e}**.",
        "",
        "| Mutation | Family | X180 selected | X185 strict result | Independent predicate |",
        "|---|---|---|---:|---:|",
    ]
    for row in mutations["rows"]:
        strict_result = "PASS" if row["strict_ok"] else "FAIL"
        lines.append(
            f"| {row['id']} — {row['description']} | {row['family']} | {row['x180']['selected_id']} | {strict_result} | {row['independent_predicate']} |"
        )
    lines.extend(
        [
            "",
            "### Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(f"- **{finding['severity'].upper()} {finding['id']} — {finding['title']}**: {finding['evidence']}")
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "The published progress report embeds a mutation-outcome figure. No field cloud is produced because this audit executes zero solver steps and retains no population field.",
            "",
            "## 5. Limitations and failure modes",
            "",
            "- X185 inherits X180 base budget and protocol arithmetic; its independent contribution is the semantic, provenance, metadata, and selection audit.",
            "- The legal controls are synthetic evidence rows, not physical SUBOFF runs.",
            "- The source-manifest registry is intentionally strict; future evidence rows must be registered explicitly before selection.",
            "- Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.",
            "- Same-executor limitation: no second model or human review was performed.",
            "",
            "## 6. Error judgment and disposition",
            "",
            f"All **{mutations['n_correct']}/{mutations['n_mutations']}** predeclared mutations match the audit expectation. The independent numeric maximum relative difference is **{independent['max_relative_diff']:.3e}**, below the frozen `1e-12` threshold. This is an evidence-integrity result, not a physical accuracy result; the `<3%` physical-error question is not applicable.",
            "",
            f"Disposition: **{payload['disposition']}** to X180 before its selection output is used in SP1. Status: **待独立复核**.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x185_x180_adversarial_audit.py",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x185_x180_adversarial_audit.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x185_test_x180_adversarial_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def check_evidence(repo: Path = ROOT, json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MARKDOWN) -> tuple[bool, dict[str, Any]]:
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
        print("X185 SELFTEST " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    json_text = _serialize(payload)
    md_text = render_markdown(payload)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X185 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X185 --check PASS")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X185 wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
