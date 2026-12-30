#!/usr/bin/env python3
"""X180 additive repair for the SUBOFF confirmation-budget evidence gate.

The module keeps the archived X119 arithmetic, but re-evaluates every candidate
with an independent strict gate.  A candidate is eligible only when its budget,
protocol plan, run metadata, coverage dimensions, and source-file hashes are
mutually consistent.  Cheapest-path selection is confined to one comparable
configuration; different resolutions or protocols are never ranked together.
No flow solver is run and no physical C_T accuracy is claimed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X180_confirm_budget_repair.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X180_confirm_budget_repair.md")
TARGET_RE = 11_647_265.09120281
REL_TOL = Decimal("1e-12")
NX_OVER_L = 6.0
MIN_WARMUP_FLOW = Decimal("2")
MIN_SAMPLE_BLOCKS = 8
MIN_TOTAL_FLOW = Decimal("10")
MIN_SAMPLE_FRACTION = Decimal("0.20")
MAX_MACH_EXCLUSIVE = 0.25
REQUIRED_DIMENSIONS = (
    "L",
    "Ma",
    "lattice",
    "GEMM",
    "checkpoint",
    "Re",
    "collision",
    "wall_treatment",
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
SOURCE_MODULES = (
    "tools/suboff_accuracy/x119_confirm_budget.py",
    "tools/suboff_accuracy/x125_confirm_budget_audit.py",
    "tools/suboff_accuracy/x135_x134_adversarial_audit.py",
    "tools/suboff_accuracy/x141_x135_adversarial_audit.py",
    "tools/suboff_accuracy/x143_x141_adversarial_audit.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _is_nonnegative_real(value: Any) -> bool:
    return _is_real(value) and value >= 0


def _decimal(value: int | float) -> Decimal:
    if not _is_real(value):
        raise ValueError("expected a finite real JSON number")
    return Decimal(str(value))


def _close_decimal(actual: int | float, expected: Decimal) -> bool:
    return abs(_decimal(actual) - expected) <= REL_TOL * abs(expected)


def _ceil_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def production_grid_shape(L: int | float, nx_over_l: int | float = NX_OVER_L) -> tuple[int, int, int]:
    """Return the production fast-path grid shape after streamwise rounding."""
    if not (_is_positive_real(L) and _is_positive_real(nx_over_l)):
        raise ValueError("L and nx_over_l must be positive finite real numbers")
    nx = int(round(float(nx_over_l) * float(L)))
    ny = int(round(2.1 * float(L)))
    nz = ny
    if min(nx, ny, nz) < 1:
        raise ValueError("L is too small for the production grid")
    return nz, ny, nx


def grid_flow_through_steps(L: int | float, u_in: int | float = 0.06, nx_over_l: int | float = NX_OVER_L) -> int:
    """Compute flow-through steps from the actual rounded production grid."""
    _, _, nx = production_grid_shape(L, nx_over_l)
    return _ceil_decimal(Decimal(nx) / _decimal(u_in))


def validate_budget(budget: Any) -> int:
    """Validate all count/cost identities and return the lattice-step count."""
    if not isinstance(budget, dict) or not _is_positive_real(budget.get("wall_h")):
        raise ValueError("budget.wall_h must be a positive finite real number")
    for key in ("s_per_step", "steps", "wall_s"):
        if key not in budget:
            raise ValueError(f"confirmation budget requires {key}")
    if not _is_positive_real(budget["s_per_step"]):
        raise ValueError("budget.s_per_step must be positive and finite")
    if type(budget["steps"]) is not int or budget["steps"] <= 0:
        raise ValueError("budget.steps must be a positive integer")
    if not _is_positive_real(budget["wall_s"]):
        raise ValueError("budget.wall_s must be positive and finite")
    expected_wall_s = _decimal(budget["s_per_step"]) * Decimal(budget["steps"])
    expected_wall_h = expected_wall_s / Decimal(3600)
    if not _close_decimal(budget["wall_s"], expected_wall_s):
        raise ValueError("budget.wall_s is inconsistent with s_per_step and steps")
    if not _close_decimal(budget["wall_h"], expected_wall_h):
        raise ValueError("budget.wall_h is inconsistent with wall_s")
    for count_key, cost_key in (("nodes", "node_hours"), ("procs", "rank_hours")):
        count = budget.get(count_key)
        cost = budget.get(cost_key)
        if count is None and cost is None:
            continue
        if count is None or cost is None:
            raise ValueError(f"budget.{count_key} and {cost_key} must be paired")
        if type(count) is not int or count <= 0:
            raise ValueError(f"budget.{count_key} must be a positive integer")
        if not _is_positive_real(cost):
            raise ValueError(f"budget.{cost_key} must be positive and finite")
        expected = _decimal(budget["wall_h"]) * Decimal(count)
        if not _close_decimal(cost, expected):
            raise ValueError(f"budget.{cost_key} is inconsistent with wall_h and {count_key}")
    return budget["steps"]


def validate_protocol_plan(plan: Any, row: dict[str, Any], budget_steps: int) -> None:
    """Validate a run-bound protocol plan against row metadata and budget."""
    if not isinstance(plan, dict):
        raise ValueError("protocol_plan must be an object")
    if PLAN_FIELDS - set(plan):
        raise ValueError("protocol_plan is missing required fields")
    if not (
        _is_positive_real(plan["L"])
        and _is_positive_real(plan["u_in"])
        and _is_positive_real(plan["nx_over_l"])
    ):
        raise ValueError("protocol_plan geometry and speed must be positive finite real numbers")
    if not _close_decimal(plan["L"], _decimal(row["L"])):
        raise ValueError("protocol_plan L differs from row L")
    if not _close_decimal(plan["u_in"], _decimal(row["u_in"])):
        raise ValueError("protocol_plan u_in differs from row u_in")
    if not _close_decimal(plan["nx_over_l"], _decimal(row["nx_over_l"])):
        raise ValueError("protocol_plan nx_over_l differs from row nx_over_l")
    if not _close_decimal(plan["nx_over_l"], Decimal(str(NX_OVER_L))):
        raise ValueError("protocol_plan must use the production streamwise domain ratio")

    ftt = grid_flow_through_steps(plan["L"], plan["u_in"], plan["nx_over_l"])
    if type(plan["steps_per_flow_through"]) is not int or plan["steps_per_flow_through"] != ftt:
        raise ValueError("protocol_plan steps_per_flow_through differs from the rounded production grid")
    if not _is_real(plan["warmup_flow_throughs"]) or _decimal(plan["warmup_flow_throughs"]) < MIN_WARMUP_FLOW:
        raise ValueError("protocol_plan warm-up must be at least two flow-throughs")
    if type(plan["warmup_steps"]) is not int:
        raise ValueError("protocol_plan warmup_steps must be an integer")
    expected_warmup = _ceil_decimal(_decimal(plan["warmup_flow_throughs"]) * Decimal(ftt))
    if plan["warmup_steps"] != expected_warmup:
        raise ValueError("protocol_plan warmup_steps is inconsistent")
    if type(row.get("warm")) is not int or row["warm"] != plan["warmup_steps"]:
        raise ValueError("row warm metadata is not bound to protocol_plan")
    if type(plan["sample_flow_through_blocks"]) is not int or plan["sample_flow_through_blocks"] < MIN_SAMPLE_BLOCKS:
        raise ValueError("protocol_plan requires at least eight sampled flow-through blocks")
    if not _is_real(plan["total_flow_throughs"]) or _decimal(plan["total_flow_throughs"]) < MIN_TOTAL_FLOW:
        raise ValueError("protocol_plan requires at least ten total flow-throughs")
    if type(plan["total_steps"]) is not int or plan["total_steps"] != budget_steps:
        raise ValueError("protocol_plan total_steps differs from budget steps")
    if Decimal(plan["total_steps"]) != _decimal(plan["total_flow_throughs"]) * Decimal(ftt):
        raise ValueError("protocol_plan total steps are inconsistent with rounded-grid flow-through counts")
    if type(plan["sample_steps"]) is not int or plan["sample_steps"] <= 0:
        raise ValueError("protocol_plan sample_steps must be a positive integer")
    if type(row.get("sample_steps")) is not int or row["sample_steps"] != plan["sample_steps"]:
        raise ValueError("row sample_steps metadata is not bound to protocol_plan")
    if plan["sample_steps"] != plan["total_steps"] - plan["warmup_steps"]:
        raise ValueError("protocol_plan sample steps are inconsistent with total and warm-up steps")
    if plan["warmup_steps"] >= plan["total_steps"]:
        raise ValueError("protocol_plan warm-up must be shorter than the total run")
    if Decimal(plan["sample_steps"]) < Decimal(plan["sample_flow_through_blocks"]) * Decimal(ftt):
        raise ValueError("protocol_plan sample window has too few complete flow-through blocks")
    if not _is_real(plan["sample_fraction"]) or not (
        MIN_SAMPLE_FRACTION <= _decimal(plan["sample_fraction"]) <= Decimal(1)
    ):
        raise ValueError("protocol_plan sample fraction is outside the frozen 20-percent to 100-percent range")
    expected_fraction = Decimal(plan["sample_steps"]) / Decimal(plan["total_steps"])
    if not _close_decimal(plan["sample_fraction"], expected_fraction):
        raise ValueError("protocol_plan sample fraction is inconsistent with step counts")


def validate_sources(row: dict[str, Any], repo: Path) -> None:
    """Validate source paths and hashes without allowing repository escape."""
    sources = row.get("source_files")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source_files must be a non-empty list")
    root = repo.resolve()
    seen: set[str] = set()
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("source_files entries must be objects")
        relative = item.get("path")
        digest = item.get("sha256")
        if type(relative) is not str or not relative.strip():
            raise ValueError("source file path must be a non-empty string")
        if relative in seen:
            raise ValueError("source_files contains a duplicate path")
        seen.add(relative)
        if type(digest) is not str or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("source file sha256 must be 64 lowercase hexadecimal characters")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("source file path must stay inside the repository")
        resolved = (root / path).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("source file path escapes the repository") from exc
        if not resolved.is_file():
            raise ValueError("source file does not exist")
        if _sha256(resolved) != digest:
            raise ValueError("source file sha256 does not match")


def selection_result(row: Any, target_re: int | float, repo: Path) -> dict[str, str]:
    """Return a fail-closed status and the first binding failure."""
    if not isinstance(row, dict):
        return {"status": "WITHHELD", "reason": "row_not_object"}
    if row.get("budget") is None:
        return {"status": "NOT_SUPPORTED", "reason": "budget_absent"}
    if row.get("step_semantics") != "lattice_step":
        return {"status": "NOT_SUPPORTED", "reason": "step_semantics_not_lattice"}
    try:
        if not _is_positive_real(target_re):
            raise ValueError("target Re must be positive and finite")
        if type(row.get("budget_grade")) is not str or row["budget_grade"] not in {"A", "B"}:
            raise ValueError("budget_grade must be A or B")
        if type(row.get("rc")) is not int or row["rc"] != 0:
            raise ValueError("rc must be integer zero")
        if type(row.get("completed_runs")) is not int or row["completed_runs"] <= 0:
            raise ValueError("completed_runs must be a positive integer")
        if row.get("source_hash_match") is not True:
            raise ValueError("source_hash_match must be true")
        if type(row.get("id")) is not str or not row["id"].strip():
            raise ValueError("row id must be a non-empty string")
        for key in ("u_in", "nx_over_l", "warm", "sample_steps"):
            if key not in row:
                raise ValueError(f"row is missing {key}")

        steps = validate_budget(row["budget"])
        coverage = row.get("coverage")
        if not isinstance(coverage, dict):
            raise ValueError("coverage must be an object")
        if "withheld_reasons" in coverage:
            reasons = coverage["withheld_reasons"]
            if not isinstance(reasons, list) or reasons:
                raise ValueError("coverage withheld_reasons must be an empty list")
        for dimension in REQUIRED_DIMENSIONS:
            item = coverage.get(dimension)
            if not isinstance(item, dict) or item.get("status") != "REAL" or item.get("value") is None:
                raise ValueError(f"coverage {dimension} must be REAL with a non-null value")

        row_L = row.get("L")
        cov_L = coverage["L"]["value"]
        if not (_is_positive_real(row_L) and _is_positive_real(cov_L)):
            raise ValueError("row and coverage L must be positive finite real numbers")
        if not _close_decimal(row_L, _decimal(cov_L)):
            raise ValueError("row L differs from coverage L")
        row_Re = row.get("Re")
        cov_Re = coverage["Re"]["value"]
        if not (_is_positive_real(row_Re) and _is_positive_real(cov_Re)):
            raise ValueError("row and coverage Re must be positive finite real numbers")
        if not _close_decimal(row_Re, _decimal(cov_Re)):
            raise ValueError("row Re differs from coverage Re")
        if not _close_decimal(cov_Re, _decimal(target_re)):
            raise ValueError("coverage Re differs from the target anchor")
        mach = coverage["Ma"]["value"]
        if not (_is_nonnegative_real(mach) and mach < MAX_MACH_EXCLUSIVE):
            raise ValueError("Mach must be finite and in [0, 0.25)")
        for dimension in CATEGORICAL_DIMENSIONS:
            value = coverage[dimension]["value"]
            if type(value) is not str or not value.strip():
                raise ValueError(f"coverage {dimension} must be a non-empty string")

        validate_protocol_plan(row.get("protocol_plan"), row, steps)
        validate_sources(row, repo)
        return {"status": "ELIGIBLE", "reason": "all_bindings_consistent"}
    except (ValueError, TypeError, OverflowError, ArithmeticError) as exc:
        return {"status": "WITHHELD", "reason": str(exc)}


def selection_status(row: Any, target_re: int | float, repo: Path) -> str:
    """Compatibility helper returning only the strict status."""
    return selection_result(row, target_re, repo)["status"]


def _comparability_key(row: dict[str, Any]) -> str:
    coverage = row["coverage"]
    plan = row["protocol_plan"]
    key = {dimension: coverage[dimension]["value"] for dimension in REQUIRED_DIMENSIONS}
    key.update(
        u_in=row["u_in"],
        nx_over_l=row["nx_over_l"],
        steps_per_flow_through=plan["steps_per_flow_through"],
        warmup_steps=plan["warmup_steps"],
        sample_steps=plan["sample_steps"],
        total_steps=plan["total_steps"],
    )
    return json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def repair_payload(repo: Path, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deep-copy X119 output and replace its permissive selection metadata."""
    repo = repo.resolve()
    if payload is None:
        x119 = _load_module(repo, "x180_x119", SOURCE_MODULES[0])
        payload = x119.build_payload(repo)
    if not isinstance(payload, dict) or not isinstance(payload.get("evidence_rows"), list):
        raise ValueError("payload must contain an evidence_rows list")
    repaired = copy.deepcopy(payload)
    rows = repaired["evidence_rows"]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("evidence_rows entries must be objects")
    id_counts = Counter(row.get("id") for row in rows if isinstance(row.get("id"), str))
    duplicate_ids = sorted(row_id for row_id, count in id_counts.items() if count > 1)
    duplicate_set = set(duplicate_ids)
    target_re = repaired.get("target_anchor", {}).get("Re", TARGET_RE)

    eligible: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("id") in duplicate_set:
            result = {"status": "WITHHELD", "reason": "duplicate_row_id"}
        else:
            result = selection_result(row, target_re, repo)
        row["selection_status"] = result["status"]
        row["selection_reason"] = result["reason"]
        if result["status"] == "ELIGIBLE":
            eligible.append(row)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        groups[_comparability_key(row)].append(row)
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

    selectable_groups = [key for key, selected in selected_by_group.items() if selected is not None]
    selected_id = selected_by_group[selectable_groups[0]] if len(selectable_groups) == 1 else None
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
        "tool": "X180",
        "target": "X119",
        "strict_gate": "run_bound_protocol_budget_coverage_source/v1",
        "n_rows": len(rows),
        "n_eligible": len(eligible),
        "n_withheld": sum(row.get("selection_status") == "WITHHELD" for row in rows if isinstance(row, dict)),
        "n_not_supported": sum(row.get("selection_status") == "NOT_SUPPORTED" for row in rows if isinstance(row, dict)),
        "selected_id": selected_id,
        "duplicate_ids": duplicate_ids,
        "cross_resolution_blocked": len(groups) > 1,
    }
    return repaired


def _observe_legacy_plan(x119: Any, plan: dict[str, Any]) -> dict[str, Any]:
    try:
        x119.validate_protocol_plan(plan)
        return {"accepted": True, "result": "ACCEPT"}
    except Exception as exc:  # noqa: BLE001 - legacy behavior is evidence
        return {"accepted": False, "result": f"REJECT:{type(exc).__name__}"}


def _observe_legacy_selection(x119: Any, row: dict[str, Any], target_re: float) -> dict[str, Any]:
    result = x119._selection_status(row["coverage"], target_re, row.get("budget_grade"))
    return {"accepted": result == "ELIGIBLE", "result": result}


def _replay_x125(repo: Path, x119: Any, x143: Any) -> dict[str, Any]:
    target_re = float(x143.TARGET_RE)
    plan = x119.protocol_plan(240.0)
    plan_cases = [
        ("P1", "total_steps=1", lambda p: p.update(total_steps=1)),
        ("P2", "warmup_steps=0", lambda p: p.update(warmup_steps=0)),
        ("P3", "sample_steps=0", lambda p: p.update(sample_steps=0)),
        ("P4", "sample_fraction=1.5", lambda p: p.update(sample_fraction=1.5)),
        ("P5", "missing steps_per_flow_through", lambda p: p.pop("steps_per_flow_through")),
    ]
    rows: list[dict[str, Any]] = []
    for case_id, description, mutate in plan_cases:
        candidate = copy.deepcopy(plan)
        mutate(candidate)
        valid_row = x143._valid_row(repo)
        try:
            validate_protocol_plan(candidate, valid_row, valid_row["budget"]["steps"])
            result, reason = "ELIGIBLE", "accepted"
        except (ValueError, TypeError, OverflowError, ArithmeticError) as exc:
            result, reason = "WITHHELD", str(exc)
        rows.append(
            {
                "id": case_id,
                "description": description,
                "expected": "WITHHELD",
                "legacy": _observe_legacy_plan(x119, candidate),
                "repair": {"status": result, "reason": reason},
                "correct": result != "ELIGIBLE",
            }
        )

    selection_cases = [
        ("P6", "REAL Ma with null value", lambda r: r["coverage"]["Ma"].update(value=None)),
        ("P7", "source hash mismatch", lambda r: r.update(source_hash_match=False)),
        ("P8", "failed probe completed zero runs", lambda r: r.update(completed_runs=0, rc=255)),
        ("P9", "root-step semantics", lambda r: r.update(step_semantics="root_step")),
    ]
    for case_id, description, mutate in selection_cases:
        row = x143._valid_row(repo)
        mutate(row)
        result = selection_result(row, target_re, repo)
        rows.append(
            {
                "id": case_id,
                "description": description,
                "expected": "NOT_SUPPORTED" if case_id == "P9" else "WITHHELD",
                "legacy": _observe_legacy_selection(x119, row, target_re),
                "repair": result,
                "correct": result["status"] != "ELIGIBLE",
            }
        )
    return {
        "rows": rows,
        "n_cases": len(rows),
        "n_correct": sum(row["correct"] for row in rows),
        "n_legacy_false_accepts": sum(row["legacy"]["accepted"] for row in rows),
    }


def _replay_family(
    repo: Path,
    family: str,
    module: Any,
    specs: list[dict[str, Any]],
    valid_row: Callable[[], dict[str, Any]],
    reference: Callable[[dict[str, Any]], str],
    expected: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        row = valid_row()
        spec["mutate"](row)
        repair = selection_result(row, float(module.TARGET_RE), repo)
        ref = reference(row)
        want = expected(spec)
        rows.append(
            {
                "id": spec["id"],
                "family": spec.get("family", family),
                "description": spec["description"],
                "expected": want,
                "reference": ref,
                "repair": repair,
                "correct": repair["status"] == want,
            }
        )
    return {
        "rows": rows,
        "n_cases": len(rows),
        "n_correct": sum(row["correct"] for row in rows),
        "n_reference_matches": sum(row["reference"] == row["expected"] for row in rows),
    }


def replay_existing_cases(repo: Path) -> dict[str, Any]:
    """Replay 63 predeclared cases from X125/X135/X141/X143."""
    repo = repo.resolve()
    x119 = _load_module(repo, "x180_x119", SOURCE_MODULES[0])
    x135 = _load_module(repo, "x180_x135", SOURCE_MODULES[2])
    x141 = _load_module(repo, "x180_x141", SOURCE_MODULES[3])
    x143 = _load_module(repo, "x180_x143", SOURCE_MODULES[4])
    valid_row = lambda: x143._valid_row(repo)
    x125 = _replay_x125(repo, x119, x143)
    x135_results = _replay_family(
        repo,
        "X135",
        x135,
        x135.probe_specs(),
        valid_row,
        lambda row: x135.strict_selection_status(row, float(x143.TARGET_RE)),
        lambda spec: "WITHHELD",
    )
    x141_results = _replay_family(
        repo,
        "X141",
        x141,
        x141._probe_specs(),
        valid_row,
        lambda row: x141.strict_selection_status(row, float(x143.TARGET_RE), repo),
        lambda spec: "WITHHELD",
    )
    x143_results = _replay_family(
        repo,
        "X143",
        x143,
        x143._probe_specs(),
        valid_row,
        lambda row: x143.strict_selection_status(row, float(x143.TARGET_RE), repo),
        lambda spec: spec["expected_reference"],
    )
    families = {"X125": x125, "X135": x135_results, "X141": x141_results, "X143": x143_results}
    return {
        "families": families,
        "n_cases": sum(family["n_cases"] for family in families.values()),
        "n_correct": sum(family["n_correct"] for family in families.values()),
        "n_legacy_false_accepts": x125["n_legacy_false_accepts"],
    }


def replay_legal_controls(repo: Path) -> dict[str, Any]:
    """Replay the eight fully bound X143 legal controls."""
    repo = repo.resolve()
    x143 = _load_module(repo, "x180_x143_controls", SOURCE_MODULES[4])
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        result = selection_result(row, float(x143.TARGET_RE), repo)
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "expected": "ELIGIBLE",
                "repair": result,
                "correct": result["status"] == "ELIGIBLE",
            }
        )
    return {"rows": rows, "n_controls": len(rows), "n_accepted": sum(row["correct"] for row in rows)}


def _new_row_mutations(repo: Path, x143: Any) -> list[dict[str, Any]]:
    specs = [
        ("N03", "source path escapes repository", lambda r: r["source_files"][0].update(path="../outside.json")),
        ("N04", "duplicate source path", lambda r: r["source_files"].append(copy.deepcopy(r["source_files"][0]))),
        ("N05", "node count changed without node-hour identity", lambda r: r["budget"].update(nodes=2)),
        ("N06", "non-finite step time", lambda r: r["budget"].update(s_per_step=math.nan)),
        ("N07", "boolean step count", lambda r: r["budget"].update(steps=True)),
        ("N08", "sample fraction above one", lambda r: r["protocol_plan"].update(sample_fraction=1.1)),
        ("N09", "row warm metadata contradicts plan", lambda r: r.update(warm=0)),
        ("N10", "Mach at excluded 0.25 limit", lambda r: r["coverage"]["Ma"].update(value=0.25)),
        ("N11", "uppercase source hash", lambda r: r["source_files"][0].update(sha256="A" * 64)),
        ("N12", "absolute source path", lambda r: r["source_files"][0].update(path="/tmp/outside.json")),
    ]
    rows: list[dict[str, Any]] = []
    for case_id, description, mutate in specs:
        row = x143._valid_row(repo)
        mutate(row)
        result = selection_result(row, float(x143.TARGET_RE), repo)
        rows.append(
            {
                "id": case_id,
                "description": description,
                "expected": "NOT_ELIGIBLE",
                "repair": result,
                "correct": result["status"] != "ELIGIBLE",
            }
        )
    return rows


def run_new_mutations(repo: Path) -> dict[str, Any]:
    """Apply twelve new single-concept mutations, including catalog-level ones."""
    repo = repo.resolve()
    x143 = _load_module(repo, "x180_x143_new", SOURCE_MODULES[4])
    rows = _new_row_mutations(repo, x143)

    first = x143._valid_row(repo)
    second = copy.deepcopy(first)
    second["budget"]["s_per_step"] = 0.2
    second["budget"]["wall_s"] = 0.2 * second["budget"]["steps"]
    second["budget"]["wall_h"] = second["budget"]["wall_s"] / 3600.0
    second["budget"]["node_hours"] = second["budget"]["wall_h"]
    second["budget"]["rank_hours"] = second["budget"]["wall_h"] * second["budget"]["procs"]
    duplicate_payload = repair_payload(repo, {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [first, second]})
    duplicate_ok = (
        duplicate_payload["selection_gate"]["duplicate_ids"] == [first["id"]]
        and duplicate_payload["selection_gate"]["eligible_count"] == 0
        and duplicate_payload["selection_gate"]["selected_id"] is None
    )
    rows.insert(
        0,
        {
            "id": "N01",
            "description": "duplicate row id in candidate catalog",
            "expected": "NO_SELECTION",
            "repair": {
                "status": "REJECTED" if duplicate_ok else "ACCEPTED",
                "reason": "duplicate_row_id",
                "detail": duplicate_payload["selection_gate"]["duplicate_ids"],
            },
            "correct": duplicate_ok,
        },
    )

    row120 = x143._valid_row(repo)
    plan120 = x143._make_plan(120.0, ftt_mode="grid")
    x143._set_plan(row120, plan120)
    row120["id"] = "valid_l120"
    row240 = x143._valid_row(repo)
    row240["id"] = "valid_l240"
    cross_payload = repair_payload(
        repo,
        {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [row120, row240]},
    )
    cross_ok = (
        cross_payload["selection_gate"]["eligible_count"] == 2
        and cross_payload["selection_gate"]["selected_id"] is None
        and cross_payload["selection_gate"]["cross_resolution_blocked"] is True
    )
    rows.insert(
        1,
        {
            "id": "N02",
            "description": "cross-resolution candidates ranked as one cheapest path",
            "expected": "NO_GLOBAL_SELECTION",
            "repair": {
                "status": "REJECTED" if cross_ok else "ACCEPTED",
                "reason": "multiple_comparability_groups",
                "detail": cross_payload["selection_gate"]["comparability_groups"],
            },
            "correct": cross_ok,
        },
    )
    return {"rows": rows, "n_mutations": len(rows), "n_rejected": sum(row["correct"] for row in rows)}


def build_payload(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    repaired = repair_payload(repo)
    replay = replay_existing_cases(repo)
    controls = replay_legal_controls(repo)
    mutations = run_new_mutations(repo)
    rows = repaired["evidence_rows"]
    current = [
        {
            "id": row.get("id"),
            "L": row.get("L"),
            "Re": row.get("Re"),
            "budget_grade": row.get("budget_grade"),
            "wall_h": None if row.get("budget") is None else row["budget"].get("wall_h"),
            "node_hours": None if row.get("budget") is None else row["budget"].get("node_hours"),
            "selection_status": row.get("selection_status"),
            "selection_reason": row.get("selection_reason"),
        }
        for row in rows
    ]
    status_counts = Counter(row["selection_status"] for row in current)
    return {
        "schema": "suboff-confirmation-budget-repair/v1",
        "tool": "X180",
        "target": "X119",
        "cfd_validation": False,
        "physical_C_T_accuracy_evaluated": False,
        "source_sha256": {path: _sha256(repo / path) for path in SOURCE_MODULES},
        "current_archive": {
            "n_rows": len(current),
            "status_counts": {key: status_counts.get(key, 0) for key in ("ELIGIBLE", "WITHHELD", "NOT_SUPPORTED")},
            "rows": current,
            "selected_id": repaired["selection_gate"]["selected_id"],
        },
        "existing_case_replay": replay,
        "legal_controls": controls,
        "new_mutations": mutations,
        "invariants": {
            "all_63_existing_cases_correct": replay["n_correct"] == 63,
            "all_8_legal_controls_accepted": controls["n_accepted"] == 8,
            "all_12_new_mutations_rejected": mutations["n_rejected"] == 12,
            "current_archive_has_zero_eligible": status_counts.get("ELIGIBLE", 0) == 0,
            "current_archive_has_no_selected_candidate": repaired["selection_gate"]["selected_id"] is None,
        },
        "selection_gate": repaired["selection_gate"],
        "checks_not_run": [
            "flow solver execution",
            "remote or accelerator jobs",
            "physical C_T accuracy or stationarity",
            "independent model or human review",
        ],
        "independence_limitations": [
            "Same executor and working-tree context as the audited modules",
            "The repair reuses frozen archived evidence but implements its own validation arithmetic",
            "No second model or human reviewer repeated the repair",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    replay = payload["existing_case_replay"]
    controls = payload["legal_controls"]
    mutations = payload["new_mutations"]
    archive = payload["current_archive"]
    lines = [
        "# X180 — strict repair of the X119 confirmation-budget gate",
        "",
        "## Scope",
        "",
        "This additive repair re-evaluates the five archived X119 rows without running a solver. It binds protocol plans to run metadata, checks budget identities and source hashes, enforces the Mach range, and prevents cheapest-path selection across different resolutions or protocols.",
        "",
        "## Current archived rows",
        "",
        "| Evidence | L | Re | Wall h | Node h | Strict status | First failure |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in archive["rows"]:
        wall = "n/a" if row["wall_h"] is None else f"{row['wall_h']:.6f}"
        node = "n/a" if row["node_hours"] is None else f"{row['node_hours']:.6f}"
        re_text = "n/a" if row["Re"] is None else f"{row['Re']:.0f}"
        lines.append(
            f"| {row['id']} | {row['L']} | {re_text} | {wall} | {node} | {row['selection_status']} | {row['selection_reason']} |"
        )
    lines.extend(
        [
            "",
            f"Eligible rows: **{archive['status_counts']['ELIGIBLE']}/{archive['n_rows']}**. Selected candidate: **{archive['selected_id']}**.",
            "",
            "## Existing counterexample replay",
            "",
            "| Source family | Cases | Correct classifications | Legacy X119 false accepts |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, family in replay["families"].items():
        legacy = replay["n_legacy_false_accepts"] if name == "X125" else "n/a"
        lines.append(f"| {name} | {family['n_cases']} | {family['n_correct']} | {legacy} |")
    lines.extend(
        [
            f"| **Total** | **{replay['n_cases']}** | **{replay['n_correct']}** | **{replay['n_legacy_false_accepts']}** |",
            "",
            "## Legal controls and new mutations",
            "",
            f"- X143 fully bound legal controls accepted: **{controls['n_accepted']}/{controls['n_controls']}**.",
            f"- New single-concept mutations rejected: **{mutations['n_rejected']}/{mutations['n_mutations']}**.",
            "",
            "| New mutation | Result | Reason |",
            "|---|---|---|",
        ]
    )
    for row in mutations["rows"]:
        lines.append(f"| {row['id']} — {row['description']} | {row['repair']['status']} | {row['repair']['reason']} |")
    lines.extend(
        [
            "",
            "## Invariants",
            "",
        ]
    )
    for name, value in payload["invariants"].items():
        lines.append(f"- `{name}`: **{value}**")
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x180_confirm_budget_repair.py",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x180_confirm_budget_repair.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x180_test_confirm_budget_repair.py",
            "```",
            "",
            "## Limitations",
            "",
            "- No solver steps, remote jobs, accelerator jobs, physical C_T values, or stationarity statistics were produced.",
            "- The five archived rows remain cost-only evidence; none is promoted to a confirmation candidate.",
            "- Independent model review and engineering acceptance remain not run/pending.",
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
    args = parser.parse_args(argv)
    payload = build_payload(args.repo.resolve())
    json_text = _serialize(payload)
    md_text = render_markdown(payload)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X180 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X180 --check PASS")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X180 wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
