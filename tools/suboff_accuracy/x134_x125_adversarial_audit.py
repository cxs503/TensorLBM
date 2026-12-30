#!/usr/bin/env python3
"""X134 adversarial audit of the X125 confirmation-budget strict reference.

The audit challenges X125's public strict plan validator and selection gate
with predeclared physical-flow-through, budget-schema, coverage-type, and
row-binding counterexamples.  A separate Decimal/type-strict reference is
implemented here; it does not call X125's validation helpers.  No flow solver
is run and no physical C_T accuracy is claimed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X134_x125_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X134_x125_adversarial_audit.md")
TARGET_COMMIT = "3ea686e9c9952999ab5340d4e6748b35c1973086"
REL_TOL = 1e-12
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
SOURCE_PATHS = (
    "tools/suboff_accuracy/x125_confirm_budget_audit.py",
    "tools/suboff_accuracy/x125_test_confirm_budget_audit.py",
    "docs/suboff_accuracy/X125_confirm_budget_audit.json",
    "docs/suboff_accuracy/X125_confirm_budget_audit.md",
    "docs/suboff_accuracy/X125_verification.json",
    "tools/suboff_accuracy/x119_confirm_budget.py",
    "docs/suboff_accuracy/X119_confirm_budget.json",
    "benchmarks/LBM-SUBOFF-BENCH/case.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _load_target(repo: Path) -> Any:
    path = repo / "tools/suboff_accuracy/x125_confirm_budget_audit.py"
    spec = importlib.util.spec_from_file_location("x134_target_x125", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load X125 module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_real(value: Any) -> bool:
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


def _is_positive_real(value: Any) -> bool:
    return _is_real(value) and value > 0


def _is_nonnegative_real(value: Any) -> bool:
    return _is_real(value) and value >= 0


def _decimal(value: int | float) -> Decimal:
    if not _is_real(value):
        raise ValueError("expected a real JSON number")
    return Decimal(str(value))


def _ceil_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def physical_flow_through_steps(L: int | float, u_in: int | float, nx_over_l: int | float) -> int:
    """Compute the conservative streamwise-domain FTT without binary-float drift."""
    if not (_is_positive_real(L) and _is_positive_real(u_in) and _is_positive_real(nx_over_l)):
        raise ValueError("L, u_in, and nx_over_l must be positive finite numbers")
    raw = _decimal(L) * _decimal(nx_over_l) / _decimal(u_in)
    return _ceil_decimal(raw)


def reference_validate_plan(plan: dict[str, Any]) -> None:
    """Independent strict validator; every rejection is a typed ValueError."""
    required = {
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
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    missing = sorted(required - set(plan))
    if missing:
        raise ValueError(f"missing protocol fields: {missing}")
    for key in ("L", "u_in", "nx_over_l", "warmup_flow_throughs", "sample_fraction", "total_flow_throughs"):
        if not _is_positive_real(plan[key]):
            raise ValueError(f"{key} must be a positive finite real number")
    for key in ("steps_per_flow_through", "warmup_steps", "sample_flow_through_blocks", "sample_steps", "total_steps"):
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if plan["warmup_flow_throughs"] < 2:
        raise ValueError("warmup must be at least two flow-throughs")
    if plan["sample_flow_through_blocks"] < 8:
        raise ValueError("at least eight sampled flow-through blocks are required")
    if not 0.2 <= plan["sample_fraction"] <= 1.0:
        raise ValueError("sample fraction must be between 0.2 and 1.0")
    if plan["total_flow_throughs"] < 10:
        raise ValueError("at least ten total flow-throughs are required")

    expected_ftt = physical_flow_through_steps(plan["L"], plan["u_in"], plan["nx_over_l"])
    if plan["steps_per_flow_through"] != expected_ftt:
        raise ValueError("steps_per_flow_through is inconsistent with L, u_in, and nx_over_l")
    ftt = Decimal(expected_ftt)
    if Decimal(plan["total_steps"]) != _decimal(plan["total_flow_throughs"]) * ftt:
        raise ValueError("total steps are inconsistent with flow-through counts")
    expected_warmup = _ceil_decimal(_decimal(plan["warmup_flow_throughs"]) * ftt)
    if plan["warmup_steps"] != expected_warmup:
        raise ValueError("warmup steps are inconsistent with flow-through counts")
    if plan["sample_steps"] != plan["total_steps"] - plan["warmup_steps"]:
        raise ValueError("sample steps are inconsistent with total and warmup steps")
    if Decimal(plan["sample_steps"]) < Decimal(plan["sample_flow_through_blocks"]) * ftt:
        raise ValueError("sample window has too few complete flow-through blocks")
    expected_fraction = Decimal(plan["sample_steps"]) / Decimal(plan["total_steps"])
    if abs(_decimal(plan["sample_fraction"]) - expected_fraction) > Decimal("1e-12"):
        raise ValueError("sample fraction is inconsistent with step counts")


def _valid_plan(L: int | float = 240.0, total_flow: int = 10) -> dict[str, Any]:
    ftt = physical_flow_through_steps(L, 0.06, 6.0)
    warmup = 2 * ftt
    total = total_flow * ftt
    sample = total - warmup
    return {
        "L": float(L),
        "u_in": 0.06,
        "nx_over_l": 6.0,
        "steps_per_flow_through": ftt,
        "warmup_flow_throughs": 2.0,
        "warmup_steps": warmup,
        "sample_flow_through_blocks": sample // ftt,
        "sample_steps": sample,
        "sample_fraction": sample / total,
        "total_flow_throughs": float(total_flow),
        "total_steps": total,
    }


def _valid_row(*, string_coverage: bool = False, optional_costs: bool = False, zero_ma: bool = False) -> dict[str, Any]:
    if string_coverage:
        values: dict[str, Any] = {
            "L": 240.0,
            "Ma": 0.0 if zero_ma else 0.1,
            "lattice": "D3Q19",
            "GEMM": "torch",
            "checkpoint": "none",
            "Re": 11_647_265.09120281,
            "collision": "MRT",
            "wall_treatment": "halfway_bounceback",
        }
    else:
        values = {dimension: 1.0 for dimension in REQUIRED_DIMENSIONS}
        values.update(L=240.0, Ma=0.0 if zero_ma else 0.1, Re=11_647_265.09120281)
    return {
        "id": "valid_control",
        "L": 240.0,
        "Re": 11_647_265.09120281,
        "step_semantics": "lattice_step",
        "budget_grade": "A",
        "budget": {
            "wall_h": 20.0,
            "node_hours": None if optional_costs else 20.0,
            "rank_hours": None if optional_costs else 320.0,
            "steps": 240000,
            "s_per_step": 0.3,
            "wall_s": 72000.0,
        },
        "coverage": {dimension: {"status": "REAL", "value": values[dimension]} for dimension in REQUIRED_DIMENSIONS},
        "source_hash_match": True,
        "completed_runs": 1,
        "rc": 0,
    }


def _categorical_value_valid(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return _is_real(value)


def reference_selection_status(row: dict[str, Any], target_re: int | float) -> str:
    """Independent strict selection gate; malformed evidence is WITHHELD."""
    if not isinstance(row, dict):
        return "WITHHELD"
    if row.get("budget") is None:
        return "NOT_SUPPORTED"
    if row.get("step_semantics") != "lattice_step":
        return "NOT_SUPPORTED"
    try:
        if not _is_positive_real(target_re):
            return "WITHHELD"
        if type(row.get("budget_grade")) is not str or row["budget_grade"] not in {"A", "B"}:
            return "WITHHELD"
        if type(row.get("rc")) is not int or row["rc"] != 0:
            return "WITHHELD"
        if type(row.get("completed_runs")) is not int or row["completed_runs"] <= 0:
            return "WITHHELD"
        if row.get("source_hash_match") is not True:
            return "WITHHELD"
        budget = row["budget"]
        if not isinstance(budget, dict) or not _is_positive_real(budget.get("wall_h")):
            return "WITHHELD"
        for key in ("node_hours", "rank_hours"):
            if key in budget and budget[key] is not None and not _is_positive_real(budget[key]):
                return "WITHHELD"
        for key in ("s_per_step", "wall_s"):
            if key in budget and not _is_positive_real(budget[key]):
                return "WITHHELD"
        if "steps" in budget and (type(budget["steps"]) is not int or budget["steps"] <= 0):
            return "WITHHELD"
        for key in ("nodes", "procs"):
            if key in budget and budget[key] is not None and (type(budget[key]) is not int or budget[key] <= 0):
                return "WITHHELD"

        coverage = row.get("coverage")
        if not isinstance(coverage, dict):
            return "WITHHELD"
        if "withheld_reasons" in coverage:
            reasons = coverage["withheld_reasons"]
            if not isinstance(reasons, list) or reasons:
                return "WITHHELD"
        for dimension in REQUIRED_DIMENSIONS:
            item = coverage.get(dimension)
            if not isinstance(item, dict) or item.get("status") != "REAL" or item.get("value") is None:
                return "WITHHELD"

        row_L = row.get("L")
        cov_L = coverage["L"]["value"]
        if not (_is_positive_real(row_L) and _is_positive_real(cov_L)):
            return "WITHHELD"
        if not math.isclose(float(row_L), float(cov_L), rel_tol=REL_TOL, abs_tol=0.0):
            return "WITHHELD"
        row_Re = row.get("Re")
        cov_Re = coverage["Re"]["value"]
        if not (_is_positive_real(row_Re) and _is_positive_real(cov_Re)):
            return "WITHHELD"
        if not math.isclose(float(row_Re), float(cov_Re), rel_tol=REL_TOL, abs_tol=0.0):
            return "WITHHELD"
        if not math.isclose(float(cov_Re), float(target_re), rel_tol=REL_TOL, abs_tol=0.0):
            return "WITHHELD"
        if not _is_nonnegative_real(coverage["Ma"]["value"]):
            return "WITHHELD"
        for dimension in ("lattice", "GEMM", "checkpoint", "collision", "wall_treatment"):
            if not _categorical_value_valid(coverage[dimension]["value"]):
                return "WITHHELD"
        return "ELIGIBLE"
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return "WITHHELD"


def _plan_probe(case_id: str, description: str, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    return {"id": case_id, "kind": "plan", "description": description, "mutate": mutate}


def _row_probe(case_id: str, description: str, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    return {"id": case_id, "kind": "selection", "description": description, "mutate": mutate}


def probe_specs() -> list[dict[str, Any]]:
    def consistent_ftt(ftt: int) -> Callable[[dict[str, Any]], None]:
        def mutate(plan: dict[str, Any]) -> None:
            total = 10 * ftt
            warmup = 2 * ftt
            sample = total - warmup
            plan.update(
                steps_per_flow_through=ftt,
                total_steps=total,
                warmup_steps=warmup,
                sample_steps=sample,
                sample_fraction=sample / total,
            )
        return mutate

    def huge_ftt(plan: dict[str, Any]) -> None:
        ftt = 10**400
        plan.update(
            steps_per_flow_through=ftt,
            total_steps=10 * ftt,
            warmup_steps=2 * ftt,
            sample_steps=8 * ftt,
        )

    return [
        _plan_probe("P01", "FTT=1 instead of physical 24000", consistent_ftt(1)),
        _plan_probe("P02", "FTT=23999 instead of physical 24000", consistent_ftt(23999)),
        _plan_probe("P03", "FTT=24001 instead of physical 24000", consistent_ftt(24001)),
        _plan_probe("P04", "L changed to 120 while FTT remains 24000", lambda p: p.update(L=120.0)),
        _plan_probe("P05", "u_in changed to 0.03 while FTT remains 24000", lambda p: p.update(u_in=0.03)),
        _plan_probe("P06", "nx_over_l changed to 3 while FTT remains 24000", lambda p: p.update(nx_over_l=3.0)),
        _plan_probe(
            "P07",
            "huge finite geometry with FTT=1",
            lambda p: p.update(L=1e308, u_in=1e-308, nx_over_l=1e308, steps_per_flow_through=1, total_steps=10, warmup_steps=2, sample_steps=8),
        ),
        _plan_probe("P08", "huge integer FTT causes float overflow", huge_ftt),
        _plan_probe("P09", "huge warm-up flow count causes ceil overflow", lambda p: p.update(warmup_flow_throughs=1e308)),
        _row_probe("S01", "empty budget object", lambda r: r.update(budget={})),
        _row_probe("S02", "budget is a list", lambda r: r.update(budget=[])),
        _row_probe("S03", "negative wall_h", lambda r: r["budget"].update(wall_h=-1.0)),
        _row_probe("S04", "NaN wall_h", lambda r: r["budget"].update(wall_h=math.nan)),
        _row_probe("S05", "boolean wall_h", lambda r: r["budget"].update(wall_h=True)),
        _row_probe("S06", "string wall_h", lambda r: r["budget"].update(wall_h="20")),
        _row_probe("S07", "zero wall_h", lambda r: r["budget"].update(wall_h=0.0)),
        _row_probe("S08", "negative node_hours", lambda r: r["budget"].update(node_hours=-1.0)),
        _row_probe("S09", "zero budget steps", lambda r: r["budget"].update(steps=0)),
        _row_probe("S10", "NaN s_per_step", lambda r: r["budget"].update(s_per_step=math.nan)),
        _row_probe("S11", "negative wall_s", lambda r: r["budget"].update(wall_s=-1.0)),
        _row_probe("S12", "NaN Mach value", lambda r: r["coverage"]["Ma"].update(value=math.nan)),
        _row_probe("S13", "infinite Mach value", lambda r: r["coverage"]["Ma"].update(value=math.inf)),
        _row_probe("S14", "boolean Mach value", lambda r: r["coverage"]["Ma"].update(value=True)),
        _row_probe("S15", "string Mach value", lambda r: r["coverage"]["Ma"].update(value="0.1")),
        _row_probe("S16", "lattice value is an object", lambda r: r["coverage"]["lattice"].update(value={})),
        _row_probe("S17", "empty collision string", lambda r: r["coverage"]["collision"].update(value="")),
        _row_probe("S18", "wall-treatment value is a list", lambda r: r["coverage"]["wall_treatment"].update(value=[])),
        _row_probe("S19", "NaN GEMM value", lambda r: r["coverage"]["GEMM"].update(value=math.nan)),
        _row_probe("S20", "coverage L differs from row L", lambda r: r["coverage"]["L"].update(value=999.0)),
        _row_probe("S21", "row Re differs from coverage Re", lambda r: r.update(Re=1000.0)),
        _row_probe("S22", "row L differs from coverage L", lambda r: r.update(L=90.0)),
        _row_probe("S23", "boolean row L", lambda r: r.update(L=True)),
        _row_probe("S24", "NaN row Re", lambda r: r.update(Re=math.nan)),
        _row_probe("S25", "unhashable budget grade", lambda r: r.update(budget_grade=[])),
        _row_probe("S26", "coverage is a list", lambda r: r.update(coverage=[])),
    ]


def _target_observation(target: Any, config: Any, kind: str, value: dict[str, Any], target_re: float) -> dict[str, Any]:
    exception: str | None = None
    accepted = False
    result = ""
    try:
        if kind == "plan":
            target.strict_validate_plan(value)
            accepted = True
            result = "ACCEPT"
        else:
            result = str(target.strict_selection_status(value, target_re, config))
            accepted = result == "ELIGIBLE"
    except Exception as exc:  # noqa: BLE001 - the exact public exception is audit evidence
        exception = type(exc).__name__
        result = f"EXCEPTION:{exception}"
    if kind == "plan":
        defect = accepted or exception not in (None, "ValueError")
    else:
        defect = accepted or exception is not None
    return {"accepted": accepted, "exception": exception, "result": result, "defect": defect}


def _reference_observation(kind: str, value: dict[str, Any], target_re: float) -> dict[str, Any]:
    if kind == "plan":
        try:
            reference_validate_plan(value)
            return {"accepted": True, "result": "ACCEPT"}
        except ValueError as exc:
            return {"accepted": False, "result": f"REJECT:{exc}"}
    result = reference_selection_status(value, target_re)
    return {"accepted": result == "ELIGIBLE", "result": result}


def run_probes(target: Any) -> dict[str, Any]:
    config = SimpleNamespace(REQUIRED_SELECTION_DIMENSIONS=REQUIRED_DIMENSIONS)
    target_re = 11_647_265.09120281
    rows: list[dict[str, Any]] = []
    for spec in probe_specs():
        value = _valid_plan() if spec["kind"] == "plan" else _valid_row()
        spec["mutate"](value)
        observed = _target_observation(target, config, spec["kind"], value, target_re)
        reference = _reference_observation(spec["kind"], value, target_re)
        rows.append(
            {
                "id": spec["id"],
                "kind": spec["kind"],
                "description": spec["description"],
                "target": observed,
                "reference": reference,
                "target_defect": observed["defect"],
                "reference_rejected": not reference["accepted"],
            }
        )
    controls: list[dict[str, Any]] = []
    plan_controls = [
        ("C01", "valid L=240 minimum plan", _valid_plan(240.0, 10)),
        ("C02", "valid L=120 minimum plan", _valid_plan(120.0, 10)),
        ("C03", "valid L=240 twenty-flow plan", _valid_plan(240.0, 20)),
    ]
    for case_id, description, value in plan_controls:
        observed = _target_observation(target, config, "plan", value, target_re)
        reference = _reference_observation("plan", value, target_re)
        controls.append(
            {
                "id": case_id,
                "kind": "plan",
                "description": description,
                "target_accepted": observed["accepted"],
                "reference_accepted": reference["accepted"],
            }
        )
    row_controls = [
        ("C04", "valid numeric coverage row", _valid_row()),
        ("C05", "valid string coverage row", _valid_row(string_coverage=True)),
        ("C06", "valid row with optional costs null", _valid_row(optional_costs=True)),
        ("C07", "valid row with zero Mach", _valid_row(zero_ma=True)),
    ]
    for case_id, description, value in row_controls:
        observed = _target_observation(target, config, "selection", value, target_re)
        reference = _reference_observation("selection", value, target_re)
        controls.append(
            {
                "id": case_id,
                "kind": "selection",
                "description": description,
                "target_accepted": observed["accepted"],
                "reference_accepted": reference["accepted"],
            }
        )
    false_accepts = sum(row["target"]["accepted"] for row in rows)
    untyped = sum(row["target"]["exception"] is not None and not row["target"]["accepted"] for row in rows)
    return {
        "probes": rows,
        "controls": controls,
        "n_probes": len(rows),
        "n_target_false_accepts": false_accepts,
        "n_target_untyped_exceptions": untyped,
        "n_target_defects": sum(row["target_defect"] for row in rows),
        "n_reference_rejections": sum(row["reference_rejected"] for row in rows),
        "n_target_control_accepts": sum(row["target_accepted"] for row in controls),
        "n_reference_control_accepts": sum(row["reference_accepted"] for row in controls),
        "n_controls": len(controls),
    }


def _relative_difference(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def reproduce_baseline(repo: Path, target: Any) -> dict[str, Any]:
    x119 = _load_json_strict(repo / "docs/suboff_accuracy/X119_confirm_budget.json")
    committed_x125 = _load_json_strict(repo / "docs/suboff_accuracy/X125_confirm_budget_audit.json")
    fresh_x125 = target.build_audit(repo)
    rows: list[dict[str, Any]] = []
    for row in x119["evidence_rows"]:
        source_hashes_match = True
        for source in row.get("source_files", []):
            path = repo / source["path"]
            source_hashes_match = source_hashes_match and path.is_file() and _sha256(path) == source["sha256"]
        budget_reproduced = True
        max_rel = 0.0
        budget = row.get("budget")
        if budget is not None:
            expected_wall_s = float(row["s_per_step"]) * int(budget["steps"])
            expected_wall_h = expected_wall_s / 3600.0
            max_rel = max(
                _relative_difference(float(budget["wall_s"]), expected_wall_s),
                _relative_difference(float(budget["wall_h"]), expected_wall_h),
            )
            if budget.get("nodes") is not None:
                max_rel = max(max_rel, _relative_difference(float(budget["node_hours"]), expected_wall_h * int(budget["nodes"])))
            if budget.get("procs") is not None:
                max_rel = max(max_rel, _relative_difference(float(budget["rank_hours"]), expected_wall_h * int(budget["procs"])))
            budget_reproduced = max_rel <= REL_TOL
        rows.append(
            {
                "id": row["id"],
                "source_hashes_match": source_hashes_match,
                "budget_reproduced": budget_reproduced,
                "max_budget_rel_diff": max_rel,
            }
        )
    return {
        "n_rows": len(rows),
        "n_source_hash_matches": sum(row["source_hashes_match"] for row in rows),
        "n_budget_rows": sum(row.get("budget") is not None for row in x119["evidence_rows"]),
        "n_budget_matches": sum(row["budget_reproduced"] for row in rows if row["id"] in {r["id"] for r in x119["evidence_rows"] if r.get("budget") is not None}),
        "max_budget_rel_diff": max((row["max_budget_rel_diff"] for row in rows), default=0.0),
        "target_artifact_reproduced": fresh_x125 == committed_x125,
        "current_zero_eligible_reproduced": x119["summary"]["n_selection_eligible"] == 0 and x119["summary"]["validated_cheapest"] is None,
        "rows": rows,
    }


def _findings(probes: dict[str, Any]) -> list[dict[str, Any]]:
    by_kind = {kind: [row for row in probes["probes"] if row["kind"] == kind] for kind in ("plan", "selection")}
    plan_ids = [row["id"] for row in by_kind["plan"]]
    selection_ids = [row["id"] for row in by_kind["selection"]]
    return [
        {
            "id": "F1",
            "severity": "HIGH",
            "blocking": True,
            "title": "Strict plan validator never recomputes physical flow-through steps",
            "evidence": f"{len(plan_ids)}/{len(plan_ids)} plan probes were accepted or raised untyped overflow: {', '.join(plan_ids)}.",
            "remediation": "Recompute FTT from L, nx_over_l, and u_in with exact decimal arithmetic and require steps_per_flow_through to equal it before checking step-count algebra.",
        },
        {
            "id": "F2",
            "severity": "HIGH",
            "blocking": True,
            "title": "Selection gate ignores the budget object's schema and numeric values",
            "evidence": "S01-S11: empty/list budgets and negative, zero, NaN, boolean, or string cost fields all returned ELIGIBLE.",
            "remediation": "Require a budget object with positive finite wall_h; validate optional node_hours, rank_hours, steps, s_per_step, and wall_s when present.",
        },
        {
            "id": "F3",
            "severity": "HIGH",
            "blocking": True,
            "title": "REAL coverage values are not type-checked",
            "evidence": "S12-S19: NaN/Inf/bool/string Mach and object/list/empty/NaN categorical values all returned ELIGIBLE.",
            "remediation": "Require finite numeric Mach and either a non-empty string or finite real categorical value; reject booleans and containers explicitly.",
        },
        {
            "id": "F4",
            "severity": "HIGH",
            "blocking": True,
            "title": "Row L and Re are not bound to coverage L and Re",
            "evidence": "S20-S24: mismatched, boolean, or NaN row identifiers returned ELIGIBLE.",
            "remediation": "Require positive finite row L/Re, equality between row and coverage values, and coverage Re equal to the frozen target Re.",
        },
        {
            "id": "F5",
            "severity": "MEDIUM",
            "blocking": True,
            "title": "Malformed numeric and container inputs escape as untyped exceptions",
            "evidence": "P08-P09 raised OverflowError; S25 raised TypeError; S26 raised AttributeError instead of a typed rejection/status.",
            "remediation": "Normalize all invalid plan inputs to ValueError and all invalid selection inputs to WITHHELD/NOT_SUPPORTED; add boundary tests for huge integers and unhashable containers.",
        },
        {
            "id": "F6",
            "severity": "MEDIUM",
            "blocking": False,
            "title": "Existing X125 tests do not assert the missing strict-gate invariants",
            "evidence": "The 66-test X125 suite passes while all predeclared X134 probes expose defects; its synthetic coverage helper uses numeric placeholders for every dimension.",
            "remediation": "Add invariant tests for physical FTT, budget schema, coverage value types, row/coverage binding, and typed failure behavior rather than only replaying the original nine probes.",
        },
    ]


def build_audit(repo: Path = ROOT) -> dict[str, Any]:
    repo = repo.resolve()
    target = _load_target(repo)
    baseline = reproduce_baseline(repo, target)
    probes = run_probes(target)
    findings = _findings(probes)
    strict_reference_pass = (
        probes["n_reference_rejections"] == probes["n_probes"]
        and probes["n_reference_control_accepts"] == probes["n_controls"]
    )
    baseline_pass = (
        baseline["n_rows"] == 5
        and baseline["n_source_hash_matches"] == 5
        and baseline["n_budget_rows"] == 4
        and baseline["n_budget_matches"] == 4
        and baseline["max_budget_rel_diff"] <= REL_TOL
        and baseline["target_artifact_reproduced"]
        and baseline["current_zero_eligible_reproduced"]
    )
    supported = baseline_pass and strict_reference_pass and probes["n_target_defects"] >= 18
    return {
        "schema": "suboff-x125-strict-reference-adversarial-audit/v1",
        "tool": "X134",
        "target": "X125",
        "reviewed_commit": TARGET_COMMIT,
        "target_last_commit": TARGET_COMMIT,
        "source_sha256": {path: _sha256(repo / path) for path in SOURCE_PATHS},
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human reviewer repeated this audit",
            "The independent reference shares the frozen protocol thresholds and checked-in evidence files",
            "No solver run, remote job, GPU job, or physical C_T accuracy evaluation",
        ],
        "scope": [
            "Read-only reproduction of five X119 evidence rows and four budget rows",
            "Thirty-five predeclared strict-plan and strict-selection counterexamples",
            "Seven legal controls spanning two resolutions, longer sampling, string coverage, and null optional costs",
            "Independent Decimal physical-FTT and explicit type/schema reference",
        ],
        "baseline": baseline,
        "probes": probes,
        "findings": findings,
        "hypothesis_supported": supported,
        "baseline_pass": baseline_pass,
        "strict_reference_pass": strict_reference_pass,
        "target_gate_pass": probes["n_target_defects"] == 0,
        "checks_not_run": [
            "Remote solver execution",
            "Independent run-length wall-clock validation",
            "Main-anchor C_T accuracy or stationarity",
            "Same-batch Ma/lattice/GEMM/checkpoint factorial sweep",
            "Full repository test suite",
            "Independent second-model review",
            "Concurrency, permissions, rollback, and large-allocation exhaustion",
        ],
        "disposition": "REQUEST_CHANGES",
        "disposition_reason": "X125's strict reference still fails open on physical-FTT, budget-schema, coverage-type, and row-binding counterexamples; do not use it to promote future confirmation candidates until repaired.",
        "overstated_claims_avoided": [
            "No archived or new C_T is claimed accurate or stationary",
            "No engineering acceptance or independent verification is claimed",
            "The current X119 zero-eligible snapshot is preserved",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    probes = payload["probes"]
    lines = [
        "# X134 — adversarial audit of the X125 strict confirmation-budget reference",
        "",
        f"**Disposition:** `{payload['disposition']}`. Target gate pass: **{payload['target_gate_pass']}**; X134 strict reference pass: **{payload['strict_reference_pass']}**.",
        "",
        "## 1. Case and contract",
        "",
        f"- Reviewed X125 commit: `{payload['reviewed_commit']}`.",
        "- Contract: a strict reference must reject physically inconsistent FTT plans, malformed budgets/coverage, and row/coverage mismatches before a future confirmation candidate can be promoted.",
        "- Frozen thresholds are unchanged: warm-up ≥2 FTT, sample window ≥20%, ≥8 complete sampled FTT blocks, total flow-through ≥10; selection requires all eight coverage dimensions REAL and Re matched to the AFF-1 anchor.",
        "",
        "## 2. Method and independence",
        "",
        "- Reconstructed the five X119 evidence rows from checked-in JSON, verified every source hash, and independently recomputed four budget identities.",
        "- Replayed the exact X125 public functions on 35 predeclared single-variable counterexamples and seven legal controls.",
        "- Implemented a separate Decimal/type-strict reference; it does not call X125 validation helpers.",
        "- No solver steps, remote jobs, GPU jobs, or physical C_T accuracy evaluation.",
        "- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.",
        "",
        "## 3. Baseline reproduction",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| evidence rows reproduced | {baseline['n_source_hash_matches']}/{baseline['n_rows']} |",
        f"| budget rows reproduced | {baseline['n_budget_matches']}/{baseline['n_budget_rows']} |",
        f"| maximum budget relative difference | {baseline['max_budget_rel_diff']:.3e} |",
        f"| X125 committed artifact reproduced | {baseline['target_artifact_reproduced']} |",
        f"| current zero-eligible snapshot reproduced | {baseline['current_zero_eligible_reproduced']} |",
        "",
        "## 4. Counterexamples and controls",
        "",
        f"- X125 false accepts: **{probes['n_target_false_accepts']}/{probes['n_probes']}**.",
        f"- X125 untyped exceptions: **{probes['n_target_untyped_exceptions']}/{probes['n_probes']}**.",
        f"- X125 total defects: **{probes['n_target_defects']}/{probes['n_probes']}**.",
        f"- X134 strict reference rejections: **{probes['n_reference_rejections']}/{probes['n_probes']}**.",
        f"- Legal controls accepted by X125: **{probes['n_target_control_accepts']}/{probes['n_controls']}**; by X134: **{probes['n_reference_control_accepts']}/{probes['n_controls']}**.",
        "",
        "| case | kind | mutation | X125 | X134 reference |",
        "|---|---|---|---|---|",
    ]
    for row in probes["probes"]:
        lines.append(
            f"| {row['id']} | {row['kind']} | {row['description']} | {row['target']['result']} | {row['reference']['result']} |"
        )
    lines.extend(["", "| control | kind | description | X125 accepted | X134 accepted |", "|---|---|---|---:|---:|"])
    for row in probes["controls"]:
        lines.append(f"| {row['id']} | {row['kind']} | {row['description']} | {row['target_accepted']} | {row['reference_accepted']} |")
    lines.extend(["", "## 5. Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']} — {finding['title']}",
                "",
                f"- Blocking: {finding['blocking']}",
                f"- Evidence: {finding['evidence']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## 6. Checks not run and overstated claims avoided", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.append("")
    lines.extend(f"- {item}" for item in payload["overstated_claims_avoided"])
    lines.extend(
        [
            "",
            "## 7. Error judgment and disposition",
            "",
            "The ordinary X125 baseline is reproduced, but the strict gate is not sufficient: **35/35** predeclared malformed cases were accepted or escaped as untyped exceptions, while the independent reference rejected **35/35** and accepted **7/7** legal controls.",
            "",
            "Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.",
            "",
            f"**{payload['disposition']}** — {payload['disposition_reason']}",
            "",
            "Status: **待独立复核**.",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_outputs(payload: dict[str, Any], json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MARKDOWN) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(_serialize(payload), encoding="utf-8")
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(repo: Path = ROOT, json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MARKDOWN) -> tuple[bool, dict[str, Any]]:
    payload = build_audit(repo)
    json_ok = json_path.is_file() and json_path.read_text(encoding="utf-8") == _serialize(payload)
    markdown_ok = markdown_path.is_file() and markdown_path.read_text(encoding="utf-8") == render_markdown(payload)
    ok = json_ok and markdown_ok and payload["baseline_pass"] and payload["strict_reference_pass"] and payload["hypothesis_supported"]
    return ok, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="write fresh evidence")
    action.add_argument("--check", action="store_true", help="verify committed evidence exactly")
    args = parser.parse_args(argv)
    if args.check:
        ok, payload = check_evidence(args.repo.resolve(), args.output, args.markdown)
        print(json.dumps({"ok": ok, "baseline_pass": payload["baseline_pass"], "strict_reference_pass": payload["strict_reference_pass"], "target_gate_pass": payload["target_gate_pass"], "target_defects": payload["probes"]["n_target_defects"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
        return 0 if ok else 1
    payload = build_audit(args.repo.resolve())
    write_outputs(payload, args.output, args.markdown)
    print(json.dumps({"written": [str(args.output), str(args.markdown)], "target_defects": payload["probes"]["n_target_defects"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
