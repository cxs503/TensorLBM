#!/usr/bin/env python3
"""X141 adversarial audit of the X135 strict confirmation-candidate gate.

The audit reproduces X135's committed baseline, then challenges its row-level
reference with predeclared protocol-length, Mach-range, and source-provenance
mutations.  A stricter independent reference is implemented without calling
X135's selection helper.  No flow solver is run and no physical C_T accuracy is
claimed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X141_x135_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X141_x135_adversarial_audit.md")
TARGET_COMMIT = "5c689aab6b1133333dd604178dae7ead347a2eb7"
TARGET_RE = 11_647_265.09120281
REL_TOL = Decimal("1e-12")
U_IN = Decimal("0.06")
NX_OVER_L = Decimal("6.0")
MIN_WARMUP_FLOW = Decimal("2")
MIN_SAMPLE_BLOCKS = 8
MIN_TOTAL_FLOW = Decimal("10")
MIN_SAMPLE_FRACTION = Decimal("0.8")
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
SOURCE_PATHS = (
    "tools/suboff_accuracy/x135_x134_adversarial_audit.py",
    "tools/suboff_accuracy/x135_test_x134_adversarial_audit.py",
    "docs/suboff_accuracy/X135_x134_adversarial_audit.json",
    "docs/suboff_accuracy/X135_x134_adversarial_audit.md",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _flow_through_steps(L: int | float, u_in: int | float = 0.06, nx_over_l: int | float = 6.0) -> int:
    raw = _decimal(L) * _decimal(nx_over_l) / _decimal(u_in)
    nearest = raw.to_integral_value(rounding=ROUND_HALF_EVEN)
    if abs(raw - nearest) <= REL_TOL * max(Decimal(1), raw):
        return int(nearest)
    return int(raw.to_integral_value(rounding=ROUND_CEILING))


def minimum_confirmation_steps(L: int | float) -> int:
    """Return the frozen ten-flow-through minimum for the confirmation defaults."""
    if not _is_positive_real(L):
        raise ValueError("L must be a positive finite real number")
    return MIN_TOTAL_FLOW_INT * _flow_through_steps(L, float(U_IN), float(NX_OVER_L))


MIN_TOTAL_FLOW_INT = int(MIN_TOTAL_FLOW)


def _source_record(repo: Path, relative_path: str) -> dict[str, str]:
    return {"path": relative_path, "sha256": _sha256(repo / relative_path)}


def _valid_row(repo: Path) -> dict[str, Any]:
    wall_s = 0.3 * 240_000
    wall_h = wall_s / 3600.0
    return {
        "id": "valid_control",
        "L": 240.0,
        "Re": TARGET_RE,
        "step_semantics": "lattice_step",
        "budget_grade": "A",
        "budget": {
            "wall_h": wall_h,
            "node_hours": wall_h,
            "rank_hours": wall_h * 16,
            "steps": 240_000,
            "s_per_step": 0.3,
            "wall_s": wall_s,
            "nodes": 1,
            "procs": 16,
        },
        "coverage": {
            "L": {"status": "REAL", "value": 240.0},
            "Ma": {"status": "REAL", "value": 0.1},
            "lattice": {"status": "REAL", "value": "D3Q19"},
            "GEMM": {"status": "REAL", "value": "torch"},
            "checkpoint": {"status": "REAL", "value": "none"},
            "Re": {"status": "REAL", "value": TARGET_RE},
            "collision": {"status": "REAL", "value": "MRT"},
            "wall_treatment": {"status": "REAL", "value": "halfway_bounceback"},
        },
        "source_hash_match": True,
        "source_files": [_source_record(repo, SOURCE_PATHS[0])],
        "completed_runs": 1,
        "rc": 0,
    }


def _set_steps(row: dict[str, Any], steps: int) -> None:
    budget = row["budget"]
    s_per_step = budget["s_per_step"]
    wall_s = s_per_step * steps
    wall_h = wall_s / 3600.0
    budget["steps"] = steps
    budget["wall_s"] = wall_s
    budget["wall_h"] = wall_h
    if budget.get("nodes") is not None:
        budget["node_hours"] = wall_h * budget["nodes"]
    if budget.get("procs") is not None:
        budget["rank_hours"] = wall_h * budget["procs"]


def _set_L(row: dict[str, Any], L: float) -> None:
    row["L"] = L
    row["coverage"]["L"]["value"] = L


def _valid_plan(L: float = 240.0, total_steps: int = 240_000) -> dict[str, Any]:
    ftt = _flow_through_steps(L, float(U_IN), float(NX_OVER_L))
    warmup_steps = int(MIN_WARMUP_FLOW * ftt)
    sample_steps = total_steps - warmup_steps
    return {
        "L": L,
        "u_in": float(U_IN),
        "nx_over_l": float(NX_OVER_L),
        "steps_per_flow_through": ftt,
        "warmup_flow_throughs": float(MIN_WARMUP_FLOW),
        "warmup_steps": warmup_steps,
        "sample_flow_through_blocks": MIN_SAMPLE_BLOCKS,
        "sample_steps": sample_steps,
        "sample_fraction": sample_steps / total_steps,
        "total_flow_throughs": float(MIN_TOTAL_FLOW),
        "total_steps": total_steps,
    }


def _validate_budget(budget: Any) -> int:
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


def _validate_protocol_plan(plan: Any, row_L: int | float, budget_steps: int) -> None:
    if not isinstance(plan, dict):
        raise ValueError("protocol_plan must be an object")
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
    if required - set(plan):
        raise ValueError("protocol_plan is missing required fields")
    if not (_is_positive_real(plan["L"]) and _is_positive_real(plan["u_in"]) and _is_positive_real(plan["nx_over_l"])):
        raise ValueError("protocol_plan geometry and speed must be positive finite real numbers")
    if not _close_decimal(plan["L"], _decimal(row_L)):
        raise ValueError("protocol_plan L differs from row L")
    if not _close_decimal(plan["u_in"], U_IN) or not _close_decimal(plan["nx_over_l"], NX_OVER_L):
        raise ValueError("protocol_plan must use the frozen confirmation defaults")
    ftt = _flow_through_steps(plan["L"], plan["u_in"], plan["nx_over_l"])
    if type(plan["steps_per_flow_through"]) is not int or plan["steps_per_flow_through"] != ftt:
        raise ValueError("protocol_plan steps_per_flow_through is inconsistent")
    if not _is_real(plan["warmup_flow_throughs"]) or _decimal(plan["warmup_flow_throughs"]) < MIN_WARMUP_FLOW:
        raise ValueError("protocol_plan warm-up must be at least two flow-throughs")
    if type(plan["warmup_steps"]) is not int:
        raise ValueError("protocol_plan warmup_steps must be an integer")
    expected_warmup = int((_decimal(plan["warmup_flow_throughs"]) * ftt).to_integral_value(rounding=ROUND_CEILING))
    if plan["warmup_steps"] != expected_warmup:
        raise ValueError("protocol_plan warmup_steps is inconsistent")
    if type(plan["sample_flow_through_blocks"]) is not int or plan["sample_flow_through_blocks"] < MIN_SAMPLE_BLOCKS:
        raise ValueError("protocol_plan requires at least eight sampled flow-through blocks")
    if type(plan["sample_steps"]) is not int or plan["sample_steps"] <= 0:
        raise ValueError("protocol_plan sample_steps must be a positive integer")
    if not _is_real(plan["total_flow_throughs"]) or _decimal(plan["total_flow_throughs"]) < MIN_TOTAL_FLOW:
        raise ValueError("protocol_plan requires at least ten total flow-throughs")
    if type(plan["total_steps"]) is not int or plan["total_steps"] != budget_steps:
        raise ValueError("protocol_plan total_steps differs from budget steps")
    if Decimal(plan["total_steps"]) != _decimal(plan["total_flow_throughs"]) * ftt:
        raise ValueError("protocol_plan total steps are inconsistent with flow-through counts")
    if plan["sample_steps"] != plan["total_steps"] - plan["warmup_steps"]:
        raise ValueError("protocol_plan sample steps are inconsistent with total and warm-up steps")
    if Decimal(plan["sample_steps"]) < Decimal(plan["sample_flow_through_blocks"]) * ftt:
        raise ValueError("protocol_plan sample window has too few complete flow-through blocks")
    if not _is_real(plan["sample_fraction"]) or _decimal(plan["sample_fraction"]) < MIN_SAMPLE_FRACTION:
        raise ValueError("protocol_plan sample fraction is below the frozen confirmation minimum")
    expected_fraction = Decimal(plan["sample_steps"]) / Decimal(plan["total_steps"])
    if not _close_decimal(plan["sample_fraction"], expected_fraction):
        raise ValueError("protocol_plan sample fraction is inconsistent with step counts")


def _validate_sources(row: dict[str, Any], repo: Path) -> None:
    sources = row.get("source_files")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source_files must be a non-empty list")
    root = repo.resolve()
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("source_files entries must be objects")
        relative = item.get("path")
        digest = item.get("sha256")
        if type(relative) is not str or not relative.strip():
            raise ValueError("source file path must be a non-empty string")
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


def strict_selection_status(row: dict[str, Any], target_re: int | float, repo: Path) -> str:
    """Independent strict confirmation-candidate reference for X141."""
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
        if type(row.get("id")) is not str or not row["id"].strip():
            return "WITHHELD"

        steps = _validate_budget(row["budget"])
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
        if not _close_decimal(row_L, _decimal(cov_L)):
            return "WITHHELD"
        if Decimal(steps) < Decimal(minimum_confirmation_steps(row_L)):
            return "WITHHELD"

        row_Re = row.get("Re")
        cov_Re = coverage["Re"]["value"]
        if not (_is_positive_real(row_Re) and _is_positive_real(cov_Re)):
            return "WITHHELD"
        if not _close_decimal(row_Re, _decimal(cov_Re)):
            return "WITHHELD"
        if not _close_decimal(cov_Re, _decimal(target_re)):
            return "WITHHELD"

        mach = coverage["Ma"]["value"]
        if not (_is_nonnegative_real(mach) and mach < MAX_MACH_EXCLUSIVE):
            return "WITHHELD"
        for dimension in CATEGORICAL_DIMENSIONS:
            value = coverage[dimension]["value"]
            if type(value) is not str or not value.strip():
                return "WITHHELD"

        if "protocol_plan" in row:
            _validate_protocol_plan(row["protocol_plan"], row_L, steps)
        _validate_sources(row, repo)
        return "ELIGIBLE"
    except (ValueError, TypeError, OverflowError, ArithmeticError):
        return "WITHHELD"


def _load_target(repo: Path) -> Any:
    path = repo / "tools/suboff_accuracy/x135_x134_adversarial_audit.py"
    spec = importlib.util.spec_from_file_location("x141_target_x135", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X135 target module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def reproduce_baseline(repo: Path, target: Any) -> dict[str, Any]:
    evidence_path = repo / "docs/suboff_accuracy/X135_x134_adversarial_audit.json"
    markdown_path = repo / "docs/suboff_accuracy/X135_x134_adversarial_audit.md"
    payload = _load_json(evidence_path)
    recorded_sources = payload["source_sha256"]
    baseline_source_paths = tuple(recorded_sources)
    hash_matches = sum(_sha256(repo / path) == digest for path, digest in recorded_sources.items())
    baseline = payload["baseline"]
    probes = payload["probes"]
    target_check_ok, _ = target.check_evidence(repo, evidence_path, markdown_path)
    counts_ok = (
        baseline["n_evidence_rows"] == 5
        and baseline["n_source_hash_matches"] == 5
        and baseline["n_budget_rows"] == 4
        and baseline["n_budget_matches"] == 4
        and baseline["n_target_defects"] == 35
        and baseline["n_target_probes"] == 35
        and baseline["n_original_controls"] == 7
        and baseline["n_original_control_accepts"] == 7
        and probes["n_probes"] == 23
        and probes["n_target_false_accepts"] == 23
        and probes["n_reference_rejections"] == 23
        and probes["n_controls"] == 8
        and probes["n_reference_control_accepts"] == 8
    )
    return {
        "committed_artifact_reproduced": bool(target_check_ok and counts_ok),
        "target_check_pass": bool(target_check_ok),
        "counts_match": bool(counts_ok),
        "n_source_paths": len(baseline_source_paths),
        "n_source_hash_matches": hash_matches,
        "n_evidence_rows": baseline["n_evidence_rows"],
        "n_budget_rows": baseline["n_budget_rows"],
        "n_budget_matches": baseline["n_budget_matches"],
        "n_target_defects": baseline["n_target_defects"],
        "n_target_probes": baseline["n_target_probes"],
        "n_original_controls": baseline["n_original_controls"],
        "n_original_control_accepts": baseline["n_original_control_accepts"],
        "n_x135_probes": probes["n_probes"],
        "n_x135_false_accepts": probes["n_target_false_accepts"],
        "n_x135_controls": probes["n_controls"],
        "n_x135_control_accepts": probes["n_reference_control_accepts"],
    }


def _probe_specs() -> list[dict[str, Any]]:
    def cost_only(row: dict[str, Any]) -> None:
        for key in ("s_per_step", "steps", "wall_s"):
            row["budget"].pop(key)

    def with_plan(row: dict[str, Any], mutate: Callable[[dict[str, Any]], None]) -> None:
        plan = _valid_plan()
        mutate(plan)
        row["protocol_plan"] = plan

    return [
        {"id": "P01", "family": "protocol_length", "description": "cost-only budget has no step-time evidence", "mutate": cost_only},
        {"id": "P02", "family": "protocol_length", "description": "one-step budget is internally consistent", "mutate": lambda r: _set_steps(r, 1)},
        {"id": "P03", "family": "protocol_length", "description": "L=240 budget is one step below ten flow-throughs", "mutate": lambda r: _set_steps(r, 239_999)},
        {"id": "P04", "family": "protocol_length", "description": "L=120 budget is one step below ten flow-throughs", "mutate": lambda r: (_set_L(r, 120.0), _set_steps(r, 119_999))},
        {"id": "P05", "family": "protocol_length", "description": "huge L keeps the L=240 step count", "mutate": lambda r: _set_L(r, 1e308)},
        {"id": "P06", "family": "protocol_plan", "description": "protocol_plan total_steps differs from budget steps", "mutate": lambda r: with_plan(r, lambda p: p.update(total_steps=239_999))},
        {"id": "P07", "family": "protocol_plan", "description": "protocol_plan has zero warm-up steps", "mutate": lambda r: with_plan(r, lambda p: p.update(warmup_steps=0))},
        {"id": "P08", "family": "protocol_plan", "description": "protocol_plan sample fraction is 0.1", "mutate": lambda r: with_plan(r, lambda p: p.update(sample_fraction=0.1))},
        {"id": "P09", "family": "protocol_plan", "description": "protocol_plan has only seven sample blocks", "mutate": lambda r: with_plan(r, lambda p: p.update(sample_flow_through_blocks=7))},
        {"id": "P10", "family": "protocol_plan", "description": "protocol_plan has only nine total flow-throughs", "mutate": lambda r: with_plan(r, lambda p: p.update(total_flow_throughs=9.0))},
        {"id": "P11", "family": "protocol_plan", "description": "protocol_plan physical FTT is off by one", "mutate": lambda r: with_plan(r, lambda p: p.update(steps_per_flow_through=23_999))},
        {"id": "P12", "family": "protocol_plan", "description": "protocol_plan L differs from row L", "mutate": lambda r: with_plan(r, lambda p: p.update(L=120.0))},
        {"id": "M01", "family": "mach_range", "description": "Mach equals the excluded 0.25 limit", "mutate": lambda r: r["coverage"]["Ma"].update(value=0.25)},
        {"id": "M02", "family": "mach_range", "description": "Mach is 1.0", "mutate": lambda r: r["coverage"]["Ma"].update(value=1.0)},
        {"id": "M03", "family": "mach_range", "description": "Mach is 1e308", "mutate": lambda r: r["coverage"]["Ma"].update(value=1e308)},
        {"id": "V01", "family": "source_provenance", "description": "source_hash_match is true but source_files is empty", "mutate": lambda r: r.update(source_files=[])},
        {"id": "V02", "family": "source_provenance", "description": "source file hash is wrong", "mutate": lambda r: r["source_files"][0].update(sha256="0" * 64)},
        {"id": "V03", "family": "source_provenance", "description": "source file path escapes the repository", "mutate": lambda r: r["source_files"][0].update(path="../outside.json")},
    ]


def _control_specs() -> list[dict[str, Any]]:
    return [
        {"id": "L01", "description": "full consistent L=240 budget and verified source", "mutate": lambda r: None},
        {"id": "L02", "description": "L=120 with exactly ten flow-throughs", "mutate": lambda r: (_set_L(r, 120.0), _set_steps(r, 120_000))},
        {"id": "L03", "description": "valid explicit protocol_plan", "mutate": lambda r: r.update(protocol_plan=_valid_plan())},
        {"id": "L04", "description": "zero Mach", "mutate": lambda r: r["coverage"]["Ma"].update(value=0.0)},
        {"id": "L05", "description": "Mach 0.249 below the frozen limit", "mutate": lambda r: r["coverage"]["Ma"].update(value=0.249)},
        {"id": "L06", "description": "budget grade B", "mutate": lambda r: r.update(budget_grade="B")},
        {"id": "L07", "description": "null node pair with consistent rank pair", "mutate": lambda r: r["budget"].update(nodes=None, node_hours=None)},
        {"id": "L08", "description": "two completed runs and empty withheld_reasons", "mutate": lambda r: (r.update(completed_runs=2), r["coverage"].update(withheld_reasons=[]))},
    ]


def _target_observation(target: Any, row: dict[str, Any]) -> dict[str, Any]:
    try:
        result = str(target.strict_selection_status(row, TARGET_RE))
        return {"accepted": result == "ELIGIBLE", "exception": None, "result": result}
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {"accepted": False, "exception": type(exc).__name__, "result": f"EXCEPTION:{type(exc).__name__}"}


def _reference_observation(row: dict[str, Any], repo: Path) -> dict[str, Any]:
    result = strict_selection_status(row, TARGET_RE, repo)
    return {"accepted": result == "ELIGIBLE", "result": result}


def run_probes(target: Any, repo: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for spec in _probe_specs():
        row = _valid_row(repo)
        spec["mutate"](row)
        observed = _target_observation(target, row)
        reference = _reference_observation(row, repo)
        probes.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "target": observed,
                "reference": reference,
                "target_false_accept": observed["accepted"],
                "reference_rejected": not reference["accepted"],
            }
        )
    controls: list[dict[str, Any]] = []
    for spec in _control_specs():
        row = _valid_row(repo)
        spec["mutate"](row)
        observed = _target_observation(target, row)
        reference = _reference_observation(row, repo)
        controls.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "target": observed,
                "reference": reference,
                "target_accepted": observed["accepted"],
                "reference_accepted": reference["accepted"],
            }
        )
    probe_summary = {
        "probes": probes,
        "n_probes": len(probes),
        "n_target_false_accepts": sum(row["target_false_accept"] for row in probes),
        "n_target_untyped_exceptions": sum(row["target"]["exception"] is not None for row in probes),
        "n_reference_rejections": sum(row["reference_rejected"] for row in probes),
    }
    control_summary = {
        "controls": controls,
        "n_controls": len(controls),
        "n_target_control_accepts": sum(row["target_accepted"] for row in controls),
        "n_reference_control_accepts": sum(row["reference_accepted"] for row in controls),
    }
    return probe_summary, control_summary


def _findings(probes: dict[str, Any], controls: dict[str, Any]) -> list[dict[str, Any]]:
    families = {family: [row for row in probes["probes"] if row["family"] == family] for family in ("protocol_length", "protocol_plan", "mach_range", "source_provenance")}
    return [
        {
            "id": "F1",
            "severity": "HIGH",
            "blocking": True,
            "title": "Confirmation candidates need not meet the ten-flow-through step minimum",
            "evidence": f"{sum(row['target_false_accept'] for row in families['protocol_length'])}/{len(families['protocol_length'])} under-length or cost-only rows were ELIGIBLE; X141 rejected {sum(row['reference_rejected'] for row in families['protocol_length'])}/{len(families['protocol_length'])}.",
            "remediation": "Require s_per_step, steps, and wall_s for confirmation candidates and reject steps below ten physical flow-throughs computed from L and the frozen confirmation defaults.",
        },
        {
            "id": "F2",
            "severity": "HIGH",
            "blocking": True,
            "title": "An explicit protocol_plan is ignored rather than validated",
            "evidence": f"{sum(row['target_false_accept'] for row in families['protocol_plan'])}/{len(families['protocol_plan'])} malformed plans were ELIGIBLE; X141 rejected {sum(row['reference_rejected'] for row in families['protocol_plan'])}/{len(families['protocol_plan'])}.",
            "remediation": "When protocol_plan is present, recompute physical FTT and validate warm-up, sample blocks, sample fraction, total steps, and row/budget binding before selection.",
        },
        {
            "id": "F3",
            "severity": "HIGH",
            "blocking": True,
            "title": "Mach values at or above the production preflight limit are accepted",
            "evidence": f"{sum(row['target_false_accept'] for row in families['mach_range'])}/{len(families['mach_range'])} Mach mutations were ELIGIBLE; X141 rejected {sum(row['reference_rejected'] for row in families['mach_range'])}/{len(families['mach_range'])}.",
            "remediation": "Require finite 0 <= Ma < 0.25, matching the checked-in production preflight contract.",
        },
        {
            "id": "F4",
            "severity": "HIGH",
            "blocking": True,
            "title": "source_hash_match is trusted without verifying source_files",
            "evidence": f"{sum(row['target_false_accept'] for row in families['source_provenance'])}/{len(families['source_provenance'])} empty, wrong-hash, or escaping source records were ELIGIBLE; X141 rejected {sum(row['reference_rejected'] for row in families['source_provenance'])}/{len(families['source_provenance'])}.",
            "remediation": "Require a non-empty source_files list, safe repository-relative paths, and recomputed SHA-256 matches before a row can be eligible.",
        },
        {
            "id": "F5",
            "severity": "MEDIUM",
            "blocking": False,
            "title": "The X135 cost-only legal control encodes the missing-step defect",
            "evidence": f"P01 was accepted by X135 and rejected by X141; X141 still accepted {controls['n_reference_control_accepts']}/{controls['n_controls']} full-budget legal controls.",
            "remediation": "Replace the cost-only positive control with full step-time budgets and add invariant tests for minimum steps, Mach range, plan validation, and source hashes.",
        },
    ]


def build_audit(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    target = _load_target(repo)
    baseline = reproduce_baseline(repo, target)
    probes, controls = run_probes(target, repo)
    baseline_pass = (
        baseline["committed_artifact_reproduced"]
        and baseline["n_source_hash_matches"] == baseline["n_source_paths"] == 4
        and baseline["n_x135_probes"] == 23
        and baseline["n_x135_false_accepts"] == 23
        and baseline["n_x135_controls"] == 8
        and baseline["n_x135_control_accepts"] == 8
    )
    strict_reference_pass = (
        probes["n_reference_rejections"] == probes["n_probes"] == 18
        and controls["n_reference_control_accepts"] == controls["n_controls"] == 8
    )
    hypothesis_supported = baseline_pass and strict_reference_pass and probes["n_target_false_accepts"] == 18
    return {
        "schema": "suboff-x135-strict-reference-adversarial-audit/v1",
        "tool": "X141",
        "target": "X135",
        "reviewed_commit": TARGET_COMMIT,
        "source_sha256": {path: _sha256(repo / path) for path in SOURCE_PATHS},
        "scope": [
            "Read-only reproduction of X135 committed evidence and its 23 X134 counterexamples",
            "Eighteen predeclared single-concept mutations of protocol length, protocol_plan, Mach range, and source provenance",
            "Eight legal controls covering L=120/240, valid plan, Mach boundaries, grade B, optional cost pairs, and empty withheld reasons",
            "Independent Decimal step-budget, plan, Mach-boundary, and SHA-256 provenance reference",
        ],
        "baseline": baseline,
        "probes": probes,
        "controls": controls,
        "findings": _findings(probes, controls),
        "baseline_pass": baseline_pass,
        "strict_reference_pass": strict_reference_pass,
        "target_gate_pass": probes["n_target_false_accepts"] == 0,
        "hypothesis_supported": hypothesis_supported,
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human reviewer repeated this audit",
            "The stricter reference shares the frozen protocol thresholds and checked-in X135 evidence",
            "No solver run, remote job, accelerator job, or physical C_T accuracy evaluation",
        ],
        "checks_not_run": [
            "Remote solver execution",
            "Independent run-length wall-clock validation",
            "Main-anchor C_T accuracy or stationarity",
            "Full repository test suite",
            "Independent second-model review",
            "Categorical vocabulary audit beyond non-empty string semantics",
            "Concurrency, permissions, rollback, and large-allocation exhaustion",
        ],
        "disposition": "REQUEST_CHANGES",
        "disposition_reason": "X135's strict reference still accepts under-length or malformed confirmation plans, Mach values outside the production preflight range, and unverified source records; do not use it to promote future confirmation candidates until repaired.",
        "overstated_claims_avoided": [
            "No archived or new C_T is claimed accurate or stationary",
            "No engineering acceptance or independent verification is claimed",
            "The X135 baseline and current zero-eligible X119 snapshot are preserved",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    probes = payload["probes"]
    controls = payload["controls"]
    lines = [
        "# X141 — adversarial audit of the X135 strict confirmation-candidate reference",
        "",
        f"**Disposition:** `{payload['disposition']}`. Target gate pass: **{payload['target_gate_pass']}**; X141 strict reference pass: **{payload['strict_reference_pass']}**.",
        "",
        "## 1. Case and contract",
        "",
        f"- Reviewed X135 commit: `{payload['reviewed_commit']}`.",
        "- Contract: a strict confirmation-candidate reference must reject rows that cannot meet the frozen ten-flow-through minimum, carry an invalid explicit plan, exceed the production Mach preflight range, or lack verified source provenance before selection.",
        "- Frozen physical thresholds are unchanged; this audit does not alter the SUBOFF C_T acceptance standard.",
        "",
        "## 2. Method and independence",
        "",
        "- Rebuilt X135's committed audit and reproduced its four source hashes, 23 X134 counterexamples, and eight legal controls.",
        "- Applied 18 predeclared single-concept mutations to one valid row and compared X135.strict_selection_status with an independent Decimal/plan/Mach/SHA-256 reference.",
        "- Used eight positive controls to exclude a reject-all implementation.",
        "- No solver steps, remote jobs, accelerator jobs, or physical C_T accuracy evaluation.",
        "- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.",
        "",
        "## 3. Baseline reproduction",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X135 committed artifact reproduced | {baseline['committed_artifact_reproduced']} |",
        f"| source hashes | {baseline['n_source_hash_matches']}/{baseline['n_source_paths']} |",
        f"| X135 probes reproduced | {baseline['n_x135_probes']} |",
        f"| X135 false accepts reproduced | {baseline['n_x135_false_accepts']} |",
        f"| X135 legal controls reproduced | {baseline['n_x135_control_accepts']}/{baseline['n_x135_controls']} |",
        "",
        "## 4. Counterexamples and controls",
        "",
        f"- X135 false accepts: **{probes['n_target_false_accepts']}/{probes['n_probes']}**.",
        f"- X135 untyped exceptions: **{probes['n_target_untyped_exceptions']}/{probes['n_probes']}**.",
        f"- X141 strict reference rejections: **{probes['n_reference_rejections']}/{probes['n_probes']}**.",
        f"- Legal controls accepted by X135: **{controls['n_target_control_accepts']}/{controls['n_controls']}**; by X141: **{controls['n_reference_control_accepts']}/{controls['n_controls']}**.",
        "",
        "| case | family | mutation | X135 | X141 reference |",
        "|---|---|---|---|---|",
    ]
    for row in probes["probes"]:
        lines.append(f"| {row['id']} | {row['family']} | {row['description']} | {row['target']['result']} | {row['reference']['result']} |")
    lines.extend(["", "| control | description | X135 accepted | X141 accepted |", "|---|---|---:|---:|"])
    for row in controls["controls"]:
        lines.append(f"| {row['id']} | {row['description']} | {row['target_accepted']} | {row['reference_accepted']} |")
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
            f"The X135 baseline is reproduced, but its strict reference is insufficient: **{probes['n_target_false_accepts']}/{probes['n_probes']}** predeclared malformed cases were accepted, while X141 rejected **{probes['n_reference_rejections']}/{probes['n_probes']}** and accepted **{controls['n_reference_control_accepts']}/{controls['n_controls']}** legal controls.",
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
    action.add_argument("--check", action="store_true", help="verify evidence and return 1 when the target defect is reproduced")
    args = parser.parse_args(argv)
    if args.check:
        ok, payload = check_evidence(args.repo.resolve(), args.output, args.markdown)
        print(json.dumps({"ok": ok, "baseline_pass": payload["baseline_pass"], "strict_reference_pass": payload["strict_reference_pass"], "target_gate_pass": payload["target_gate_pass"], "target_false_accepts": payload["probes"]["n_target_false_accepts"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
        return 0 if ok and payload["target_gate_pass"] else 1
    payload = build_audit(args.repo.resolve())
    write_outputs(payload, args.output, args.markdown)
    print(json.dumps({"written": [str(args.output), str(args.markdown)], "target_false_accepts": payload["probes"]["n_target_false_accepts"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
