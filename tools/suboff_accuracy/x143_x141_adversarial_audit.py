#!/usr/bin/env python3
"""X143 adversarial audit of the X141 strict confirmation-candidate gate.

The audit reproduces X141's committed baseline, then challenges three protocol
contracts with predeclared counterexamples: mandatory and run-bound protocol
plans, the frozen 20-percent sampling-window minimum, and flow-through steps
computed from the rounded production grid.  A separate strict reference is
implemented without calling X141's validation helpers.  No flow solver is run
and no physical C_T accuracy is claimed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X143_x141_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X143_x141_adversarial_audit.md")
TARGET_COMMIT = "36477a6bd19a2869db0b2f9fe5f4980847977a70"
TARGET_RE = 11_647_265.09120281
REL_TOL = Decimal("1e-12")
U_IN = Decimal("0.06")
NX_OVER_L = Decimal("6.0")
MIN_WARMUP_FLOW = Decimal("2")
MIN_SAMPLE_BLOCKS = 8
MIN_TOTAL_FLOW = Decimal("10")
MIN_SAMPLE_FRACTION = Decimal("0.2")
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
    "tools/suboff_accuracy/x141_x135_adversarial_audit.py",
    "tools/suboff_accuracy/x141_test_x135_adversarial_audit.py",
    "docs/suboff_accuracy/X141_x135_adversarial_audit.json",
    "docs/suboff_accuracy/X141_x135_adversarial_audit.md",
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


def _ceil_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def _production_grid_shape(L: int | float, nx_over_l: int | float = 6.0) -> tuple[int, int, int]:
    """Mirror the production fast-path grid rounding for the streamwise axis."""
    if not (_is_positive_real(L) and _is_positive_real(nx_over_l)):
        raise ValueError("L and nx_over_l must be positive finite real numbers")
    nx = int(round(float(nx_over_l) * float(L)))
    ny = int(round(2.1 * float(L)))
    nz = ny
    if min(nx, ny, nz) < 1:
        raise ValueError("L is too small for the production grid")
    return nz, ny, nx


def _grid_flow_through_steps(L: int | float, u_in: int | float = 0.06, nx_over_l: int | float = 6.0) -> int:
    """Compute FTT from the actual rounded streamwise cell count."""
    _, _, nx = _production_grid_shape(L, nx_over_l)
    return _ceil_decimal(Decimal(nx) / _decimal(u_in))


def _x141_flow_through_steps(L: int | float, u_in: int | float = 0.06, nx_over_l: int | float = 6.0) -> int:
    """Reproduce X141's continuous-length FTT for counterexample construction."""
    raw = _decimal(L) * _decimal(nx_over_l) / _decimal(u_in)
    nearest = raw.to_integral_value(rounding=ROUND_HALF_EVEN)
    if abs(raw - nearest) <= REL_TOL * max(Decimal(1), raw):
        return int(nearest)
    return _ceil_decimal(raw)


def _make_plan(
    L: float,
    *,
    total_flow: float = 10.0,
    warmup_flow: float = 2.0,
    ftt_mode: str = "grid",
    u_in: float = 0.06,
    nx_over_l: float = 6.0,
) -> dict[str, Any]:
    if ftt_mode == "grid":
        ftt = _grid_flow_through_steps(L, u_in, nx_over_l)
    elif ftt_mode == "x141":
        ftt = _x141_flow_through_steps(L, u_in, nx_over_l)
    else:  # pragma: no cover - constructor guard
        raise ValueError("unknown FTT mode")
    total_steps_decimal = _decimal(total_flow) * Decimal(ftt)
    if total_steps_decimal != total_steps_decimal.to_integral_value():
        raise ValueError("total flow-throughs must give an integer step count")
    total_steps = int(total_steps_decimal)
    warmup_steps = _ceil_decimal(_decimal(warmup_flow) * Decimal(ftt))
    sample_steps = total_steps - warmup_steps
    return {
        "L": L,
        "u_in": u_in,
        "nx_over_l": nx_over_l,
        "steps_per_flow_through": ftt,
        "warmup_flow_throughs": warmup_flow,
        "warmup_steps": warmup_steps,
        "sample_flow_through_blocks": MIN_SAMPLE_BLOCKS,
        "sample_steps": sample_steps,
        "sample_fraction": sample_steps / total_steps,
        "total_flow_throughs": total_flow,
        "total_steps": total_steps,
    }


def _source_record(repo: Path, relative_path: str) -> dict[str, str]:
    return {"path": relative_path, "sha256": _sha256(repo / relative_path)}


def _valid_row(repo: Path) -> dict[str, Any]:
    plan = _make_plan(240.0)
    wall_s = 0.3 * plan["total_steps"]
    wall_h = wall_s / 3600.0
    return {
        "id": "x143_valid_control",
        "L": 240.0,
        "Re": TARGET_RE,
        "u_in": 0.06,
        "nx_over_l": 6.0,
        "warm": plan["warmup_steps"],
        "sample_steps": plan["sample_steps"],
        "step_semantics": "lattice_step",
        "budget_grade": "A",
        "budget": {
            "wall_h": wall_h,
            "node_hours": wall_h,
            "rank_hours": wall_h * 16,
            "steps": plan["total_steps"],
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
        "protocol_plan": plan,
        "source_hash_match": True,
        "source_files": [_source_record(repo, SOURCE_PATHS[0])],
        "completed_runs": 1,
        "rc": 0,
    }


def _set_budget_steps(row: dict[str, Any], steps: int) -> None:
    budget = row["budget"]
    wall_s = budget["s_per_step"] * steps
    wall_h = wall_s / 3600.0
    budget.update(steps=steps, wall_s=wall_s, wall_h=wall_h)
    if budget.get("nodes") is not None:
        budget["node_hours"] = wall_h * budget["nodes"]
    if budget.get("procs") is not None:
        budget["rank_hours"] = wall_h * budget["procs"]


def _set_plan(row: dict[str, Any], plan: dict[str, Any]) -> None:
    row["L"] = plan["L"]
    row["coverage"]["L"]["value"] = plan["L"]
    row["u_in"] = plan["u_in"]
    row["nx_over_l"] = plan["nx_over_l"]
    row["warm"] = plan["warmup_steps"]
    row["sample_steps"] = plan["sample_steps"]
    row["protocol_plan"] = plan
    _set_budget_steps(row, plan["total_steps"])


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


def _validate_protocol_plan(plan: Any, row: dict[str, Any], budget_steps: int) -> None:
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
    if not _close_decimal(plan["nx_over_l"], NX_OVER_L):
        raise ValueError("protocol_plan must use the production streamwise domain ratio")

    ftt = _grid_flow_through_steps(plan["L"], plan["u_in"], plan["nx_over_l"])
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
    if Decimal(plan["sample_steps"]) < Decimal(plan["sample_flow_through_blocks"]) * Decimal(ftt):
        raise ValueError("protocol_plan sample window has too few complete flow-through blocks")
    if not _is_real(plan["sample_fraction"]) or _decimal(plan["sample_fraction"]) < MIN_SAMPLE_FRACTION:
        raise ValueError("protocol_plan sample fraction is below the frozen 20-percent minimum")
    expected_fraction = Decimal(plan["sample_steps"]) / Decimal(plan["total_steps"])
    if not _close_decimal(plan["sample_fraction"], expected_fraction):
        raise ValueError("protocol_plan sample fraction is inconsistent with step counts")


def _validate_sources(row: dict[str, Any], repo: Path) -> None:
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


def strict_selection_status(row: dict[str, Any], target_re: int | float, repo: Path) -> str:
    """Independent strict confirmation-candidate reference for X143."""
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
        for key in ("u_in", "nx_over_l", "warm", "sample_steps"):
            if key not in row:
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

        _validate_protocol_plan(row.get("protocol_plan"), row, steps)
        _validate_sources(row, repo)
        return "ELIGIBLE"
    except (ValueError, TypeError, OverflowError, ArithmeticError):
        return "WITHHELD"


def _load_target(repo: Path) -> Any:
    path = repo / "tools/suboff_accuracy/x141_x135_adversarial_audit.py"
    spec = importlib.util.spec_from_file_location("x143_target_x141", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X141 target module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _target_observation(target: Any, row: dict[str, Any], repo: Path) -> dict[str, Any]:
    try:
        result = str(target.strict_selection_status(row, TARGET_RE, repo))
        return {"accepted": result == "ELIGIBLE", "exception": None, "result": result}
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {"accepted": False, "exception": type(exc).__name__, "result": f"EXCEPTION:{type(exc).__name__}"}


def _reference_observation(row: dict[str, Any], repo: Path) -> dict[str, Any]:
    result = strict_selection_status(row, TARGET_RE, repo)
    return {"accepted": result == "ELIGIBLE", "result": result}


def _probe_specs() -> list[dict[str, Any]]:
    def drop_plan(row: dict[str, Any]) -> None:
        row.pop("protocol_plan")

    def drop_plan_zero_warm(row: dict[str, Any]) -> None:
        drop_plan(row)
        row["warm"] = 0

    def drop_plan_wrong_speed(row: dict[str, Any]) -> None:
        drop_plan(row)
        row["u_in"] = 0.12

    def zero_warm(row: dict[str, Any]) -> None:
        row["warm"] = 0

    def wrong_speed(row: dict[str, Any]) -> None:
        row["u_in"] = 0.12

    def wrong_domain_ratio(row: dict[str, Any]) -> None:
        row["nx_over_l"] = 5.0

    def long_plan(total_flow: float, warmup_flow: float) -> Callable[[dict[str, Any]], None]:
        def mutate(row: dict[str, Any]) -> None:
            _set_plan(row, _make_plan(240.0, total_flow=total_flow, warmup_flow=warmup_flow, ftt_mode="grid"))
        return mutate

    def continuous_plan(L: float) -> Callable[[dict[str, Any]], None]:
        def mutate(row: dict[str, Any]) -> None:
            _set_plan(row, _make_plan(L, ftt_mode="x141"))
        return mutate

    def rounded_grid_plan(L: float) -> Callable[[dict[str, Any]], None]:
        def mutate(row: dict[str, Any]) -> None:
            _set_plan(row, _make_plan(L, ftt_mode="grid"))
        return mutate

    return [
        {"id": "P01", "family": "plan_presence_binding", "description": "protocol_plan is absent", "expected_reference": "WITHHELD", "mutate": drop_plan},
        {"id": "P02", "family": "plan_presence_binding", "description": "protocol_plan is absent and row warm is zero", "expected_reference": "WITHHELD", "mutate": drop_plan_zero_warm},
        {"id": "P03", "family": "plan_presence_binding", "description": "protocol_plan is absent and row u_in contradicts the default", "expected_reference": "WITHHELD", "mutate": drop_plan_wrong_speed},
        {"id": "P04", "family": "plan_presence_binding", "description": "row warm is zero while protocol_plan requires two flow-throughs", "expected_reference": "WITHHELD", "mutate": zero_warm},
        {"id": "P05", "family": "plan_presence_binding", "description": "row u_in contradicts protocol_plan", "expected_reference": "WITHHELD", "mutate": wrong_speed},
        {"id": "P06", "family": "plan_presence_binding", "description": "row nx_over_l contradicts protocol_plan and the production domain", "expected_reference": "WITHHELD", "mutate": wrong_domain_ratio},
        {"id": "S01", "family": "sample_window", "description": "20 total flow-throughs, 12 warm-up, 8 sampled blocks (40 percent sample window)", "expected_reference": "ELIGIBLE", "mutate": long_plan(20.0, 12.0)},
        {"id": "S02", "family": "sample_window", "description": "20 total flow-throughs, 11 warm-up, 9 sampled blocks (45 percent sample window)", "expected_reference": "ELIGIBLE", "mutate": long_plan(20.0, 11.0)},
        {"id": "S03", "family": "sample_window", "description": "20 total flow-throughs, 10 warm-up, 10 sampled blocks (50 percent sample window)", "expected_reference": "ELIGIBLE", "mutate": long_plan(20.0, 10.0)},
        {"id": "G01", "family": "grid_flow_through", "description": "L=0.3 uses continuous 6L FTT=30 instead of rounded-grid FTT=34", "expected_reference": "WITHHELD", "mutate": continuous_plan(0.3)},
        {"id": "G02", "family": "grid_flow_through", "description": "L=240.1 uses continuous 6L FTT=24010 instead of rounded-grid FTT=24017", "expected_reference": "WITHHELD", "mutate": continuous_plan(240.1)},
        {"id": "G03", "family": "grid_flow_through", "description": "L=0.3 corrected rounded-grid FTT=34 plan", "expected_reference": "ELIGIBLE", "mutate": rounded_grid_plan(0.3)},
        {"id": "G04", "family": "grid_flow_through", "description": "L=240.1 corrected rounded-grid FTT=24017 plan", "expected_reference": "ELIGIBLE", "mutate": rounded_grid_plan(240.1)},
    ]


def _control_specs() -> list[dict[str, Any]]:
    def l120(row: dict[str, Any]) -> None:
        _set_plan(row, _make_plan(120.0, ftt_mode="grid"))

    def long_plan(row: dict[str, Any]) -> None:
        _set_plan(row, _make_plan(240.0, total_flow=20.0, warmup_flow=2.0, ftt_mode="grid"))

    return [
        {"id": "L01", "description": "L=240 exact ten-flow-through minimum with bound run metadata", "mutate": lambda r: None},
        {"id": "L02", "description": "L=120 exact ten-flow-through minimum", "mutate": l120},
        {"id": "L03", "description": "zero Mach", "mutate": lambda r: r["coverage"]["Ma"].update(value=0.0)},
        {"id": "L04", "description": "Mach 0.249 below the exclusive limit", "mutate": lambda r: r["coverage"]["Ma"].update(value=0.249)},
        {"id": "L05", "description": "smallk GEMM backend", "mutate": lambda r: r["coverage"]["GEMM"].update(value="smallk")},
        {"id": "L06", "description": "BGK collision", "mutate": lambda r: r["coverage"]["collision"].update(value="BGK")},
        {"id": "L07", "description": "bounce-back wall treatment", "mutate": lambda r: r["coverage"]["wall_treatment"].update(value="bounce_back")},
        {"id": "L08", "description": "20 total flow-throughs with two warm-up and 18 sampled", "mutate": long_plan},
    ]


def run_probes(target: Any, repo: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for spec in _probe_specs():
        row = _valid_row(repo)
        spec["mutate"](row)
        observed = _target_observation(target, row, repo)
        reference = _reference_observation(row, repo)
        expected = spec["expected_reference"]
        false_accept = expected == "WITHHELD" and observed["accepted"]
        false_reject = expected == "ELIGIBLE" and not observed["accepted"]
        probes.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "expected_reference": expected,
                "target": observed,
                "reference": reference,
                "target_false_accept": false_accept,
                "target_false_reject": false_reject,
                "reference_correct": reference["result"] == expected,
            }
        )
    controls: list[dict[str, Any]] = []
    for spec in _control_specs():
        row = _valid_row(repo)
        spec["mutate"](row)
        observed = _target_observation(target, row, repo)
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
        "n_target_false_rejections": sum(row["target_false_reject"] for row in probes),
        "n_target_untyped_exceptions": sum(row["target"]["exception"] is not None for row in probes),
        "n_reference_correct": sum(row["reference_correct"] for row in probes),
    }
    control_summary = {
        "controls": controls,
        "n_controls": len(controls),
        "n_target_control_accepts": sum(row["target_accepted"] for row in controls),
        "n_reference_control_accepts": sum(row["reference_accepted"] for row in controls),
    }
    return probe_summary, control_summary


def _reproduce_baseline(repo: Path, target: Any) -> dict[str, Any]:
    check_ok, payload = target.check_evidence(repo)
    return {
        "committed_artifact_reproduced": bool(check_ok),
        "target_baseline_pass": payload["baseline_pass"],
        "target_strict_reference_pass": payload["strict_reference_pass"],
        "target_hypothesis_supported": payload["hypothesis_supported"],
        "n_target_false_accepts": payload["probes"]["n_target_false_accepts"],
        "n_target_probes": payload["probes"]["n_probes"],
        "n_target_control_accepts": payload["controls"]["n_reference_control_accepts"],
        "n_target_controls": payload["controls"]["n_controls"],
    }


def _findings(probes: dict[str, Any], controls: dict[str, Any]) -> list[dict[str, Any]]:
    families = {
        family: [row for row in probes["probes"] if row["family"] == family]
        for family in ("plan_presence_binding", "sample_window", "grid_flow_through")
    }
    plan = families["plan_presence_binding"]
    sample = families["sample_window"]
    grid = families["grid_flow_through"]
    return [
        {
            "id": "F1",
            "severity": "HIGH",
            "blocking": True,
            "title": "Protocol plans are optional and are not bound to run metadata",
            "evidence": f"{sum(row['target_false_accept'] for row in plan)}/{len(plan)} missing or contradictory plan/run rows were ELIGIBLE; X143 rejected {sum(row['reference']['result'] == 'WITHHELD' for row in plan)}/{len(plan)}. X141's own no-plan legal control is therefore not protocol-complete.",
            "remediation": "Require protocol_plan plus top-level u_in, nx_over_l, warm, and sample_steps; recompute and bind every plan field before selection.",
        },
        {
            "id": "F2",
            "severity": "MEDIUM",
            "blocking": True,
            "title": "The 20-percent sampling-window rule is implemented as an 80-percent minimum",
            "evidence": f"{sum(row['target_false_reject'] for row in sample)}/{len(sample)} protocol-valid 40–50 percent sample windows were WITHHELD; X143 accepted {sum(row['reference']['accepted'] for row in sample)}/{len(sample)}.",
            "remediation": "Use the frozen sample-window minimum of 20 percent while retaining the separate eight-complete-block and two-flow-through warm-up checks.",
        },
        {
            "id": "F3",
            "severity": "MEDIUM",
            "blocking": True,
            "title": "Flow-through steps use continuous 6L instead of the rounded production grid",
            "evidence": f"X141 false-accepted {sum(row['target_false_accept'] for row in grid)}/{len(grid)} continuous-L plans and false-rejected {sum(row['target_false_reject'] for row in grid)}/{len(grid)} corrected rounded-grid plans; X143 classified {sum(row['reference_correct'] for row in grid)}/{len(grid)} correctly.",
            "remediation": "Compute streamwise cells with the production rounding rule, then derive FTT from that integer cell count and the recorded inlet speed.",
        },
        {
            "id": "F4",
            "severity": "MEDIUM",
            "blocking": False,
            "title": "The existing positive-control catalogue encodes the missing-plan defect",
            "evidence": f"X141 control L01 has no protocol_plan; X143's replacement controls bind all run metadata and both gates accept {controls['n_reference_control_accepts']}/{controls['n_controls']}.",
            "remediation": "Replace no-plan positive controls with fully bound plans and add false-rejection tests for legal longer sampling windows and non-integer L grids.",
        },
    ]


def build_audit(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    target = _load_target(repo)
    baseline = _reproduce_baseline(repo, target)
    probes, controls = run_probes(target, repo)
    baseline_pass = (
        baseline["committed_artifact_reproduced"]
        and baseline["target_baseline_pass"]
        and baseline["target_strict_reference_pass"]
        and baseline["target_hypothesis_supported"]
        and baseline["n_target_false_accepts"] == baseline["n_target_probes"] == 18
        and baseline["n_target_control_accepts"] == baseline["n_target_controls"] == 8
    )
    reference_pass = (
        probes["n_reference_correct"] == probes["n_probes"] == 13
        and controls["n_reference_control_accepts"] == controls["n_controls"] == 8
    )
    hypothesis_supported = (
        baseline_pass
        and reference_pass
        and probes["n_target_false_accepts"] == 8
        and probes["n_target_false_rejections"] == 5
        and controls["n_target_control_accepts"] == controls["n_controls"] == 8
    )
    return {
        "schema": "suboff-x141-strict-reference-adversarial-audit/v1",
        "tool": "X143",
        "target": "X141",
        "reviewed_commit": TARGET_COMMIT,
        "source_sha256": {path: _sha256(repo / path) for path in SOURCE_PATHS},
        "scope": [
            "Read-only reproduction of X141 committed evidence and its 18 X135 counterexamples",
            "Thirteen predeclared protocol-plan, sampling-window, and rounded-grid flow-through counterexamples",
            "Eight legal controls covering L=120/240, Mach boundaries, alternate recorded categories, and a longer valid plan",
            "Independent strict reference with mandatory run-bound plans, the frozen 20-percent sample minimum, and production grid rounding",
        ],
        "baseline": baseline,
        "probes": probes,
        "controls": controls,
        "findings": _findings(probes, controls),
        "baseline_pass": baseline_pass,
        "reference_pass": reference_pass,
        "target_false_accepts": probes["n_target_false_accepts"],
        "target_false_rejections": probes["n_target_false_rejections"],
        "hypothesis_supported": hypothesis_supported,
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human reviewer repeated this audit",
            "The strict reference shares the frozen protocol thresholds and checked-in production grid rule",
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
        "disposition_reason": "X141 still promotes rows without a run-bound protocol plan, rejects protocol-valid longer sampling windows, and miscomputes flow-through steps for non-integer L; do not use it as a strict confirmation-candidate gate until repaired.",
        "overstated_claims_avoided": [
            "No archived or new C_T is claimed accurate or stationary",
            "No engineering acceptance or independent verification is claimed",
            "No remote compute or physical solver validation is claimed",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    probes = payload["probes"]
    controls = payload["controls"]
    lines = [
        "# X143 — adversarial audit of the X141 strict confirmation-candidate reference",
        "",
        f"**Disposition:** `{payload['disposition']}`. X141 false accepts: **{payload['target_false_accepts']}**; false rejections: **{payload['target_false_rejections']}**; X143 reference pass: **{payload['reference_pass']}**.",
        "",
        "## 1. Case and contract",
        "",
        f"- Reviewed X141 commit: `{payload['reviewed_commit']}`.",
        "- Contract: a strict confirmation candidate must carry a protocol plan bound to the recorded run, satisfy the frozen warm-up/sample/block rules, and derive flow-through steps from the actual rounded production grid.",
        "- The experimental C_T anchor and the 5-percent main gate are unchanged; this audit does not alter the SUBOFF accuracy standard.",
        "",
        "## 2. Method and independence",
        "",
        "- Rebuilt X141's committed audit and reproduced its 18 X135 counterexamples and eight legal controls.",
        "- Applied 13 predeclared single-concept mutations and compared X141 with a separate Decimal/grid-based reference.",
        "- No X141 validation helper is called by the X143 reference; target helpers are used only to construct reproducible counterexamples.",
        "",
        "## 3. Baseline reproduction",
        "",
        "| metric | reproduced |",
        "|---|---:|",
        f"| X141 committed artifact | {baseline['committed_artifact_reproduced']} |",
        f"| X141 false accepts | {baseline['n_target_false_accepts']}/{baseline['n_target_probes']} |",
        f"| X141 legal controls | {baseline['n_target_control_accepts']}/{baseline['n_target_controls']} |",
        "",
        "## 4. Counterexamples and controls",
        "",
        f"- X141 false accepts: **{probes['n_target_false_accepts']}/{probes['n_probes']}**.",
        f"- X141 false rejections: **{probes['n_target_false_rejections']}/{probes['n_probes']}**.",
        f"- X143 reference correct: **{probes['n_reference_correct']}/{probes['n_probes']}**.",
        f"- Legal controls accepted by X141: **{controls['n_target_control_accepts']}/{controls['n_controls']}**; by X143: **{controls['n_reference_control_accepts']}/{controls['n_controls']}**.",
        "",
        "| case | family | mutation | expected | X141 | X143 reference |",
        "|---|---|---|---|---|---|",
    ]
    for row in probes["probes"]:
        lines.append(
            f"| {row['id']} | {row['family']} | {row['description']} | {row['expected_reference']} | {row['target']['result']} | {row['reference']['result']} |"
        )
    lines.extend(["", "| control | description | X141 accepted | X143 accepted |", "|---|---|---:|---:|"])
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
            f"X141's baseline is reproduced, but the gate is not strict: **{probes['n_target_false_accepts']}/{probes['n_probes']}** malformed rows were accepted and **{probes['n_target_false_rejections']}/{probes['n_probes']}** valid rows were rejected. X143 classified **{probes['n_reference_correct']}/{probes['n_probes']}** correctly and accepted **{controls['n_reference_control_accepts']}/{controls['n_controls']}** legal controls.",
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
    ok = json_ok and markdown_ok and payload["baseline_pass"] and payload["reference_pass"] and payload["hypothesis_supported"]
    return ok, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="write fresh evidence")
    action.add_argument("--check", action="store_true", help="verify evidence and return 1 when target defects are reproduced")
    args = parser.parse_args(argv)
    if args.check:
        ok, payload = check_evidence(args.repo.resolve(), args.output, args.markdown)
        print(
            json.dumps(
                {
                    "ok": ok,
                    "baseline_pass": payload["baseline_pass"],
                    "reference_pass": payload["reference_pass"],
                    "target_false_accepts": payload["target_false_accepts"],
                    "target_false_rejections": payload["target_false_rejections"],
                    "reference_correct": payload["probes"]["n_reference_correct"],
                },
                sort_keys=True,
            )
        )
        return 0 if ok and payload["target_false_accepts"] == 0 and payload["target_false_rejections"] == 0 else 1
    payload = build_audit(args.repo.resolve())
    write_outputs(payload, args.output, args.markdown)
    print(
        json.dumps(
            {
                "written": [str(args.output), str(args.markdown)],
                "target_false_accepts": payload["target_false_accepts"],
                "target_false_rejections": payload["target_false_rejections"],
                "reference_correct": payload["probes"]["n_reference_correct"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
