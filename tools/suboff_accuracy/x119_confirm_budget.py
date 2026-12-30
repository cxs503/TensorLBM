#!/usr/bin/env python3
"""X119: protocol-compliant SUBOFF confirmation-budget planner.

The planner reads checked-in raw throughput evidence, recomputes the frozen
stationarity step budget, and separates cost-only arithmetic from a validated
configuration selection.  It never promotes a row with missing Ma, lattice,
GEMM, checkpoint, Reynolds-number, collision, or wall-treatment evidence to a
cheapest-path recommendation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

U_IN = 0.06
NX_OVER_L = 6.0
WARMUP_FLOW_THROUGHS = 2.0
MIN_SAMPLE_BLOCKS = 8
MIN_TOTAL_FLOW_THROUGHS = 10
MIN_SAMPLE_FRACTION = 0.8
REQUIRED_SELECTION_DIMENSIONS = (
    "L",
    "Ma",
    "lattice",
    "GEMM",
    "checkpoint",
    "Re",
    "collision",
    "wall_treatment",
)

DEFAULT_JSON = Path("docs/suboff_accuracy/X119_confirm_budget.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X119_confirm_budget.md")


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonempty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON evidence: {path}") from exc


def _source_record(repo: Path, relative_path: str) -> dict[str, str]:
    path = repo / relative_path
    if not path.is_file():
        raise ValueError(f"missing evidence file: {relative_path}")
    return {"path": relative_path, "sha256": _sha256(path)}


def flow_through_steps(
    L: float, u_in: float = U_IN, nx_over_l: float = NX_OVER_L
) -> int:
    """Return conservative lattice steps for one flow-through."""
    length = _positive_float("L", L)
    speed = _positive_float("u_in", u_in)
    nx_ratio = _positive_float("nx_over_l", nx_over_l)
    raw = length * nx_ratio / speed
    nearest = round(raw)
    if abs(raw - nearest) <= 1e-12 * max(1.0, raw):
        return int(nearest)
    return int(math.ceil(raw))


def protocol_plan(
    L: float, u_in: float = U_IN, nx_over_l: float = NX_OVER_L
) -> dict[str, Any]:
    """Build the minimum plan satisfying the frozen stationarity protocol."""
    steps_per_flow = flow_through_steps(L, u_in, nx_over_l)
    warmup_steps = int(math.ceil(WARMUP_FLOW_THROUGHS * steps_per_flow))
    total_steps = MIN_TOTAL_FLOW_THROUGHS * steps_per_flow
    sample_steps = total_steps - warmup_steps
    plan = {
        "L": _positive_float("L", L),
        "u_in": _positive_float("u_in", u_in),
        "nx_over_l": _positive_float("nx_over_l", nx_over_l),
        "steps_per_flow_through": steps_per_flow,
        "warmup_flow_throughs": WARMUP_FLOW_THROUGHS,
        "warmup_steps": warmup_steps,
        "sample_flow_through_blocks": MIN_SAMPLE_BLOCKS,
        "sample_steps": sample_steps,
        "sample_fraction": sample_steps / total_steps,
        "total_flow_throughs": MIN_TOTAL_FLOW_THROUGHS,
        "total_steps": total_steps,
    }
    validate_protocol_plan(plan)
    return plan


def validate_protocol_plan(plan: dict[str, Any]) -> None:
    """Reject warm-up/sample plans that cannot meet the frozen protocol."""
    required = {
        "warmup_flow_throughs",
        "sample_flow_through_blocks",
        "sample_fraction",
        "total_flow_throughs",
        "total_steps",
    }
    missing = sorted(required - set(plan))
    if missing:
        raise ValueError(f"missing protocol fields: {missing}")
    warmup = _positive_float("warmup_flow_throughs", plan["warmup_flow_throughs"])
    blocks = _positive_int("sample_flow_through_blocks", plan["sample_flow_through_blocks"])
    fraction = _positive_float("sample_fraction", plan["sample_fraction"])
    total_flow = _positive_float("total_flow_throughs", plan["total_flow_throughs"])
    _positive_int("total_steps", plan["total_steps"])
    if warmup < WARMUP_FLOW_THROUGHS:
        raise ValueError("warmup must be at least two flow-throughs")
    if blocks < MIN_SAMPLE_BLOCKS:
        raise ValueError("at least eight sampled flow-through blocks are required")
    if fraction < MIN_SAMPLE_FRACTION:
        raise ValueError("sample window must be at least 20 percent of total steps")
    if total_flow < MIN_TOTAL_FLOW_THROUGHS:
        raise ValueError("at least ten total flow-throughs are required")


def budget_from_step_time(
    s_per_step: float,
    steps: int,
    *,
    nodes: int | None = 1,
    procs: int | None = None,
) -> dict[str, Any]:
    """Compute wall time and node-hours without mixing the two quantities."""
    seconds_per_step = _positive_float("s_per_step", s_per_step)
    n_steps = _positive_int("steps", steps)
    wall_s = seconds_per_step * n_steps
    result: dict[str, Any] = {
        "s_per_step": seconds_per_step,
        "steps": n_steps,
        "wall_s": wall_s,
        "wall_h": wall_s / 3600.0,
        "nodes": None,
        "node_hours": None,
        "procs": None,
        "rank_hours": None,
    }
    if nodes is not None:
        n_nodes = _positive_int("nodes", nodes)
        result["nodes"] = n_nodes
        result["node_hours"] = result["wall_h"] * n_nodes
    if procs is not None:
        n_procs = _positive_int("procs", procs)
        result["procs"] = n_procs
        result["rank_hours"] = result["wall_h"] * n_procs
    return result


def load_target_anchor(repo: Path) -> dict[str, Any]:
    """Recompute the main anchor from checked-in reference data only."""
    case_path = repo / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    case = _load_json(case_path)
    conventions = case["reference_recomputation_paths"]["conventions"]
    length_m = _positive_float("L_max_m", conventions["L_max_m"])
    nu_m2_s = _positive_float("nu_m2_s", conventions["nu_m2_s"])
    rho = _positive_float("rho_kg_m3", conventions["rho_kg_m3"])
    wsa = _positive_float("WSA_m2", conventions["WSA_m2"])
    anchors = [anchor for anchor in case["anchors"] if anchor.get("id") == "A1"]
    if len(anchors) != 1:
        raise ValueError("case must contain exactly one A1 main anchor")
    speed_kn = _positive_float("anchor speed_kn", anchors[0]["speed_kn"])

    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    candidates = [
        point
        for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if point.hull_type == "bare_hull" and abs(point.speed_knots - speed_kn) <= 0.02
    ]
    if len(candidates) != 1:
        raise ValueError("main anchor must match exactly one bare-hull table point")
    point = candidates[0]
    speed_mps = point.speed_mps
    re = speed_mps * length_m / nu_m2_s
    ct = point.resistance_n / (0.5 * rho * speed_mps**2 * wsa)
    return {
        "Re": re,
        "C_T_case_wsa": ct,
        "speed_kn": point.speed_knots,
        "speed_mps": speed_mps,
        "resistance_n": point.resistance_n,
        "L_m": length_m,
        "WSA_m2": wsa,
        "rho_kg_m3": rho,
        "nu_m2_s": nu_m2_s,
        "source": "benchmarks/LBM-SUBOFF-BENCH/case.json + src/tensorlbm/suboff_reference_data.py",
    }


def _coverage(
    *,
    L: float,
    Re: float | None,
    collision: str | None = None,
    L_recorded: bool = True,
    extra_reasons: list[str] | None = None,
) -> dict[str, Any]:
    reasons = [
        "Ma_not_recorded",
        "lattice_not_recorded",
        "GEMM_backend_not_recorded",
        "checkpoint_not_recorded",
        "wall_treatment_not_recorded",
    ]
    if not L_recorded:
        reasons.append("L_not_recorded_in_raw_rung")
    if Re is None:
        reasons.append("Re_not_recorded")
    if collision is None:
        reasons.append("collision_not_recorded")
    if extra_reasons:
        reasons.extend(extra_reasons)
    return {
        "L": {"status": "REAL" if L_recorded else "WITHHELD", "value": L if L_recorded else None},
        "Ma": {"status": "WITHHELD", "value": None},
        "lattice": {"status": "WITHHELD", "value": None},
        "GEMM": {"status": "WITHHELD", "value": None},
        "checkpoint": {"status": "WITHHELD", "value": None},
        "Re": {"status": "REAL" if Re is not None else "WITHHELD", "value": Re},
        "collision": {
            "status": "REAL" if collision is not None else "WITHHELD",
            "value": collision,
        },
        "wall_treatment": {"status": "WITHHELD", "value": None},
        "withheld_reasons": sorted(set(reasons)),
    }


def _selection_status(
    coverage: dict[str, Any], target_re: float, budget_grade: str | None = None
) -> str:
    for dimension in REQUIRED_SELECTION_DIMENSIONS:
        if coverage[dimension]["status"] != "REAL":
            return "WITHHELD"
    if budget_grade not in {"A", "B"}:
        return "WITHHELD"
    if not math.isclose(float(coverage["Re"]["value"]), target_re, rel_tol=1e-12):
        return "WITHHELD"
    return "ELIGIBLE"


def load_bench_l2401(repo: Path) -> dict[str, Any]:
    """Load the six successful L=240 single-node repeats from raw evidence."""
    paths = sorted((repo / "docs/evidence/bench_l2401").glob("node-*.json"))
    if len(paths) != 3:
        raise ValueError("expected exactly three raw L=240 evidence files")
    rows: list[dict[str, Any]] = []
    source_records: list[dict[str, str]] = []
    measured_hashes: set[str] = set()
    for path in paths:
        relative = str(path.relative_to(repo))
        source_records.append(_source_record(repo, relative))
        doc = _load_json(path)
        config = doc["config"]
        solver = doc["solver"]
        measured_hashes.add(_nonempty_string("solver source_sha256", solver["source_sha256"]))
        for repeat in doc.get("repeats", []):
            if repeat.get("returncode") != 0:
                raise ValueError("all raw L=240 repeats must have returncode zero")
            sres = repeat.get("sres") or {}
            if not sres:
                raise ValueError("successful raw L=240 repeat lacks solver result")
            rows.append(
                {
                    "L": _positive_float("L", sres["L"]),
                    "P": _positive_int("P", sres["P"]),
                    "steps": _positive_int("steps", sres["steps"]),
                    "s_per_step": _positive_float("ms_per_step", sres["ms_per_step"]) / 1000.0,
                    "cells": _positive_int("n_cells", sres["n_cells"]),
                    "u_in": _positive_float("u_in", sres["u_in"]),
                    "Re": _positive_float("re", sres["re"]),
                }
            )
    if len(rows) != 6:
        raise ValueError("expected exactly six successful raw L=240 repeats")
    invariants = {"L", "P", "steps", "cells", "u_in", "Re"}
    for field in invariants:
        if len({row[field] for row in rows}) != 1:
            raise ValueError(f"raw L=240 repeats disagree on {field}")
    if len(measured_hashes) != 1:
        raise ValueError("raw L=240 repeats disagree on measured solver source hash")
    first = rows[0]
    values = [row["s_per_step"] for row in rows]
    mean_s = statistics.fmean(values)
    plan = protocol_plan(first["L"], first["u_in"])
    budget = budget_from_step_time(mean_s, plan["total_steps"], nodes=1, procs=first["P"])
    low = budget_from_step_time(min(values), plan["total_steps"], nodes=1, procs=first["P"])
    high = budget_from_step_time(max(values), plan["total_steps"], nodes=1, procs=first["P"])
    current_source = repo / "src/tensorlbm/suboff_fast_cpu.py"
    current_hash = _sha256(current_source) if current_source.is_file() else None
    measured_hash = next(iter(measured_hashes))
    source_reasons: list[str] = []
    if current_hash is None:
        source_reasons.append("current_source_not_available")
    elif current_hash != measured_hash:
        source_reasons.append("measured_source_hash_differs_from_current")
    coverage = _coverage(
        L=first["L"],
        Re=first["Re"],
        extra_reasons=source_reasons,
    )
    return {
        "id": "l240_single_node_six_repeats",
        "hardware_class": "CPU",
        "step_semantics": "lattice_step",
        "L": first["L"],
        "Re": first["Re"],
        "u_in": first["u_in"],
        "cells": first["cells"],
        "procs": first["P"],
        "nodes": 1,
        "measured_steps": first["steps"],
        "n_repeats": len(rows),
        "s_per_step": mean_s,
        "s_per_step_min": min(values),
        "s_per_step_max": max(values),
        "repeat_range_pct": (max(values) - min(values)) / mean_s * 100.0,
        "throughput_grade": "A",
        "budget_grade": "B",
        "budget": budget,
        "budget_envelope": {"low_wall_h": low["wall_h"], "high_wall_h": high["wall_h"]},
        "coverage": coverage,
        "source_files": source_records,
        "measured_source_sha256": measured_hash,
        "current_source_sha256": current_hash,
        "source_hash_match": current_hash == measured_hash,
        "note": "Throughput is measured; the 240000-step wall time is an extrapolation.",
    }


def load_two_node_l240(repo: Path) -> dict[str, Any]:
    """Load the carried-over two-node L=240 point without upgrading its grade."""
    rung_rel = "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"
    summary_rel = "docs/evidence/mn_r3/summary_mnr3a_17.json"
    rung = _load_json(repo / rung_rel)
    summary = _load_json(repo / summary_rel)
    if int(summary["rc"]) != 0 or len(summary.get("runs", [])) != 1:
        raise ValueError("two-node evidence must contain one successful run")
    run = summary["runs"][0]
    nodes = _positive_int("n_nodes", run["n_nodes"])
    procs = _positive_int("P", run["P"])
    p_local = _positive_int("p_local", run["p_local"])
    steps_done = _positive_int("steps_done", run["steps_done"])
    steps = _positive_int("steps", run["steps"])
    if steps_done != steps:
        raise ValueError("two-node evidence did not complete its declared steps")
    if nodes != 2 or procs != 32 or p_local != 16:
        raise ValueError("two-node evidence configuration changed")
    L = _positive_float("L", rung["L"])
    if not math.isclose(L, _positive_float("summary L", run["L"]), rel_tol=1e-12):
        raise ValueError("two-node evidence files disagree on L")
    u_in = U_IN
    s_per_step = _positive_float("ms_step_mean", rung["ms_step_mean"]) / 1000.0
    plan = protocol_plan(L, u_in)
    budget = budget_from_step_time(s_per_step, plan["total_steps"], nodes=nodes, procs=procs)
    coverage = _coverage(
        L=L,
        Re=None,
        extra_reasons=[
            "carried_over_point",
            "allocation_confounded",
            "u_in_not_recorded_budget_conditional",
        ],
    )
    return {
        "id": "l240_two_node_carried_over",
        "hardware_class": "CPU",
        "step_semantics": "lattice_step",
        "L": L,
        "Re": None,
        "u_in": u_in,
        "u_in_basis": "planner default; not recorded in the two-node raw evidence",
        "procs": procs,
        "procs_per_node": p_local,
        "nodes": nodes,
        "measured_steps": steps_done,
        "s_per_step": s_per_step,
        "throughput_grade": "B",
        "budget_grade": "B",
        "budget": budget,
        "coverage": coverage,
        "source_files": [
            _source_record(repo, rung_rel),
            _source_record(repo, summary_rel),
        ],
        "note": "Carried-over 2000-step point; long-run wall time remains extrapolated.",
    }


def load_fast_reference_l240(repo: Path) -> dict[str, Any]:
    """Load the failed-probe fast reference as Grade C, never as a measurement."""
    rung_rel = "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"
    summary_rel = "docs/evidence/mn_r3/summary_mnr3a_4.json"
    rung = _load_json(repo / rung_rel)
    summary = _load_json(repo / summary_rel)
    rc = int(summary["rc"])
    completed = len(summary.get("runs", []))
    if rc != 255 or completed != 0:
        raise ValueError("fast reference provenance changed; expected failed probe with no runs")
    s_per_step = _positive_float("ref_single_node_ms", rung["ref_single_node_ms"]) / 1000.0
    L = 240.0
    plan = protocol_plan(L, U_IN)
    budget = budget_from_step_time(s_per_step, plan["total_steps"], nodes=1, procs=None)
    coverage = _coverage(
        L=L,
        Re=None,
        L_recorded=False,
        extra_reasons=[
            "failed_probe_reference",
            "carried_over_reference",
            "u_in_not_recorded_budget_conditional",
        ],
    )
    return {
        "id": "l240_fast_reference_failed_probe",
        "hardware_class": "CPU",
        "step_semantics": "lattice_step",
        "L": L,
        "L_basis": "campaign context; L is not recorded in the fast-reference raw rung",
        "Re": None,
        "u_in": U_IN,
        "u_in_basis": "planner default; not recorded in the fast-reference raw evidence",
        "procs": None,
        "procs_context": 16,
        "procs_basis": "campaign context suggests 16; not recorded in the fast-reference raw rung",
        "nodes": 1,
        "measured_steps": 0,
        "completed_runs": completed,
        "rc": rc,
        "s_per_step": s_per_step,
        "throughput_grade": "C",
        "budget_grade": "C",
        "budget": budget,
        "coverage": coverage,
        "source_files": [
            _source_record(repo, rung_rel),
            _source_record(repo, summary_rel),
        ],
        "note": "Reference only; the source probe failed and completed zero runs.",
    }


def load_ad_l120(repo: Path) -> dict[str, Any]:
    """Load the L=120 AD timed loop as a non-confirmation cost indication."""
    rel = "docs/evidence/ad_opt120/timing.json"
    doc = _load_json(repo / rel)
    fast = doc["fast"]
    L = _positive_float("L", fast["L"])
    u_in = _positive_float("u_in", fast["u_in"])
    re = _positive_float("re", fast["re"])
    procs = _positive_int("P", fast["P"])
    measured_steps = _positive_int("steps", fast["steps"])
    s_per_step = _positive_float("ms_per_step", fast["ms_per_step"]) / 1000.0
    plan = protocol_plan(L, u_in)
    budget = budget_from_step_time(s_per_step, plan["total_steps"], nodes=None, procs=procs)
    coverage = _coverage(
        L=L,
        Re=re,
        extra_reasons=["different_executor", "short_timed_loop", "node_count_not_recorded"],
    )
    return {
        "id": "l120_ad_timed_loop",
        "hardware_class": "CPU",
        "step_semantics": "lattice_step",
        "L": L,
        "Re": re,
        "u_in": u_in,
        "procs": procs,
        "nodes": None,
        "measured_steps": measured_steps,
        "s_per_step": s_per_step,
        "throughput_grade": "B",
        "budget_grade": "C",
        "budget": budget,
        "coverage": coverage,
        "source_files": [_source_record(repo, rel)],
        "note": "Different executor and short timed loop; not accuracy-equivalent.",
    }


def load_gpu_l90_pilot(repo: Path) -> dict[str, Any]:
    """Load the L=90 pilot but withhold a lattice-step budget."""
    rel = "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"
    doc = _load_json(repo / rel)
    runtime = doc["runtime_observations"]
    s_per_root_step = _positive_float(
        "seconds_per_root_step", runtime["seconds_per_root_step"]
    )
    root_steps = _positive_int("root_steps_advanced", runtime["root_steps_advanced"])
    case = _nonempty_string("case", doc["case"])
    import re

    match = re.search(r"\bL(\d+)\b", case)
    re_match = re.search(r"\bRe=(\d+(?:\.\d+)?)\b", case)
    if match is None or re_match is None:
        raise ValueError("cannot parse L/Re from mixed-precision pilot case")
    L = float(match.group(1))
    re = float(re_match.group(1))
    coverage = _coverage(
        L=L,
        Re=re,
        extra_reasons=["root_step_not_lattice_step", "pilot_only", "no_resistance_result"],
    )
    return {
        "id": "l90_mixed_precision_pilot",
        "hardware_class": "accelerator",
        "step_semantics": "root_step",
        "L": L,
        "Re": re,
        "u_in": None,
        "procs": None,
        "nodes": None,
        "measured_steps": root_steps,
        "s_per_step": s_per_root_step,
        "throughput_grade": "C",
        "budget_grade": None,
        "budget": None,
        "selection_status": "NOT_SUPPORTED",
        "coverage": coverage,
        "source_files": [_source_record(repo, rel)],
        "note": "Root-step timing cannot be converted to a uniform lattice-step budget.",
    }


def aggregate_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count REAL/WITHHELD coverage for each selection dimension."""
    out: dict[str, Any] = {}
    for dimension in REQUIRED_SELECTION_DIMENSIONS:
        counts = {"REAL": 0, "WITHHELD": 0, "NOT_SUPPORTED": 0}
        for row in rows:
            status = row["coverage"][dimension]["status"]
            if status not in counts:
                raise ValueError(f"unknown coverage status: {status}")
            counts[status] += 1
        out[dimension] = counts
    return out


def build_payload(repo: Path) -> dict[str, Any]:
    """Build the complete machine-readable budget and coverage payload."""
    repo = repo.resolve()
    target = load_target_anchor(repo)
    rows = [
        load_bench_l2401(repo),
        load_two_node_l240(repo),
        load_fast_reference_l240(repo),
        load_ad_l120(repo),
        load_gpu_l90_pilot(repo),
    ]
    for row in rows:
        if "selection_status" not in row:
            row["selection_status"] = _selection_status(
                row["coverage"], target["Re"], row.get("budget_grade")
            )
    eligible = [
        row["id"]
        for row in rows
        if row["selection_status"] == "ELIGIBLE" and row.get("budget") is not None
    ]
    cost_rows = [row for row in rows if row.get("budget") is not None]
    return {
        "schema": "suboff-confirmation-budget/v1",
        "tool": "X119",
        "status": "NO_VALIDATED_CHEAPEST_PATH" if not eligible else "CANDIDATES_AVAILABLE",
        "physical_validation": False,
        "cfd_validation": False,
        "protocol": {
            "warmup_flow_throughs": WARMUP_FLOW_THROUGHS,
            "sample_flow_through_blocks": MIN_SAMPLE_BLOCKS,
            "minimum_total_flow_throughs": MIN_TOTAL_FLOW_THROUGHS,
            "minimum_sample_fraction": MIN_SAMPLE_FRACTION,
            "l240_minimum_plan": protocol_plan(240.0, U_IN),
            "five_flow_through_plan_accepted": False,
        },
        "target_anchor": target,
        "summary": {
            "n_evidence_rows": len(rows),
            "n_rows_with_cost_only_budget": len(cost_rows),
            "n_selection_eligible": len(eligible),
            "validated_cheapest": None if not eligible else min(
                eligible,
                key=lambda row_id: next(
                    row["budget"]["wall_h"] for row in rows if row["id"] == row_id
                ),
            ),
        },
        "selection_gate": {
            "required_dimensions": list(REQUIRED_SELECTION_DIMENSIONS),
            "eligible_rows": eligible,
            "rule": "A row is eligible only when every required dimension is REAL, budget grade is A/B, Re matches the main anchor, and a lattice-step budget exists.",
            "cost_only_order_is_not_a_recommendation": True,
        },
        "coverage_matrix": aggregate_coverage(rows),
        "evidence_rows": rows,
        "cost_only_rows": [
            {
                "id": row["id"],
                "L": row["L"],
                "wall_h": row["budget"]["wall_h"],
                "node_hours": row["budget"]["node_hours"],
                "rank_hours": row["budget"]["rank_hours"],
                "comparability_group": f"L={row['L']:g}/{row['step_semantics']}",
                "budget_grade": row["budget_grade"],
                "selection_status": row["selection_status"],
            }
            for row in cost_rows
        ],
        "checks_not_run": [
            "remote solver execution",
            "independent run-length wall-clock validation",
            "main-anchor C_T accuracy or stationarity",
            "same-batch Ma/lattice/GEMM/checkpoint factorial sweep",
        ],
        "independence_limitations": [
            "same executor and working-tree context",
            "no second model or independent reviewer",
            "cost arithmetic only; no new physical validation",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the budget payload without introducing hand-copied numbers."""
    p = payload
    target = p["target_anchor"]
    plan = p["protocol"]["l240_minimum_plan"]
    lines = [
        "# X119 — protocol-compliant SUBOFF confirmation budget",
        "",
        f"**Status:** `{p['status']}`. No evidence row is promoted to a validated cheapest path.",
        "",
        "## Frozen protocol budget",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Warm-up flow-throughs | {plan['warmup_flow_throughs']:.0f} |",
        f"| Sampled flow-through blocks | {plan['sample_flow_through_blocks']:.0f} |",
        f"| Minimum total flow-throughs | {plan['total_flow_throughs']:.0f} |",
        f"| L=240 steps per flow-through | {plan['steps_per_flow_through']} |",
        f"| L=240 minimum total steps | {plan['total_steps']} |",
        f"| Sample fraction | {plan['sample_fraction']:.1%} |",
        "",
        "A five-flow-through plan is rejected: after two warm-up flow-throughs it leaves only three sampled blocks, below the frozen eight-block requirement.",
        "",
        "## Main anchor binding",
        "",
        f"- Re = {target['Re']:.10e}",
        f"- C_T on the case WSA basis = {target['C_T_case_wsa']:.12g}",
        f"- Speed = {target['speed_kn']:.2f} kn ({target['speed_mps']:.9f} m/s)",
        f"- Resistance = {target['resistance_n']:.4f} N",
        "",
        "## Cost-only evidence",
        "",
        "| Evidence | L | Re | s/step | Target steps | Wall h | Node h | Throughput grade | Budget grade | Selection |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in p["evidence_rows"]:
        budget = row.get("budget")
        wall_h = "n/a" if budget is None else f"{budget['wall_h']:.4f}"
        node_h = "n/a" if budget is None or budget["node_hours"] is None else f"{budget['node_hours']:.4f}"
        target_steps = "n/a" if budget is None else str(budget["steps"])
        re_text = "n/a" if row["Re"] is None else f"{row['Re']:.0f}"
        lines.append(
            f"| {row['id']} | {row['L']:.0f} | {re_text} | {row['s_per_step']:.6f} | "
            f"{target_steps} | {wall_h} | {node_h} | {row['throughput_grade']} | "
            f"{row['budget_grade'] or 'n/a'} | {row['selection_status']} |"
        )
    lines.extend(
        [
            "",
            "Rows are not ranked across different L or step semantics. `cost_only_rows` in the JSON is arithmetic only and is explicitly not a recommendation.",
            "",
            "## L=240 sensitivity",
            "",
            "| Evidence | Low wall h | Mean/reference wall h | High wall h | Basis |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in p["evidence_rows"]:
        if row["L"] != 240.0 or row.get("budget") is None:
            continue
        envelope = row.get("budget_envelope")
        low = envelope["low_wall_h"] if envelope else row["budget"]["wall_h"]
        high = envelope["high_wall_h"] if envelope else row["budget"]["wall_h"]
        lines.append(
            f"| {row['id']} | {low:.4f} | {row['budget']['wall_h']:.4f} | {high:.4f} | {row['note']} |"
        )
    lines.extend(
        [
            "",
            "## Coverage gate",
            "",
            "| Dimension | REAL | WITHHELD | NOT_SUPPORTED |",
            "|---|---:|---:|---:|",
        ]
    )
    for dimension, counts in p["coverage_matrix"].items():
        lines.append(
            f"| {dimension} | {counts['REAL']} | {counts['WITHHELD']} | {counts['NOT_SUPPORTED']} |"
        )
    lines.extend(
        [
            "",
            "All rows are missing at least one required dimension. The six-repeat L=240 row also records a measured solver source hash that differs from the current source hash, so its GEMM routing cannot be transferred silently to the current executor.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x119_confirm_budget.py",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x119_confirm_budget.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x119_test_confirm_budget.py",
            "```",
            "",
            "## Limitations",
            "",
            "- No solver steps or remote jobs were run for this budget audit.",
            "- Long-run wall times are extrapolations from 200–2000 measured steps.",
            "- No row has complete Ma/lattice/GEMM/checkpoint evidence at the main-anchor Re.",
            "- Independent run-length validation and independent review remain not run/pending.",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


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
        if not json_ok or not md_ok:
            print("X119 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X119 --check PASS")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X119 wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
