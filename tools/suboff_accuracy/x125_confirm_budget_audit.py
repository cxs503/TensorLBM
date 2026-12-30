"""X125 adversarial audit of the X119 SUBOFF confirmation-budget gate.

The audit independently reconstructs the five archived cost rows, then applies
predeclared counterexamples to X119's protocol validator and selection gate.
It does not run a flow solver and does not claim physical C_T accuracy.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Callable

DEFAULT_JSON = Path("docs/suboff_accuracy/X125_confirm_budget_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X125_confirm_budget_audit.md")
REL_TOL = 1e-12
ABS_TOL = 1e-15


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_x119(repo: Path) -> Any:
    path = repo / "tools/suboff_accuracy/x119_confirm_budget.py"
    spec = importlib.util.spec_from_file_location("x125_target_x119", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load X119 module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table14_points(path: Path) -> list[dict[str, Any]]:
    """Extract literal Table 14 constructor arguments without importing X119."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id != "SUBOFF_TOW_TANK_RESISTANCE_TABLE14" or node.value is None:
            continue
        rows: list[dict[str, Any]] = []
        for call in node.value.elts:
            if not isinstance(call, ast.Call) or len(call.args) < 4:
                raise ValueError("unexpected Table 14 constructor")
            rows.append(
                {
                    "hull_type": ast.literal_eval(call.args[0]),
                    "configuration": ast.literal_eval(call.args[1]),
                    "speed_knots": float(ast.literal_eval(call.args[2])),
                    "resistance_n": float(ast.literal_eval(call.args[3])),
                }
            )
        return rows
    raise ValueError("Table 14 registry not found")


def _ceil_div_steps(domain_cells: float, u_in: float) -> int:
    return int(math.ceil(domain_cells / u_in))


def _budget(s_per_step: float, steps: int, nodes: int | None, procs: int | None) -> dict[str, Any]:
    wall_s = s_per_step * steps
    return {
        "s_per_step": s_per_step,
        "steps": steps,
        "wall_s": wall_s,
        "wall_h": wall_s / 3600.0,
        "nodes": nodes,
        "node_hours": None if nodes is None else wall_s * nodes / 3600.0,
        "procs": procs,
        "rank_hours": None if procs is None else wall_s * procs / 3600.0,
    }


def independent_recompute(repo: Path) -> dict[str, Any]:
    """Recompute X119 numeric claims directly from frozen raw evidence."""
    repo = repo.resolve()
    case = _load_json(repo / "benchmarks/LBM-SUBOFF-BENCH/case.json")
    conv = case["reference_recomputation_paths"]["conventions"]
    anchors = [a for a in case["anchors"] if a.get("id") == "A1"]
    if len(anchors) != 1:
        raise ValueError("expected exactly one A1 anchor")
    speed_kn = float(anchors[0]["speed_kn"])
    points = _table14_points(repo / "src/tensorlbm/suboff_reference_data.py")
    candidates = [
        p
        for p in points
        if p["hull_type"] == "bare_hull" and abs(p["speed_knots"] - speed_kn) <= 0.02
    ]
    if len(candidates) != 1:
        raise ValueError("A1 does not match exactly one bare-hull Table 14 point")
    point = candidates[0]
    speed_mps = point["speed_knots"] * float(conv["kn_to_ms"])
    length = float(conv["L_max_m"])
    nu = float(conv["nu_m2_s"])
    rho = float(conv["rho_kg_m3"])
    wsa = float(conv["WSA_m2"])
    target = {
        "Re": speed_mps * length / nu,
        "C_T_case_wsa": point["resistance_n"] / (0.5 * rho * speed_mps**2 * wsa),
        "speed_kn": point["speed_knots"],
        "speed_mps": speed_mps,
        "resistance_n": point["resistance_n"],
    }

    bench_paths = sorted((repo / "docs/evidence/bench_l2401").glob("node-*.json"))
    if len(bench_paths) != 3:
        raise ValueError("expected three L=240 raw files")
    bench: list[dict[str, Any]] = []
    bench_hashes: list[str] = []
    for path in bench_paths:
        bench_hashes.append(_sha256(path))
        doc = _load_json(path)
        for repeat in doc["repeats"]:
            sres = repeat["sres"]
            bench.append(
                {
                    "L": float(sres["L"]),
                    "P": int(sres["P"]),
                    "steps": int(sres["steps"]),
                    "s_per_step": float(sres["ms_per_step"]) / 1000.0,
                    "u_in": float(sres["u_in"]),
                    "Re": float(sres["re"]),
                    "domain_cells": float(sres["grid"][2]),
                }
            )
    if len(bench) != 6:
        raise ValueError("expected six successful L=240 repeats")
    first = bench[0]
    values = [r["s_per_step"] for r in bench]
    mean_s = sum(values) / len(values)
    ftt = _ceil_div_steps(first["domain_cells"], first["u_in"])
    bench_budget = _budget(mean_s, 10 * ftt, 1, first["P"])
    bench_row = {
        "L": first["L"],
        "Re": first["Re"],
        "u_in": first["u_in"],
        "measured_steps": first["steps"],
        "s_per_step": mean_s,
        "s_per_step_min": min(values),
        "s_per_step_max": max(values),
        "repeat_range_pct": (max(values) - min(values)) / mean_s * 100.0,
        "budget": bench_budget,
        "budget_envelope": {
            "low_wall_h": _budget(min(values), 10 * ftt, 1, first["P"])["wall_h"],
            "high_wall_h": _budget(max(values), 10 * ftt, 1, first["P"])["wall_h"],
        },
        "source_hashes": bench_hashes,
    }

    two_rung_rel = "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"
    two_summary_rel = "docs/evidence/mn_r3/summary_mnr3a_17.json"
    two_rung = _load_json(repo / two_rung_rel)
    two_summary = _load_json(repo / two_summary_rel)
    two_run = two_summary["runs"][0]
    two_s = float(two_rung["ms_step_mean"]) / 1000.0
    two_ftt = _ceil_div_steps(float(two_run["shape"][2]), 0.06)
    two_row = {
        "L": float(two_rung["L"]),
        "Re": None,
        "u_in": 0.06,
        "measured_steps": int(two_run["steps_done"]),
        "s_per_step": two_s,
        "budget": _budget(two_s, 10 * two_ftt, int(two_run["n_nodes"]), int(two_run["P"])),
        "source_hashes": [_sha256(repo / two_rung_rel), _sha256(repo / two_summary_rel)],
    }

    fast_rung_rel = "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"
    fast_summary_rel = "docs/evidence/mn_r3/summary_mnr3a_4.json"
    fast_rung = _load_json(repo / fast_rung_rel)
    fast_summary = _load_json(repo / fast_summary_rel)
    fast_s = float(fast_rung["ref_single_node_ms"]) / 1000.0
    fast_row = {
        "L": 240.0,
        "Re": None,
        "u_in": 0.06,
        "measured_steps": 0,
        "s_per_step": fast_s,
        "budget": _budget(fast_s, 10 * _ceil_div_steps(6.0 * 240.0, 0.06), 1, None),
        "source_hashes": [_sha256(repo / fast_rung_rel), _sha256(repo / fast_summary_rel)],
    }

    ad_rel = "docs/evidence/ad_opt120/timing.json"
    ad = _load_json(repo / ad_rel)
    ad_fast = ad["fast"]
    ad_s = float(ad_fast["ms_per_step"]) / 1000.0
    ad_ftt = _ceil_div_steps(float(ad_fast["grid"][2]), float(ad_fast["u_in"]))
    ad_row = {
        "L": float(ad_fast["L"]),
        "Re": float(ad_fast["re"]),
        "u_in": float(ad_fast["u_in"]),
        "measured_steps": int(ad_fast["steps"]),
        "s_per_step": ad_s,
        "budget": _budget(ad_s, 10 * ad_ftt, None, int(ad_fast["P"])),
        "source_hashes": [_sha256(repo / ad_rel)],
    }

    gpu_rel = "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"
    gpu = _load_json(repo / gpu_rel)
    gpu_row = {
        "L": 90.0,
        "Re": 1000000.0,
        "u_in": None,
        "measured_steps": int(gpu["runtime_observations"]["root_steps_advanced"]),
        "s_per_step": float(gpu["runtime_observations"]["seconds_per_root_step"]),
        "budget": None,
        "source_hashes": [_sha256(repo / gpu_rel)],
    }
    return {
        "target_anchor": target,
        "rows": {
            "l240_single_node_six_repeats": bench_row,
            "l240_two_node_carried_over": two_row,
            "l240_fast_reference_failed_probe": fast_row,
            "l120_ad_timed_loop": ad_row,
            "l90_mixed_precision_pilot": gpu_row,
        },
    }


def _compare_values(actual: Any, expected: Any, path: str = "") -> tuple[float, list[str]]:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (0.0, []) if actual is expected else (math.inf, [path])
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
            return (0.0, []) if actual == expected else (math.inf, [path])
        diff = abs(float(actual) - float(expected))
        rel = diff / max(abs(float(expected)), ABS_TOL)
        return (0.0, []) if rel <= REL_TOL else (rel, [path])
    if expected is None or actual is None:
        return (0.0, []) if actual is expected else (math.inf, [path])
    if isinstance(expected, dict):
        worst = 0.0
        paths: list[str] = []
        for key, value in expected.items():
            if key not in actual:
                worst = math.inf
                paths.append(f"{path}.{key}".strip("."))
                continue
            rel, subpaths = _compare_values(actual[key], value, f"{path}.{key}".strip("."))
            worst = max(worst, rel)
            paths.extend(subpaths)
        return worst, paths
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return math.inf, [path]
        worst = 0.0
        paths = []
        for index, value in enumerate(expected):
            rel, subpaths = _compare_values(actual[index], value, f"{path}[{index}]")
            worst = max(worst, rel)
            paths.extend(subpaths)
        return worst, paths
    return (0.0, []) if actual == expected else (math.inf, [path])


def compare_reproduction(repo: Path, x119: Any) -> dict[str, Any]:
    independent = independent_recompute(repo)
    payload = x119.build_payload(repo)
    target_rel, target_paths = _compare_values(
        payload["target_anchor"], independent["target_anchor"], "target_anchor"
    )
    rows = []
    for row in payload["evidence_rows"]:
        expected = independent["rows"][row["id"]]
        actual_hashes = [item["sha256"] for item in row["source_files"]]
        actual_subset = {key: row.get(key) for key in expected}
        actual_subset["source_hashes"] = actual_hashes
        rel, paths = _compare_values(actual_subset, expected, row["id"])
        rows.append(
            {
                "id": row["id"],
                "max_rel_diff": rel,
                "mismatch_paths": paths,
                "source_hashes_match": actual_hashes == expected["source_hashes"],
                "budget_reproduced": row.get("budget") == expected["budget"]
                or (
                    row.get("budget") is not None
                    and expected["budget"] is not None
                    and _compare_values(row["budget"], expected["budget"])[0] <= REL_TOL
                ),
            }
        )
    worst = max([target_rel] + [r["max_rel_diff"] for r in rows])
    return {
        "target_anchor_max_rel_diff": target_rel,
        "target_anchor_mismatch_paths": target_paths,
        "rows": rows,
        "overall_max_rel_diff": worst,
        "all_five_rows_reproduced": len(rows) == 5 and worst <= REL_TOL,
        "four_budget_rows_reproduced": sum(
            1 for row in payload["evidence_rows"]
            if row.get("budget") is not None
            and next(r for r in rows if r["id"] == row["id"])["budget_reproduced"]
        ) == 4,
        "current_zero_eligible_reproduced": payload["summary"]["n_selection_eligible"] == 0
        and payload["summary"]["validated_cheapest"] is None,
    }


def _valid_plan(x119: Any) -> dict[str, Any]:
    return x119.protocol_plan(240.0)


def _all_real_coverage(x119: Any, target_re: float, *, null_ma: bool = False) -> dict[str, Any]:
    coverage = {
        dimension: {"status": "REAL", "value": 1.0}
        for dimension in x119.REQUIRED_SELECTION_DIMENSIONS
    }
    coverage["Re"]["value"] = target_re
    if null_ma:
        coverage["Ma"]["value"] = None
    return coverage


def strict_validate_plan(plan: dict[str, Any]) -> None:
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
    missing = sorted(required - set(plan))
    if missing:
        raise ValueError(f"missing protocol fields: {missing}")
    for key in ("L", "u_in", "nx_over_l", "warmup_flow_throughs", "sample_fraction", "total_flow_throughs"):
        value = plan[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric")
        if not math.isfinite(float(value)) or value <= 0.0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("steps_per_flow_through", "warmup_steps", "sample_flow_through_blocks", "sample_steps", "total_steps"):
        value = plan[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if plan["warmup_flow_throughs"] < 2.0:
        raise ValueError("warmup must be at least two flow-throughs")
    if plan["sample_flow_through_blocks"] < 8:
        raise ValueError("at least eight sampled flow-through blocks are required")
    if not 0.2 <= plan["sample_fraction"] <= 1.0:
        raise ValueError("sample fraction must be between 0.2 and 1.0")
    if plan["total_flow_throughs"] < 10.0:
        raise ValueError("at least ten total flow-throughs are required")
    if plan["total_steps"] != plan["total_flow_throughs"] * plan["steps_per_flow_through"]:
        raise ValueError("total steps are inconsistent with flow-through counts")
    expected_warmup = int(math.ceil(plan["warmup_flow_throughs"] * plan["steps_per_flow_through"]))
    if plan["warmup_steps"] != expected_warmup:
        raise ValueError("warmup steps are inconsistent with flow-through counts")
    if plan["sample_steps"] != plan["total_steps"] - plan["warmup_steps"]:
        raise ValueError("sample steps are inconsistent with total and warmup steps")
    if plan["sample_steps"] < plan["sample_flow_through_blocks"] * plan["steps_per_flow_through"]:
        raise ValueError("sample window has too few complete flow-through blocks")
    expected_fraction = plan["sample_steps"] / plan["total_steps"]
    if not math.isclose(plan["sample_fraction"], expected_fraction, rel_tol=REL_TOL, abs_tol=ABS_TOL):
        raise ValueError("sample fraction is inconsistent with step counts")


def strict_selection_status(row: dict[str, Any], target_re: float, x119: Any) -> str:
    if row.get("budget") is None:
        return "NOT_SUPPORTED"
    if row.get("step_semantics") != "lattice_step":
        return "NOT_SUPPORTED"
    if row.get("budget_grade") not in {"A", "B"}:
        return "WITHHELD"
    rc = row.get("rc", 0)
    completed = row.get("completed_runs", 1)
    if isinstance(rc, bool) or not isinstance(rc, int) or rc != 0:
        return "WITHHELD"
    if isinstance(completed, bool) or not isinstance(completed, int) or completed <= 0:
        return "WITHHELD"
    if row.get("source_hash_match") is not True:
        return "WITHHELD"
    coverage = row.get("coverage", {})
    if coverage.get("withheld_reasons"):
        return "WITHHELD"
    for dimension in x119.REQUIRED_SELECTION_DIMENSIONS:
        item = coverage.get(dimension, {})
        if item.get("status") != "REAL" or item.get("value") is None:
            return "WITHHELD"
    re_value = coverage["Re"]["value"]
    if isinstance(re_value, bool) or not isinstance(re_value, (int, float)):
        return "WITHHELD"
    if not math.isfinite(float(re_value)) or not math.isclose(
        float(re_value), target_re, rel_tol=1e-12
    ):
        return "WITHHELD"
    return "ELIGIBLE"


def _build_with_rows(x119: Any, rows: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, Any]:
    names = [
        "load_bench_l2401",
        "load_two_node_l240",
        "load_fast_reference_l240",
        "load_ad_l120",
        "load_gpu_l90_pilot",
    ]
    originals: dict[str, Callable[..., Any]] = {}
    for name in names + ["load_target_anchor"]:
        originals[name] = getattr(x119, name)
    try:
        x119.load_target_anchor = lambda repo: copy.deepcopy(target)
        for name, row in zip(names, rows):
            setattr(x119, name, lambda repo, row=row: copy.deepcopy(row))
        return x119.build_payload(Path("."))
    finally:
        for name, value in originals.items():
            setattr(x119, name, value)


def _synthetic_row(
    x119: Any,
    *,
    row_id: str,
    L: float,
    wall_h: float,
    target_re: float,
    step_semantics: str = "lattice_step",
    eligible: bool = True,
) -> dict[str, Any]:
    coverage = _all_real_coverage(x119, target_re)
    if not eligible:
        coverage["Ma"] = {"status": "WITHHELD", "value": None}
        coverage["withheld_reasons"] = ["synthetic_control"]
    return {
        "id": row_id,
        "L": L,
        "Re": target_re,
        "step_semantics": step_semantics,
        "budget_grade": "A",
        "budget": {"wall_h": wall_h, "node_hours": wall_h, "rank_hours": wall_h * 16},
        "coverage": coverage,
        "source_hash_match": True,
        "completed_runs": 1,
        "rc": 0,
    }


def run_probes(repo: Path, x119: Any) -> dict[str, Any]:
    payload = x119.build_payload(repo)
    target_re = float(payload["target_anchor"]["Re"])
    plan = _valid_plan(x119)
    probes: list[dict[str, Any]] = []

    plan_mutations: list[tuple[str, str, Callable[[dict[str, Any]], None]]] = [
        ("P1", "total_steps=1", lambda p: p.update(total_steps=1)),
        ("P2", "warmup_steps=0", lambda p: p.update(warmup_steps=0)),
        ("P3", "sample_steps=0", lambda p: p.update(sample_steps=0)),
        ("P4", "sample_fraction=1.5", lambda p: p.update(sample_fraction=1.5)),
        ("P5", "missing steps_per_flow_through", lambda p: p.pop("steps_per_flow_through")),
    ]
    for case_id, description, mutate in plan_mutations:
        candidate = copy.deepcopy(plan)
        mutate(candidate)
        try:
            x119.validate_protocol_plan(candidate)
            target_result = "ACCEPT"
            target_accepted = True
        except Exception as exc:  # noqa: BLE001 - audit records the exact public behavior
            target_result = f"REJECT:{type(exc).__name__}"
            target_accepted = False
        try:
            strict_validate_plan(candidate)
            strict_result = "ACCEPT"
            strict_rejected = False
        except Exception as exc:  # noqa: BLE001
            strict_result = f"REJECT:{type(exc).__name__}:{exc}"
            strict_rejected = True
        probes.append(
            {
                "id": case_id,
                "mutation": description,
                "x119_result": target_result,
                "x119_accepted": target_accepted,
                "strict_result": strict_result,
                "strict_rejected": strict_rejected,
            }
        )

    first = payload["evidence_rows"][0]
    fast = payload["evidence_rows"][2]
    selection_cases = []
    null_cov = _all_real_coverage(x119, target_re, null_ma=True)
    selection_cases.append(("P6", "REAL Ma with null value", {"coverage": null_cov, "budget_grade": "A"}))
    source_cov = _all_real_coverage(x119, target_re)
    selection_cases.append(
        (
            "P7",
            "all REAL but measured source hash differs",
            {"coverage": source_cov, "budget_grade": "A", "source_hash_match": first["source_hash_match"]},
        )
    )
    failed_cov = _all_real_coverage(x119, target_re)
    selection_cases.append(
        (
            "P8",
            "all REAL but failed probe completed zero runs",
            {
                "coverage": failed_cov,
                "budget_grade": "A",
                "completed_runs": fast["completed_runs"],
                "rc": fast["rc"],
            },
        )
    )
    for case_id, description, fields in selection_cases:
        target_result = x119._selection_status(fields["coverage"], target_re, fields["budget_grade"])
        row = {
            "budget": {"wall_h": 1.0},
            "step_semantics": "lattice_step",
            **fields,
        }
        strict_result = strict_selection_status(row, target_re, x119)
        probes.append(
            {
                "id": case_id,
                "mutation": description,
                "x119_result": target_result,
                "x119_accepted": target_result == "ELIGIBLE",
                "strict_result": strict_result,
                "strict_rejected": strict_result != "ELIGIBLE",
            }
        )

    root_row = _synthetic_row(
        x119,
        row_id="root_step_candidate",
        L=90.0,
        wall_h=1.0,
        target_re=target_re,
        step_semantics="root_step",
    )
    root_payload = _build_with_rows(
        x119,
        [root_row]
        + [
            _synthetic_row(
                x119,
                row_id=f"control_{i}",
                L=120.0,
                wall_h=2.0,
                target_re=target_re,
                eligible=False,
            )
            for i in range(4)
        ],
        payload["target_anchor"],
    )
    root_eligible = root_row["id"] in root_payload["selection_gate"]["eligible_rows"]
    probes.append(
        {
            "id": "P9",
            "mutation": "root-step row with a numeric budget and all dimensions REAL",
            "x119_result": "ELIGIBLE" if root_eligible else "NOT_ELIGIBLE",
            "x119_accepted": root_eligible,
            "strict_result": strict_selection_status(root_row, target_re, x119),
            "strict_rejected": strict_selection_status(root_row, target_re, x119) != "ELIGIBLE",
        }
    )

    row120 = _synthetic_row(
        x119, row_id="eligible_l120", L=120.0, wall_h=10.0, target_re=target_re
    )
    row240 = _synthetic_row(
        x119, row_id="eligible_l240", L=240.0, wall_h=20.0, target_re=target_re
    )
    cross_payload = _build_with_rows(
        x119,
        [row120, row240]
        + [
            _synthetic_row(
                x119,
                row_id=f"cross_control_{i}",
                L=120.0,
                wall_h=30.0,
                target_re=target_re,
                eligible=False,
            )
            for i in range(3)
        ],
        payload["target_anchor"],
    )
    eligible_rows = [
        row
        for row in cross_payload["evidence_rows"]
        if row["selection_status"] == "ELIGIBLE"
    ]
    strict_eligible = [
        row for row in eligible_rows if strict_selection_status(row, target_re, x119) == "ELIGIBLE"
    ]
    strict_groups = sorted({(row["L"], row["step_semantics"]) for row in strict_eligible})
    cross = {
        "eligible_ids": cross_payload["selection_gate"]["eligible_rows"],
        "x119_validated_cheapest": cross_payload["summary"]["validated_cheapest"],
        "x119_selected_L": next(
            row["L"] for row in eligible_rows if row["id"] == cross_payload["summary"]["validated_cheapest"]
        ),
        "strict_comparability_groups": [list(group) for group in strict_groups],
        "strict_validated_cheapest": None if len(strict_groups) != 1 else min(
            strict_eligible, key=lambda row: row["budget"]["wall_h"]
        )["id"],
        "cross_resolution_selection_reproduced": len(strict_groups) > 1
        and cross_payload["summary"]["validated_cheapest"] is not None,
    }
    return {
        "probes": probes,
        "false_accept_count": sum(1 for probe in probes if probe["x119_accepted"]),
        "strict_reject_count": sum(1 for probe in probes if probe["strict_rejected"]),
        "cross_resolution": cross,
    }


def build_audit(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()
    x119 = _load_x119(repo)
    reproduction = compare_reproduction(repo, x119)
    probes = run_probes(repo, x119)
    target_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "tools/suboff_accuracy/x119_confirm_budget.py"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_paths = [
        "tools/suboff_accuracy/x119_confirm_budget.py",
        "tools/suboff_accuracy/x119_test_confirm_budget.py",
        "docs/suboff_accuracy/X119_confirm_budget.json",
        "docs/suboff_accuracy/X119_confirm_budget.md",
        "docs/suboff_accuracy/X119_review.md",
        "benchmarks/LBM-SUBOFF-BENCH/case.json",
        "src/tensorlbm/suboff_reference_data.py",
        "docs/evidence/bench_l2401/node-A.json",
        "docs/evidence/bench_l2401/node-B.json",
        "docs/evidence/bench_l2401/node-C.json",
        "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json",
        "docs/evidence/mn_r3/summary_mnr3a_17.json",
        "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json",
        "docs/evidence/mn_r3/summary_mnr3a_4.json",
        "docs/evidence/ad_opt120/timing.json",
        "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json",
    ]
    false_accepts = probes["false_accept_count"]
    cross = probes["cross_resolution"]["cross_resolution_selection_reproduced"]
    supported = (
        reproduction["all_five_rows_reproduced"]
        and reproduction["four_budget_rows_reproduced"]
        and reproduction["current_zero_eligible_reproduced"]
        and false_accepts >= 4
        and probes["strict_reject_count"] == len(probes["probes"])
        and cross
    )
    return {
        "schema": "suboff-confirmation-budget-adversarial-audit/v1",
        "tool": "X125",
        "target": "X119",
        "reviewed_commit": target_commit,
        "target_last_commit": target_commit,
        "source_sha256": {path: _sha256(repo / path) for path in source_paths},
        "independence_limitations": [
            "Same executor and same working-tree context as the merged X119 evidence",
            "No second model or human reviewer repeated the audit",
            "Independent arithmetic shares the frozen raw evidence and Table 14 transcription",
        ],
        "scope": [
            "Read-only reconstruction of five X119 evidence rows and four cost budgets",
            "Nine predeclared validator/gate counterexamples",
            "One synthetic cross-resolution cheapest-path counterexample",
            "No solver steps, remote jobs, GPU jobs, or physical C_T validation",
        ],
        "reproduction": reproduction,
        "probes": probes,
        "hypothesis_supported": supported,
        "target_gate_pass": not (false_accepts > 0 or cross),
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "blocking": True,
                "title": "Protocol validator accepts internally inconsistent plans",
                "evidence": "P1-P5: 5/5 accepted by X119 and 5/5 rejected by the strict reference.",
                "remediation": "Validate all step-count fields and their algebraic consistency, including 0.2 <= sample_fraction <= 1.0.",
            },
            {
                "id": "F2",
                "severity": "HIGH",
                "blocking": True,
                "title": "Selection gate ignores null REAL values and provenance failures",
                "evidence": "P6-P8: 3/3 returned ELIGIBLE despite null Ma, source-hash mismatch, or zero completed runs with rc=255.",
                "remediation": "Require non-null REAL values, no withheld reasons, matching source hashes, and successful completed-run metadata.",
            },
            {
                "id": "F3",
                "severity": "HIGH",
                "blocking": True,
                "title": "A root-step row can be promoted to a lattice-budget candidate",
                "evidence": "P9: X119 build_payload listed a root_step row as ELIGIBLE when given a numeric budget.",
                "remediation": "Require step_semantics == lattice_step before eligibility.",
            },
            {
                "id": "F4",
                "severity": "HIGH",
                "blocking": True,
                "title": "Future validated_cheapest can compare different resolutions",
                "evidence": f"Two eligible rows at L=120 and L=240 selected {probes['cross_resolution']['x119_validated_cheapest']} by wall time alone.",
                "remediation": "Group by resolution and step semantics before selecting; return ambiguous when multiple accuracy-non-equivalent groups remain.",
            },
            {
                "id": "F5",
                "severity": "MEDIUM",
                "blocking": False,
                "title": "Protocol minimum sample fraction is mislabeled",
                "evidence": "X119 exports minimum_sample_fraction=0.8, while frozen protocol section 4 states a 20% minimum; 80% is only the derived minimum-plan fraction after 2 warm-up plus 8 sampled flow-throughs.",
                "remediation": "Keep protocol_minimum_sample_fraction=0.2 and minimum_plan_sample_fraction=0.8 as separate fields.",
            },
        ],
        "checks_not_run": [
            "Remote solver execution",
            "Independent run-length wall-clock validation",
            "Main-anchor C_T accuracy or stationarity",
            "Same-batch Ma/lattice/GEMM/checkpoint factorial sweep",
            "Full repository test suite",
            "Independent second-model review",
        ],
        "disposition": "REQUEST_CHANGES",
        "disposition_reason": "The current zero-eligible snapshot is numerically reproduced, but the public validator and future selection path fail open on predeclared counterexamples.",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    repro = payload["reproduction"]
    probes = payload["probes"]
    lines = [
        "# X125 — adversarial audit of the X119 confirmation-budget gate",
        "",
        f"**Disposition:** `{payload['disposition']}`. Current zero-eligible result reproduced: `{repro['current_zero_eligible_reproduced']}`.",
        "",
        "## Scope and independence",
        "",
        f"- Reviewed commit: `{payload['reviewed_commit']}`; X119 last commit: `{payload['target_last_commit']}`.",
        "- Independently parsed the frozen raw JSON and the literal Table 14 registry; no X119 numeric helper was reused for reconstruction.",
        "- Same executor and working-tree context; no second model or human reviewer repeated this audit.",
        "- No solver steps, remote jobs, GPU jobs, or physical C_T accuracy claim.",
        "",
        "## Reproduction",
        "",
        f"- Five evidence rows reproduced: `{repro['all_five_rows_reproduced']}`; four budget rows reproduced: `{repro['four_budget_rows_reproduced']}`.",
        f"- Overall maximum relative difference: `{repro['overall_max_rel_diff']:.3e}` (gate `<=1e-12`).",
        "",
        "| Evidence row | Max relative difference | Source hashes | Budget |",
        "|---|---:|---|---|",
    ]
    for row in repro["rows"]:
        lines.append(
            f"| {row['id']} | {row['max_rel_diff']:.3e} | {row['source_hashes_match']} | {row['budget_reproduced']} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared counterexamples",
            "",
            f"- X119 false accepts: **{probes['false_accept_count']}/{len(probes['probes'])}**.",
            f"- Strict reference rejections: **{probes['strict_reject_count']}/{len(probes['probes'])}**.",
            "",
            "| Case | Mutation | X119 | Strict reference |",
            "|---|---|---|---|",
        ]
    )
    for probe in probes["probes"]:
        lines.append(
            f"| {probe['id']} | {probe['mutation']} | {probe['x119_result']} | {probe['strict_result']} |"
        )
    cross = probes["cross_resolution"]
    lines.extend(
        [
            "",
            "## Cross-resolution selection counterexample",
            "",
            f"- Eligible synthetic rows: `{cross['eligible_ids']}`.",
            f"- X119 `validated_cheapest`: `{cross['x119_validated_cheapest']}` at `L={cross['x119_selected_L']:g}`.",
            f"- Strict comparability groups: `{cross['strict_comparability_groups']}`; strict choice: `{cross['strict_validated_cheapest']}`.",
            "- Wall time alone cannot rank different resolutions as if they were accuracy-equivalent.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']} — {finding['title']}",
                "",
                f"- Evidence: {finding['evidence']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## Checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(
        [
            "",
            "## Overstated claims avoided",
            "",
            "- No archived C_T is claimed accurate or stationary.",
            "- No current X119 row is claimed eligible; the zero-eligible snapshot is preserved.",
            "- The confirmed selection defects are latent for the current snapshot and blocking before the gate is used to promote future candidates.",
            "",
            "## Disposition",
            "",
            f"`{payload['disposition']}` — {payload['disposition_reason']}",
            "",
            "Status: **待独立复核**.",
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
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    payload = build_audit(args.repo.resolve())
    json_text = _serialize(payload)
    md_text = render_markdown(payload)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not json_ok or not md_ok:
            print("X125 --check FAIL: committed evidence differs from a fresh audit")
            return 1
        if payload["target_gate_pass"]:
            print("X125 --check PASS: no target defect reproduced")
            return 0
        print(
            "X125 --check PASS: evidence reproduced; "
            f"target_gate_pass=false ({payload['probes']['false_accept_count']} false accepts)"
        )
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(
        f"X125 wrote {args.output} and {args.markdown}; "
        f"false_accepts={payload['probes']['false_accept_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
