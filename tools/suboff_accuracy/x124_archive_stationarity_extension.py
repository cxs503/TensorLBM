#!/usr/bin/env python3
"""X124 - unified archived SUBOFF stationarity and extension audit.

The audit deliberately derives flow-through time from the streamwise computational
-domain length and lattice speed.  It does not reuse archived ``flow_passes`` or
hull-length-based warmup estimates when the underlying domain metadata are
available.  No flow-solver step is executed.

Usage:
    python3 tools/suboff_accuracy/x124_archive_stationarity_extension.py --write
    python3 tools/suboff_accuracy/x124_archive_stationarity_extension.py --check
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from x59_stationarity_gate import assess_stationarity  # noqa: E402

SCHEMA = "suboff-accuracy-x124-archive-stationarity-extension/v1"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_archive_stationarity_extension.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_archive_stationarity_extension.md"
BENCH_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH"
SAIL_DIR = REPO_ROOT / "benchmarks" / "verified" / "suboff_sail_resistance"
RE1000_DIR = REPO_ROOT / "benchmarks" / "verified" / "suboff_re1000"
X48_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X48_fast_force_ct.json"
X49_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X49_stationarity_aware_results.json"
X54_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X54_stationarity_adversarial.json"
X116_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X116_omitted_result_closure.json"

REFERENCE = {
    "case": "AFF-1 bare hull",
    "Re_L": 11647000.0,
    "C_T_exp": 0.003142,
    "gate_relative_tolerance_pct": 5.0,
    "strict_relative_tolerance_pct": 3.0,
    "source": "benchmarks/LBM-SUBOFF-BENCH/case.json",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _ceil_step(value: float) -> int:
    return int(math.ceil(value - 1.0e-12))


def extension_plan(
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    *,
    min_blocks: int = 8,
    min_warmup_ftt: float = 2.0,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Return the exact structural minimum extension for the frozen protocol.

    ``total_steps`` and ``warmup_steps`` describe the existing solver timeline.
    The plan is a lower bound on additional solver steps; it does not predict
    future drift, trend, or confidence intervals.
    """

    total_steps = _positive_int(total_steps, "total_steps")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    flow_through_steps = _finite_float(flow_through_steps, "flow_through_steps")
    if flow_through_steps < 1.0:
        raise ValueError("flow_through_steps must be at least one step")
    min_blocks = _positive_int(min_blocks, "min_blocks")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")
    min_warmup_ftt = _finite_float(min_warmup_ftt, "min_warmup_ftt")
    min_window_fraction = _finite_float(min_window_fraction, "min_window_fraction")
    if min_warmup_ftt < 0.0:
        raise ValueError("min_warmup_ftt must be nonnegative")
    if not 0.0 < min_window_fraction < 1.0:
        raise ValueError("min_window_fraction must be in (0, 1)")

    target_warmup = max(warmup_steps, _ceil_step(min_warmup_ftt * flow_through_steps))
    required_post = max(
        _ceil_step(min_blocks * flow_through_steps),
        _ceil_step(target_warmup * min_window_fraction / (1.0 - min_window_fraction)),
    )
    reusable_post_steps = max(0, total_steps - target_warmup)
    target_total = max(total_steps, target_warmup + required_post)
    target_post = target_total - target_warmup
    additional_warmup = max(0, target_warmup - total_steps)
    additional_post = max(0, target_post - reusable_post_steps)
    additional = additional_warmup + additional_post
    if total_steps + additional != target_total:
        raise ArithmeticError("extension plan does not close the step budget")
    return {
        "existing_total_steps": total_steps,
        "existing_warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        "target_warmup_steps": target_warmup,
        "target_post_warmup_steps": target_post,
        "target_total_steps": target_total,
        "reusable_post_warmup_steps_if_dense": reusable_post_steps,
        "additional_warmup_steps": additional_warmup,
        "additional_post_warmup_steps": additional_post,
        "min_additional_steps": additional,
        "target_warmup_ftt": target_warmup / flow_through_steps,
        "target_complete_ftt_blocks": target_post / flow_through_steps,
        "target_sample_fraction": target_post / target_total,
        "statistical_success_guaranteed": False,
    }


def _numeric_relative_difference(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return 0.0 if left is None and right is None else None
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else math.inf
    return abs(float(left) - float(right)) / max(abs(float(right)), 1.0e-30)


def _x49_comparison(run_id: str, result: dict[str, Any], x49_runs: dict[str, Any]) -> dict[str, Any]:
    reference = x49_runs[run_id]["stationarity"]
    field_pairs = {
        "flow_through_steps": "flow_through_steps",
        "warmup_steps": "warmup_steps",
        "warmup_ftt": "warmup_ftt",
        "window_fraction": "window_fraction",
        "n_post_warmup_samples": "n_post_warmup_samples",
        "n_complete_ftt_blocks": "n_ftt_blocks",
        "half_mean_drift_pct": "half_mean_drift_pct",
        "trend_pct": "trend_pct",
        "ci95_pct_ftt_blocks": "ci95_pct_ftt_blocks",
        "post_warmup_mean": "post_warmup_mean",
        "stationary": "stationary",
    }
    comparisons: dict[str, Any] = {}
    for x124_key, x49_key in field_pairs.items():
        difference = _numeric_relative_difference(result[x124_key], reference[x49_key])
        comparisons[x124_key] = {
            "x124": result[x124_key],
            "x49": reference[x49_key],
            "relative_difference": difference,
        }
    numeric = [row["relative_difference"] for row in comparisons.values() if row["relative_difference"] is not None]
    return {
        "run_id": run_id,
        "max_relative_difference": max(numeric, default=0.0),
        "fields": comparisons,
    }


def _base_run(
    run_unit_id: str,
    family: str,
    source_path: str,
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    sample_steps: int,
    sample_interval: int | None,
    n_samples_available: int,
    dense: bool,
    physical_valid: bool | None,
    nonpositive_samples: int | None,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    total_flow_passes = total_steps / flow_through_steps
    warmup_ftt = warmup_steps / flow_through_steps
    sample_fraction = sample_steps / total_steps
    complete_blocks = int(math.floor(sample_steps / flow_through_steps + 1.0e-12))
    failed: list[str] = []
    if warmup_ftt < 2.0:
        failed.append("warmup_lt_2_ftt")
    if sample_fraction < 0.20:
        failed.append("window_lt_20pct")
    if complete_blocks < 8:
        failed.append("fewer_than_8_complete_ftt_blocks")
    if total_flow_passes < 10.0:
        failed.append("total_flow_passes_lt_10")
    plan = extension_plan(total_steps, warmup_steps, flow_through_steps)
    return {
        "run_unit_id": run_unit_id,
        "family": family,
        "source_path": source_path,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "sample_steps": sample_steps,
        "sample_interval": sample_interval,
        "n_samples_available": n_samples_available,
        "dense_history": dense,
        "physical_valid": physical_valid,
        "nonpositive_samples": nonpositive_samples,
        "flow_through_steps": flow_through_steps,
        "total_flow_passes": total_flow_passes,
        "warmup_ftt": warmup_ftt,
        "sample_fraction": sample_fraction,
        "potential_complete_ftt_blocks": complete_blocks,
        "failed_structural_checks": failed,
        "structural_preconditions_met": not failed,
        "extension_plan": plan,
        "provenance": provenance,
    }


def _benchmark_runs(x49_runs: dict[str, Any]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted((BENCH_DIR / "solver_runs").glob("*.json")):
        blob = _load_json(path)
        meta = blob["benchmark_meta"]
        config = blob["configuration"]
        run_id = str(meta["run_id"])
        series = blob["ct_time_series"]
        steps = [int(row["step"]) for row in series]
        if steps != list(range(1, len(series) + 1)):
            raise ValueError(f"{run_id}: benchmark history must be dense and one-based")
        total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
        if total_steps != len(series):
            raise ValueError(f"{run_id}: total_steps does not match history length")
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        nx = _finite_float(meta["grid_shape"][0], f"{run_id} nx")
        u_lb = _finite_float(config["lattice_speed"], f"{run_id} lattice_speed")
        if u_lb <= 0.0:
            raise ValueError(f"{run_id}: lattice_speed must be positive")
        ftt = nx / u_lb
        values = [float(row["ct_cv"]) for row in series]
        result = assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt,
        )
        nonpositive = sum(value <= 0.0 for value in values)
        row = _base_run(
            run_id,
            "BENCHMARK_DENSE",
            _relative(path),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt,
            sample_steps=total_steps - warmup_steps,
            sample_interval=1,
            n_samples_available=len(values),
            dense=True,
            physical_valid=nonpositive == 0,
            nonpositive_samples=nonpositive,
            provenance={
                "total_steps": "/benchmark_meta/total_steps",
                "warmup_steps": "/benchmark_meta/window_start_steps",
                "domain_length_lu": "/benchmark_meta/grid_shape/0",
                "lattice_speed": "/configuration/lattice_speed",
                "history": "/ct_time_series",
            },
        )
        row["x59"] = result
        row["x49_comparison"] = _x49_comparison(run_id, result, x49_runs)
        row["stationarity_status"] = "stationary" if result["stationary"] else "未定常"
        row["evidence_status"] = "DENSE_INVALID_PHYSICAL" if nonpositive else "DENSE"
        row["ct_evidence_eligible"] = bool(result["stationary"] and nonpositive == 0)
        row["x54_deduplication"] = "X54 synthetic cases are excluded; X59/X49 benchmark rows are the same four solver files."
        runs.append(row)
    return runs


def _x48_runs() -> list[dict[str, Any]]:
    blob = _load_json(X48_PATH)
    runs: list[dict[str, Any]] = []
    for case in blob["cases"]:
        name = str(case["name"])
        sres = case["inputs"]["sres"]
        values = [float(value) for value in case["coefficients"]["ct_series"]]
        total_steps = int(sres["steps"])
        warmup_steps = int(sres["warm"])
        nx = _finite_float(sres["grid"][2], f"{name} streamwise cells")
        u_lb = _finite_float(sres["u_in"], f"{name} u_in")
        if u_lb <= 0.0:
            raise ValueError(f"{name}: u_in must be positive")
        ftt = nx / u_lb
        result = assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt,
        )
        nonpositive = sum(value <= 0.0 for value in values)
        row = _base_run(
            f"x48:{name}",
            "X48_MICRO_DENSE",
            _relative(X48_PATH),
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt,
            sample_steps=total_steps - warmup_steps,
            sample_interval=1,
            n_samples_available=len(values),
            dense=True,
            physical_valid=nonpositive == 0,
            nonpositive_samples=nonpositive,
            provenance={
                "total_steps": "/cases/<name>/inputs/sres/steps",
                "warmup_steps": "/cases/<name>/inputs/sres/warm",
                "domain_length_lu": "/cases/<name>/inputs/sres/grid/2",
                "lattice_speed": "/cases/<name>/inputs/sres/u_in",
                "history": "/cases/<name>/coefficients/ct_series",
            },
        )
        row["x59"] = result
        row["stationarity_status"] = "stationary" if result["stationary"] else "未定常"
        row["evidence_status"] = "DENSE_DIAGNOSTIC_NON_ANCHOR"
        row["ct_evidence_eligible"] = False
        runs.append(row)
    return runs


def _literal_assignments(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    return values


def _amr_runs(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    data = _load_json(REPO_ROOT / source_path)
    setup = data["setup"]
    arm = data["arm_definition"]
    total_steps = int(data["steps_completed"])
    nx = _finite_float(setup["grid_coarse"][2], f"{row['run_unit_id']} streamwise cells")
    u_lb = _finite_float(arm["u_lb"], f"{row['run_unit_id']} u_lb")
    if u_lb <= 0.0:
        raise ValueError(f"{row['run_unit_id']}: u_lb must be positive")
    ftt = nx / u_lb
    samples_path = (REPO_ROOT / source_path).parent / "anchor_samples.jsonl"
    sample_rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sample_steps = [int(item["step"]) for item in sample_rows]
    if len(sample_steps) > 1:
        intervals = {right - left for left, right in zip(sample_steps, sample_steps[1:])}
        if len(intervals) != 1:
            raise ValueError(f"{row['run_unit_id']}: sparse sample interval is not constant")
        sample_interval = intervals.pop()
    else:
        sample_interval = None
    ct_values = [float(item["ct"]) for item in sample_rows]
    nonpositive = sum(value <= 0.0 for value in ct_values)
    reported_ftt = total_steps / _finite_float(data["flow_passes"], f"{row['run_unit_id']} flow_passes")
    result = _base_run(
        str(row["run_unit_id"]),
        str(row["family"]),
        source_path,
        total_steps=total_steps,
        warmup_steps=0,
        flow_through_steps=ftt,
        sample_steps=total_steps,
        sample_interval=sample_interval,
        n_samples_available=len(sample_rows),
        dense=False,
        physical_valid=nonpositive == 0,
        nonpositive_samples=nonpositive,
        provenance={
            "total_steps": "/steps_completed",
            "domain_length_lu": "/setup/grid_coarse/2",
            "lattice_speed": "/arm_definition/u_lb",
            "history": "anchor_samples.jsonl",
            "reported_flow_passes": "/flow_passes",
        },
    )
    result["stationarity_status"] = "WITHHELD_NON_DENSE"
    result["evidence_status"] = "SPARSE_CT_HISTORY"
    result["ct_evidence_eligible"] = False
    result["x116_comparison"] = {
        "x116_status": row["stationarity"],
        "x124_status": result["stationarity_status"],
        "status_changed": row["stationarity"] != result["stationarity_status"],
        "x116_reported_flow_through_steps": reported_ftt,
        "correct_flow_through_steps": ftt,
        "reported_over_correct_ratio": reported_ftt / ftt,
        "x116_warmup_ftt": None,
        "correct_warmup_ftt": result["warmup_ftt"],
        "note": "X116 reused /flow_passes, whose denominator is 6*hull_length rather than the actual streamwise grid length.",
    }
    result["sample_steps_available"] = sample_steps
    return result


def _sail_runs(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    data = _load_json(REPO_ROOT / source_path)
    tier = int(re.search(r"L(\d+)", str(row["configuration"])).group(1))
    ladder = data["configuration"]["ladder"][f"L{tier}"]
    total_steps = int(ladder["steps"])
    nx = _finite_float(ladder["domain"][0], f"{row['run_unit_id']} streamwise cells")
    config_text = str(data["configuration"]["lattice_collision"])
    match = re.search(r"u_lb=([0-9.]+)", config_text)
    if match is None:
        raise ValueError(f"{row['run_unit_id']}: lattice speed missing from configuration")
    u_lb = _finite_float(float(match.group(1)), f"{row['run_unit_id']} u_lb")
    if u_lb <= 0.0:
        raise ValueError(f"{row['run_unit_id']}: u_lb must be positive")
    ftt = nx / u_lb
    window_samples = int(_load_json(REPO_ROOT / source_path)["e2_standard_verdict_PASS"]["tiers"][f"L{tier}"]["window_samples"])
    boundary = str(data["configuration"]["boundary_misc"])
    interval_match = re.search(r"force_sample_interval=([0-9.]+)", boundary)
    if interval_match is None:
        raise ValueError(f"{row['run_unit_id']}: force sample interval missing")
    sample_interval = int(float(interval_match.group(1)))
    sample_steps = window_samples * sample_interval
    warmup_steps = total_steps - sample_steps
    stationarity = row["stationarity"]
    reported_ftt = tier / u_lb
    result = _base_run(
        str(row["run_unit_id"]),
        str(row["family"]),
        source_path,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        flow_through_steps=ftt,
        sample_steps=sample_steps,
        sample_interval=sample_interval,
        n_samples_available=0,
        dense=False,
        physical_valid=None,
        nonpositive_samples=None,
        provenance={
            "total_steps": f"/configuration/ladder/L{tier}/steps",
            "domain_length_lu": f"/configuration/ladder/L{tier}/domain/0",
            "lattice_speed": "/configuration/lattice_collision",
            "sample_steps": f"/e2_standard_verdict_PASS/tiers/L{tier}/window_samples * force_sample_interval",
        },
    )
    result["stationarity_status"] = "未定常"
    result["evidence_status"] = "SUMMARY_ONLY"
    result["ct_evidence_eligible"] = False
    result["x116_comparison"] = {
        "x116_status": stationarity["status"],
        "x124_status": result["stationarity_status"],
        "status_changed": stationarity["status"] != result["stationarity_status"],
        "x116_reported_flow_through_steps": reported_ftt,
        "correct_flow_through_steps": ftt,
        "reported_over_correct_ratio": reported_ftt / ftt,
        "x116_warmup_ftt": stationarity["metrics"].get("warmup_flow_through"),
        "correct_warmup_ftt": result["warmup_ftt"],
        "note": "X116 divided by hull length L; the protocol requires the streamwise domain length 6L.",
    }
    return result


def _re1000_run(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    data = _load_json(REPO_ROOT / source_path)
    primary = data["primary_config"]
    total_steps = int(primary["n_steps"])
    nx = _finite_float(primary["domain_lu"][0], f"{row['run_unit_id']} streamwise cells")
    l_cells = _finite_float(primary["L_cells"], f"{row['run_unit_id']} L_cells")
    run_path = (REPO_ROOT / source_path).parent / "run.py"
    constants = _literal_assignments(run_path)
    u_phys = _finite_float(constants["U_PHYS"], "U_PHYS")
    length_m = _finite_float(constants["SUBOFF_LENGTH_M"], "SUBOFF_LENGTH_M")
    u_lb = u_phys * l_cells / length_m
    if u_lb <= 0.0:
        raise ValueError(f"{row['run_unit_id']}: derived u_lb must be positive")
    ftt = nx / u_lb
    sample_steps = int(primary["window_steps"])
    warmup_steps = total_steps - sample_steps
    stationarity = row["stationarity"]
    result = _base_run(
        str(row["run_unit_id"]),
        str(row["family"]),
        source_path,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        flow_through_steps=ftt,
        sample_steps=sample_steps,
        sample_interval=int(primary["force_sample_interval"]),
        n_samples_available=0,
        dense=False,
        physical_valid=None,
        nonpositive_samples=None,
        provenance={
            "total_steps": "/primary_config/n_steps",
            "domain_length_lu": "/primary_config/domain_lu/0",
            "lattice_speed": "U_PHYS * L_cells / SUBOFF_LENGTH_M from run.py",
            "sample_steps": "/primary_config/window_steps",
        },
    )
    result["stationarity_status"] = "未定常"
    result["evidence_status"] = "SUMMARY_ONLY"
    result["ct_evidence_eligible"] = False
    result["x116_comparison"] = {
        "x116_status": stationarity["status"],
        "x124_status": result["stationarity_status"],
        "status_changed": stationarity["status"] != result["stationarity_status"],
        "x116_reported_flow_through_steps": None,
        "correct_flow_through_steps": ftt,
        "reported_over_correct_ratio": None,
        "x116_warmup_ftt": stationarity["metrics"].get("warmup_flow_through"),
        "correct_warmup_ftt": result["warmup_ftt"],
        "note": "X116 withheld the row although u_lb is exactly derivable from run.py constants and L_cells.",
    }
    return result


def _tau_run(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    data = _load_json(REPO_ROOT / source_path)
    total_steps = int(data["n_steps_done"])
    domain_length = _finite_float(data["domain_lu"], f"{row['run_unit_id']} domain_lu")
    u_lb = _finite_float(data["u_lb_actual"], f"{row['run_unit_id']} u_lb_actual")
    if u_lb <= 0.0:
        raise ValueError(f"{row['run_unit_id']}: u_lb_actual must be positive")
    ftt = domain_length / u_lb
    stationarity = row["stationarity"]
    result = _base_run(
        str(row["run_unit_id"]),
        str(row["family"]),
        source_path,
        total_steps=total_steps,
        warmup_steps=0,
        flow_through_steps=ftt,
        sample_steps=total_steps,
        sample_interval=None,
        n_samples_available=0,
        dense=False,
        physical_valid=None,
        nonpositive_samples=None,
        provenance={
            "total_steps": "/n_steps_done",
            "domain_length_lu": "/domain_lu",
            "lattice_speed": "/u_lb_actual",
        },
    )
    result["stationarity_status"] = "未定常"
    result["evidence_status"] = "SUMMARY_ONLY"
    result["ct_evidence_eligible"] = False
    result["x116_comparison"] = {
        "x116_status": stationarity["status"],
        "x124_status": result["stationarity_status"],
        "status_changed": stationarity["status"] != result["stationarity_status"],
        "x116_reported_flow_through_steps": ftt,
        "correct_flow_through_steps": ftt,
        "reported_over_correct_ratio": 1.0,
        "x116_warmup_ftt": stationarity["metrics"].get("warmup_flow_through"),
        "correct_warmup_ftt": result["warmup_ftt"],
        "note": "X116 already used domain_lu/u_lb_actual for this family.",
    }
    return result


def _x116_runs() -> list[dict[str, Any]]:
    blob = _load_json(X116_PATH)
    rows = {row["row_id"]: row for row in blob["rows"]}
    runs: list[dict[str, Any]] = []
    for unit in blob["unique_run_units"]:
        row = rows[unit["canonical_row_id"]]
        source_path = str(row["source"]["path"])
        family = str(unit["family"])
        if family == "AMR_ARM":
            runs.append(_amr_runs(row, source_path))
        elif family == "AMR_RESLADDER":
            runs.append(_amr_runs(row, source_path))
        elif family == "SAIL_E2_ARCHIVE":
            runs.append(_sail_runs(row, source_path))
        elif family == "RE1000_BARE":
            runs.append(_re1000_run(row, source_path))
        elif family == "TAU_LADDER_L16":
            runs.append(_tau_run(row, source_path))
        else:
            raise ValueError(f"unsupported X116 family: {family}")
    return runs


def _source_files(runs: Sequence[dict[str, Any]]) -> dict[str, str]:
    paths = {
        X48_PATH, X49_PATH, X54_PATH, X116_PATH,
        TOOLS_DIR / "x59_stationarity_gate.py",
        TOOLS_DIR / "x116_omitted_results.py",
        SAIL_DIR / "run_amr_negative_drag_repro.py",
    }
    for run in runs:
        paths.add(REPO_ROOT / run["source_path"])
        if run["family"] in {"AMR_ARM", "AMR_RESLADDER"}:
            paths.add((REPO_ROOT / run["source_path"]).parent / "anchor_samples.jsonl")
        if run["family"] == "RE1000_BARE":
            paths.add((REPO_ROOT / run["source_path"]).parent / "run.py")
    return {_relative(path): _sha256(path) for path in sorted(paths)}


def build_payload(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    if repo_root.resolve() != REPO_ROOT.resolve():
        raise ValueError("this audit is bound to the repository root")
    x49_blob = _load_json(X49_PATH)
    x49_runs = {str(row["run_id"]): row for row in x49_blob["solver_runs"]}
    x54_blob = _load_json(X54_PATH)
    benchmark = _benchmark_runs(x49_runs)
    x48 = _x48_runs()
    x116 = _x116_runs()
    runs = benchmark + x48 + x116
    run_ids = [run["run_unit_id"] for run in runs]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate run_unit_id in unified inventory")

    comparisons = [run["x49_comparison"] for run in benchmark]
    max_x49_difference = max(row["max_relative_difference"] for row in comparisons)
    corrections = [
        run for run in x116
        if run["x116_comparison"]["x116_status"] == "WITHHELD"
        and run["x116_comparison"]["x124_status"] != "WITHHELD"
    ]
    amr = [run for run in x116 if run["family"] in {"AMR_ARM", "AMR_RESLADDER"}]
    sparse = [run for run in runs if run["evidence_status"] == "SPARSE_CT_HISTORY"]
    summary_only = [run for run in runs if run["evidence_status"] == "SUMMARY_ONLY"]
    dense = [run for run in runs if run["dense_history"]]
    nonpositive_benchmark = [run for run in benchmark if run["nonpositive_samples"]]
    if len(runs) != 28:
        raise ArithmeticError(f"expected 28 unique run units, found {len(runs)}")
    if len(benchmark) != 4 or len(x48) != 4 or len(x116) != 20:
        raise ArithmeticError("unexpected family counts")
    if len(amr) != 14 or len(sparse) != 14 or len(summary_only) != 6:
        raise ArithmeticError("unexpected sparse/summary counts")
    if len(corrections) != 4:
        raise ArithmeticError(f"expected 4 X116 status corrections, found {len(corrections)}")
    if max_x49_difference > 1.0e-12:
        raise ArithmeticError(f"X49 reproduction error too large: {max_x49_difference}")
    if any(run["ct_evidence_eligible"] for run in runs):
        raise ArithmeticError("an archived run unexpectedly passed the C_T evidence gate")
    if any(run["extension_plan"]["min_additional_steps"] <= 0 for run in runs):
        raise ArithmeticError("every archived run should require additional steps")

    summary = {
        "n_real_archive_pointers": len(runs),
        "n_synthetic_X54_cases_excluded": len(x54_blob["cases"]),
        "n_unique_run_units": len(runs),
        "n_dense_histories": len(dense),
        "n_sparse_histories": len(sparse),
        "n_summary_only_records": len(summary_only),
        "n_structural_preconditions_failed": sum(not run["structural_preconditions_met"] for run in runs),
        "n_stationary": sum(run["stationarity_status"] == "stationary" for run in runs),
        "n_withheld_non_dense": sum(run["stationarity_status"] == "WITHHELD_NON_DENSE" for run in runs),
        "n_ct_evidence_eligible": sum(run["ct_evidence_eligible"] for run in runs),
        "n_x116_status_corrections": len(corrections),
        "n_amr_ftt_corrections": sum(abs(run["x116_comparison"]["reported_over_correct_ratio"] - 3.5) <= 1.0e-12 for run in amr),
        "n_sail_ftt_corrections": sum(abs(run["x116_comparison"]["reported_over_correct_ratio"] - 1.0 / 6.0) <= 1.0e-12 for run in x116 if run["family"] == "SAIL_E2_ARCHIVE"),
        "n_benchmark_histories_with_nonpositive_ct": len(nonpositive_benchmark),
        "max_x49_relative_difference": max_x49_difference,
        "min_additional_steps": min(run["extension_plan"]["min_additional_steps"] for run in runs),
        "max_additional_steps": max(run["extension_plan"]["min_additional_steps"] for run in runs),
    }
    findings = [
        {
            "id": "X124-F1",
            "severity": "high",
            "title": "X116 sail warmup FTT is six times too large",
            "evidence": {
                "affected_runs": [run["run_unit_id"] for run in x116 if run["family"] == "SAIL_E2_ARCHIVE"],
                "reported_flow_through_over_correct_ratio": 1.0 / 6.0,
                "warmup_ftt_over_correct_ratio": 6.0,
                "corrected_status": "未定常",
            },
        },
        {
            "id": "X124-F2",
            "severity": "high",
            "title": "X116 AMR flow_passes uses 6*hull_length instead of the streamwise grid length",
            "evidence": {
                "affected_runs": [run["run_unit_id"] for run in amr],
                "reported_over_correct_ratio": 3.5,
                "all_sparse_histories_withheld": True,
            },
        },
        {
            "id": "X124-F3",
            "severity": "high",
            "title": "Re1000 is structurally nonstationary despite the archived convergence claim",
            "evidence": {
                "run_unit_id": "re1000:L80:mix50",
                "flow_through_steps": next(run["flow_through_steps"] for run in runs if run["run_unit_id"] == "re1000:L80:mix50"),
                "total_flow_passes": next(run["total_flow_passes"] for run in runs if run["run_unit_id"] == "re1000:L80:mix50"),
                "corrected_status": "未定常",
            },
        },
        {
            "id": "X124-F4",
            "severity": "blocking_for_archived_C_T",
            "title": "All four benchmark dense histories contain non-positive C_T samples",
            "evidence": {
                "affected_runs": [run["run_unit_id"] for run in nonpositive_benchmark],
                "nonpositive_counts": {run["run_unit_id"]: run["nonpositive_samples"] for run in nonpositive_benchmark},
            },
        },
    ]
    return {
        "schema": SCHEMA,
        "reference": REFERENCE,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_C_T_claim": False,
            "stationarity_gate": "X59 exact complete-FTT Student-t gate",
            "flow_through_definition": "streamwise computational-domain length / lattice speed",
            "extension_meaning": "structural lower bound only; future drift/trend/CI are not predicted",
        },
        "summary": summary,
        "source_files": _source_files(runs),
        "findings": findings,
        "runs": runs,
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental accuracy comparison",
            "future stationarity after extension",
            "independent human review",
        ],
        "disposition": "request_changes_to_archived_stationarity_labels",
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}g}"


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X124 — archived SUBOFF stationarity and extension audit",
        "",
        "## Result",
        "",
        f"- Unique archived run units: **{summary['n_unique_run_units']}** "
        f"({summary['n_dense_histories']} dense, {summary['n_sparse_histories']} sparse, "
        f"{summary['n_summary_only_records']} summary-only).",
        f"- Structural preconditions failed: **{summary['n_structural_preconditions_failed']}/{summary['n_unique_run_units']}**; "
        f"eligible archived C_T values: **{summary['n_ct_evidence_eligible']}/{summary['n_unique_run_units']}**.",
        f"- X49 reproduction: maximum relative difference **{summary['max_x49_relative_difference']:.3e}** over four dense benchmark runs.",
        f"- X116 status corrections: **{summary['n_x116_status_corrections']}/4** WITHHELD rows become 未定常.",
        f"- Domain-length FTT corrections: **{summary['n_amr_ftt_corrections']}/14** AMR rows (3.5x) and "
        f"**{summary['n_sail_ftt_corrections']}/3** sail rows (FTT 6x low).",
        "",
        "## Method",
        "",
        "Flow-through time is recomputed as streamwise computational-domain length divided by lattice speed. "
        "Dense histories are passed to the unchanged X59 gate. Sparse histories are not interpolated or "
        "silently treated as dense. The extension planner solves the three structural constraints exactly: "
        "warmup ≥2 FTT, post-warmup window ≥20%, and ≥8 complete FTT blocks. It reports a lower bound on "
        "additional solver steps and explicitly does not predict future drift, trend, or confidence intervals.",
        "",
        "## Unified inventory",
        "",
        "| run unit | family | steps | FTT steps | total flow passes | warmup FTT | status | min additional steps | evidence |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for run in payload["runs"]:
        lines.append(
            "| {run} | {family} | {steps} | {ftt} | {passes} | {warmup} | {status} | {additional} | {evidence} |".format(
                run=run["run_unit_id"],
                family=run["family"],
                steps=run["total_steps"],
                ftt=_fmt(run["flow_through_steps"]),
                passes=_fmt(run["total_flow_passes"]),
                warmup=_fmt(run["warmup_ftt"]),
                status=run["stationarity_status"],
                additional=run["extension_plan"]["min_additional_steps"],
                evidence=run["evidence_status"],
            )
        )
    lines.extend([
        "",
        "## Material findings",
        "",
    ])
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['title']}")
        lines.append("")
        lines.append(f"Severity: **{finding['severity']}**.")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(finding["evidence"], ensure_ascii=False, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    lines.extend([
        "## Interpretation and limits",
        "",
        "No archived run is eligible as a stationary C_T result. The step counts are structural minima, not "
        "a promise that extension will pass the statistical gate. Four benchmark histories also contain "
        "non-positive C_T samples and require physical/normalization review or rerun rather than simple "
        "extension. Sparse AMR histories require dense force logging before X59 can be applied. Summary-only "
        "records cannot be rehabilitated without recovering or rerunning the underlying force history.",
        "",
        "No solver step, remote job, grid-convergence study, or experimental accuracy claim is made.",
        "",
        "## Checks not run",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.append("")
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> bool:
    payload = build_payload()
    stored = _load_json(out)
    markdown_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    json_ok = stored == payload
    print(json.dumps({"json_match": json_ok, "markdown_match": markdown_ok, "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
    return json_ok and markdown_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="verify stored evidence against a fresh recomputation")
    args = parser.parse_args(argv)
    if args.write:
        payload = build_payload()
        write_evidence(payload)
        print(json.dumps({"written": [_relative(DEFAULT_OUT), _relative(DEFAULT_MD)], "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0
    return 0 if check_evidence() else 1


if __name__ == "__main__":
    raise SystemExit(main())
