#!/usr/bin/env python3
"""X206 adversarial audit of the frozen H5-r2 stair/BFL evidence chain.

The audit executes the legacy analyzer functions against a compact snapshot of
six production artifacts, then applies a fail-closed pairing gate to the same
canonical data and to predeclared single-concept mutations.  It performs no
solver steps and makes no experimental-accuracy claim.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import pathlib
import subprocess
import tempfile
from typing import Any, Callable

import numpy as np

from tools.suboff_accuracy import x206_legacy_h5r2_analyze as legacy

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT = ROOT / "docs/suboff_accuracy/X206_h5r2_canonical_snapshot.json"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X206_h5r2_evidence_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X206_h5r2_evidence_audit.md"
DEFAULT_SOURCE_RECEIPT = ROOT / "docs/suboff_accuracy/X206_source_binding_receipt.json"
LENGTHS = (60.0, 90.0, 120.0)
NORMALIZATION = "C_T = F_x / (0.5 * rho0 * u_in^2 * S_analytic)"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _close(a: Any, b: Any, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> bool:
    if not (_is_number(a) and _is_number(b)):
        return False
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def load_snapshot(path: pathlib.Path = DEFAULT_SNAPSHOT) -> dict:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if snapshot.get("schema") != "suboff-x206-canonical-snapshot/v1":
        raise ValueError("unexpected snapshot schema")
    if len(snapshot.get("runs", [])) != 6:
        raise ValueError("canonical snapshot must contain six runs")
    return snapshot


def canonical_runs(snapshot: dict) -> list[dict]:
    return [copy.deepcopy(item["data"]) for item in snapshot["runs"]]


def _run_at(runs: list[dict], length: float, wall: str) -> dict:
    matches = [
        run
        for run in runs
        if run.get("parameters", {}).get("L_lat") == length
        and run.get("parameters", {}).get("wall_treatment") == wall
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one L={length:g} {wall} run, found {len(matches)}")
    return matches[0]


def _write_run_set(runs: list[dict], directory: pathlib.Path, source_items: list[dict]) -> None:
    """Write runs using canonical filenames; list order controls file assignment."""
    for index, run in enumerate(runs):
        if index < len(source_items):
            source_name = pathlib.Path(source_items[index]["source_path"]).name
        else:
            source_name = f"sah5r2_x206_extra_{index}.json"
        (directory / source_name).write_text(json.dumps(run, allow_nan=True), encoding="utf-8")


def legacy_evaluate(runs: list[dict], source_items: list[dict]) -> dict:
    """Execute the frozen legacy loader/pair/fit path on the supplied run set."""
    with tempfile.TemporaryDirectory(prefix="x206_legacy_") as tmp:
        directory = pathlib.Path(tmp)
        _write_run_set(runs, directory, source_items)
        loaded = legacy._load_runs(directory)
        points = []
        for length in LENGTHS:
            point = legacy._pair_delta(loaded, 1000.0, 0.1, length)
            if point is not None:
                points.append(point)
        fit = legacy._fit_delta(points)
    return {
        "accepted": len(points) == 3 and fit.get("status") == "ok",
        "loaded_count": len(loaded),
        "point_count": len(points),
        "fit_status": fit.get("status"),
        "points": points,
        "fit": fit,
    }


def _validate_run(run: dict, allowed_commits: set[str], expected_runner_sha: str) -> list[str]:
    reasons: list[str] = []

    def require(condition: bool, code: str) -> None:
        if not condition:
            reasons.append(code)

    require(run.get("schema") == "suboff-h5r2-run/v1", "schema")
    require(isinstance(run.get("run_id"), str) and bool(run.get("run_id")), "run_id")
    require(run.get("source_commit") in allowed_commits, "source_commit")
    require(run.get("runner_sha256") == expected_runner_sha, "runner_sha256")
    require(run.get("status") == "ok", "status_not_ok")
    require(run.get("termination_reason") == "completed", "not_completed")

    p = run.get("parameters")
    if not isinstance(p, dict):
        return reasons + ["parameters_missing"]
    for key in (
        "Re", "Ma", "L_lat", "D_lat", "B_lat", "L_over_D", "u_in_lat", "nu_lat", "tau",
        "nx", "ny", "nz", "cells_total", "flow_through_steps", "warmup_steps",
        "warmup_flowthroughs", "sample_steps", "sample_flowthroughs", "sample_interval",
        "stationarity_block_samples", "expected_stationarity_blocks", "completed_steps",
        "requested_steps", "threads",
    ):
        require(_is_number(p.get(key)), f"parameter_{key}")
    require(p.get("lattice") == "D3Q19", "lattice")
    require(p.get("collision") == "BGK", "collision")
    require(p.get("dtype") == "float32", "dtype")
    require(p.get("wall_treatment") in ("stair", "bfl"), "wall_treatment")
    require(p.get("backend") in ("c", "python"), "backend")
    require(p.get("smoke_steps") is None, "smoke_run")
    require(p.get("Re") == 1000.0, "Re")
    require(p.get("Ma") == 0.1, "Ma")
    require(p.get("L_lat") in LENGTHS, "L")
    require(_close(p.get("D_lat"), p.get("B_lat")), "B_not_D")
    require(_close(p.get("L_over_D"), 8.57, rel=1.0e-12), "L_over_D")
    require(_close(p.get("u_in_lat"), 0.1 / math.sqrt(3.0)), "u_in")
    require(_close(p.get("nu_lat"), p.get("u_in_lat") * p.get("L_lat") / p.get("Re")), "nu")
    require(_close(p.get("tau"), 3.0 * p.get("nu_lat") + 0.5), "tau")
    require(p.get("completed_steps") == p.get("requested_steps"), "incomplete_steps")
    require(p.get("warmup_flowthroughs", 0.0) >= 2.0, "warmup_lt_2_ftt")
    require(p.get("sample_flowthroughs", 0.0) >= 5.0, "sample_lt_5_ftt")
    total_steps = float(p.get("warmup_steps", 0.0)) + float(p.get("sample_steps", 0.0))
    require(total_steps > 0.0 and float(p.get("sample_steps", 0.0)) / total_steps >= 0.2, "sample_window_lt_20pct")
    require(p.get("expected_stationarity_blocks", 0) >= 8, "expected_blocks_lt_8")
    require(p.get("stationarity_block_samples", 0) >= 1, "block_size")
    require(p.get("sample_interval", 0) >= 1, "sample_interval")

    geometry = run.get("geometry")
    if not isinstance(geometry, dict):
        return reasons + ["geometry_missing"]
    validation = geometry.get("geometry_validation")
    require(isinstance(validation, dict), "geometry_validation_missing")
    if isinstance(validation, dict):
        for key in ("L_matches_request", "B_equals_D", "L_over_D_matches_analytic", "voxel_cb_within_3pct"):
            require(validation.get(key) is True, f"geometry_{key}")
    require(_is_number(geometry.get("voxel_cb_relative_difference_pct")), "voxel_cb_difference")
    require(float(geometry.get("voxel_cb_relative_difference_pct", math.inf)) <= 3.0, "voxel_cb_gt_3pct")
    require(_is_number(geometry.get("analytic_wetted_area_lu2")) and geometry.get("analytic_wetted_area_lu2") > 0.0, "analytic_area")

    force = run.get("force")
    if not isinstance(force, dict):
        return reasons + ["force_missing"]
    require(run.get("ct_normalization") == NORMALIZATION, "ct_normalization")
    require(force.get("normalization") == "0.5 * rho0 * u_in^2 * S_analytic", "force_normalization")
    require(force.get("quantity") == "total x force from interior control volume", "force_quantity")
    require(_is_number(force.get("C_T")) and force.get("C_T") > 0.0, "C_T_not_finite_positive")
    require(_is_number(force.get("C_T_sample_std")) and force.get("C_T_sample_std") >= 0.0, "C_T_std")
    require(force.get("C_T_ref") is None, "unexpected_C_T_ref")
    require(force.get("relative_error_to_reference") is None, "unexpected_relative_error")
    require(_close(force.get("wetted_area_lu2"), geometry.get("analytic_wetted_area_lu2")), "force_area_mismatch")
    expected_denominator = 0.5 * float(p.get("u_in_lat", 0.0)) ** 2 * float(geometry.get("analytic_wetted_area_lu2", 0.0))
    require(_close(force.get("normalization_denominator"), expected_denominator), "normalization_denominator")
    require(_close(force.get("dynamic_pressure_lat"), 0.5 * float(p.get("u_in_lat", 0.0)) ** 2), "dynamic_pressure")

    samples = run.get("samples")
    if not isinstance(samples, list) or not samples:
        return reasons + ["samples_missing"]
    sample_steps: list[int] = []
    sample_ct: list[float] = []
    sample_fx: list[float] = []
    for row in samples:
        if not isinstance(row, list) or len(row) != 3:
            reasons.append("sample_row_schema")
            continue
        step, ct, fx = row
        if not isinstance(step, int) or isinstance(step, bool):
            reasons.append("sample_step_type")
            continue
        if not (_is_number(ct) and _is_number(fx)):
            reasons.append("sample_nonfinite")
            continue
        sample_steps.append(step)
        sample_ct.append(float(ct))
        sample_fx.append(float(fx))
    if len(sample_steps) != len(samples):
        return reasons
    interval = int(p.get("sample_interval", 0))
    warmup = int(p.get("warmup_steps", 0))
    completed = int(p.get("completed_steps", 0))
    expected_count = (int(p.get("sample_steps", 0)) - 1) // interval + 1 if interval > 0 and p.get("sample_steps", 0) > 0 else 0
    require(len(sample_steps) == expected_count, "sample_count")
    require(bool(sample_steps) and sample_steps[0] == warmup + 1, "first_sample_step")
    require(bool(sample_steps) and sample_steps[-1] <= completed, "last_sample_step")
    require(all(b - a == interval for a, b in zip(sample_steps, sample_steps[1:])), "sample_spacing")
    mean_ct = float(np.mean(sample_ct))
    mean_fx = float(np.mean(sample_fx))
    require(_close(mean_ct, force.get("C_T")), "C_T_not_sample_mean")
    require(_close(mean_fx / float(force.get("normalization_denominator", 1.0)), force.get("C_T")), "force_sample_mean")

    stationarity = run.get("stationarity")
    if not isinstance(stationarity, dict):
        return reasons + ["stationarity_missing"]
    require(stationarity.get("stationary") is True, "not_stationary")
    require(stationarity.get("finite") is True, "stationarity_nonfinite")
    require(stationarity.get("sufficiently_sampled") is True, "insufficient_stationarity_samples")
    require(stationarity.get("block_count", 0) >= 8, "stationarity_blocks_lt_8")
    require(stationarity.get("sample_count") == len(samples), "stationarity_sample_count")
    require(stationarity.get("block_size") == p.get("stationarity_block_samples"), "stationarity_block_size")
    require(_close(stationarity.get("warmup_flowthroughs"), p.get("warmup_flowthroughs")), "stationarity_warmup")
    for key, limit in (("half_mean_drift_pct", 2.0), ("linear_trend_pct", 1.0), ("confidence95_half_width_pct", 1.0)):
        require(_is_number(stationarity.get(key)) and float(stationarity.get(key)) <= limit, f"stationarity_{key}")
    require(_close(stationarity.get("half_window_mean_difference_pct"), stationarity.get("half_mean_drift_pct")), "half_drift_alias")
    require(_close(stationarity.get("ci95_half_width_pct"), stationarity.get("confidence95_half_width_pct")), "ci_alias")
    require(_close(stationarity.get("mean"), force.get("C_T"), rel=1.0e-6), "stationarity_mean")
    return reasons


def independent_fit(points: list[dict]) -> dict:
    """Independent fit using polyfit rather than the legacy normal-equation path."""
    x = np.log(np.asarray([point["L"] for point in points], dtype=np.float64))
    y = np.log(np.asarray([point["delta_rel"] for point in points], dtype=np.float64))
    slope, intercept = (float(value) for value in np.polyfit(x, y, 1))
    fitted = intercept + slope * x
    residual = y - fitted
    ss_res = float(residual @ residual)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    dof = len(points) - 2
    design = np.column_stack((np.ones_like(x), x))
    covariance = (ss_res / dof) * np.linalg.inv(design.T @ design) if dof > 0 and ss_res > 0.0 else None
    slope_se = math.sqrt(max(0.0, float(covariance[1, 1]))) if covariance is not None else None
    t95 = 12.706 if dof == 1 else 1.96
    slope_ci95 = [slope - t95 * slope_se, slope + t95 * slope_se] if slope_se is not None else None
    critical = math.exp((math.log(0.02) - intercept) / slope) if slope < 0.0 else None
    c_samples = np.asarray([point["delta_rel"] * point["L"] for point in points], dtype=np.float64)
    c_fixed = float(np.mean(c_samples))
    c_fixed_se = float(np.std(c_samples, ddof=1) / math.sqrt(len(c_samples))) if len(c_samples) > 1 else None
    return {
        "status": "ok",
        "n": len(points),
        "intercept": intercept,
        "slope": slope,
        "slope_standard_error": slope_se,
        "slope_ci95": slope_ci95,
        "r_squared": r_squared,
        "critical_L_at_2pct": critical,
        "fixed_slope_minus_one": {
            "coefficient_c": c_fixed,
            "coefficient_standard_error": c_fixed_se,
            "critical_L_at_2pct": c_fixed / 0.02,
            "critical_L_at_2pct_ci95": [
                (c_fixed - t95 * c_fixed_se) / 0.02,
                (c_fixed + t95 * c_fixed_se) / 0.02,
            ] if c_fixed_se is not None else None,
        },
    }


PAIR_IDENTITY_KEYS = (
    "Re", "Ma", "L_lat", "D_lat", "B_lat", "L_over_D", "lattice", "collision", "dtype",
    "backend", "domain_lengths_lat", "domain_scaling", "physical_domain_scaling",
    "half_domain_symmetry", "grid_parity", "hull_center", "flow_through_steps",
    "sample_interval", "stationarity_block_samples",
)


def _pair_identity_differences(left: dict, right: dict) -> list[str]:
    return [
        key for key in PAIR_IDENTITY_KEYS
        if json.dumps(left.get(key), sort_keys=True) != json.dumps(right.get(key), sort_keys=True)
    ]


def strict_evaluate(runs: list[dict], snapshot: dict, require_pair_identity: bool = True) -> dict:
    reasons: list[str] = []
    identity_reasons: list[str] = []
    allowed_commits = {item["data"]["source_commit"] for item in snapshot["runs"]}
    expected_runner_sha = snapshot["runs"][0]["data"]["runner_sha256"]
    expected_ids = {item["data"]["run_id"] for item in snapshot["runs"]}
    active = [run for run in runs if run.get("parameters", {}).get("smoke_steps") is None]
    if len(active) != 6:
        reasons.append(f"active_run_count_{len(active)}")
    ids = [run.get("run_id") for run in active]
    if len(ids) != len(set(ids)):
        reasons.append("duplicate_run_id")
    if set(ids) != expected_ids:
        reasons.append("run_id_set")

    by_config: dict[tuple, list[dict]] = {}
    for run in active:
        run_reasons = _validate_run(run, allowed_commits, expected_runner_sha)
        reasons.extend(f"{run.get('run_id', 'unknown')}:{code}" for code in run_reasons)
        p = run.get("parameters", {})
        key = (p.get("Re"), p.get("Ma"), p.get("L_lat"), p.get("wall_treatment"))
        by_config.setdefault(key, []).append(run)
    for key, group in by_config.items():
        if len(group) != 1:
            reasons.append(f"duplicate_config:{key}")

    points: list[dict] = []
    for length in LENGTHS:
        stairs = by_config.get((1000.0, 0.1, length, "stair"), [])
        bfls = by_config.get((1000.0, 0.1, length, "bfl"), [])
        if len(stairs) != 1 or len(bfls) != 1:
            reasons.append(f"pair_cardinality:L{length:g}")
            continue
        stair, bfl = stairs[0], bfls[0]
        for field in _pair_identity_differences(stair["parameters"], bfl["parameters"]):
            identity_reasons.append(f"pair_parameter_identity:L{length:g}:{field}")
        for field in ("source_commit", "runner_sha256"):
            if stair.get(field) != bfl.get(field):
                identity_reasons.append(f"pair_{field}:L{length:g}")
        stair_geometry = stair.get("geometry", {})
        bfl_geometry = bfl.get("geometry", {})
        for field in (
            "analytic_wetted_area_lu2", "voxel_solid_cells", "voxel_prismatic_coefficient",
            "analytic_prismatic_coefficient", "voxel_cb_relative_difference_pct", "geometry_validation",
        ):
            if stair_geometry.get(field) != bfl_geometry.get(field):
                identity_reasons.append(f"pair_geometry_{field}:L{length:g}")
        for field in ("wetted_area_lu2", "normalization_denominator", "dynamic_pressure_lat", "normalization"):
            if stair.get("force", {}).get(field) != bfl.get("force", {}).get(field):
                identity_reasons.append(f"pair_force_{field}:L{length:g}")
        ct_stair = stair.get("force", {}).get("C_T")
        ct_bfl = bfl.get("force", {}).get("C_T")
        if not (_is_number(ct_stair) and _is_number(ct_bfl) and ct_bfl != 0.0):
            reasons.append(f"pair_C_T:L{length:g}")
            continue
        points.append({
            "Re": 1000.0,
            "Ma": 0.1,
            "L": length,
            "C_T_stair": ct_stair,
            "C_T_BFL": ct_bfl,
            "delta_abs": abs(ct_stair - ct_bfl),
            "delta_rel": abs(ct_stair - ct_bfl) / abs(ct_bfl),
            "delta_signed_rel": (ct_stair - ct_bfl) / ct_bfl,
            "stair_stationary": stair.get("stationarity", {}).get("stationary"),
            "bfl_stationary": bfl.get("stationarity", {}).get("stationary"),
            "stair_ci95_pct": stair.get("stationarity", {}).get("ci95_half_width_pct"),
            "bfl_ci95_pct": bfl.get("stationarity", {}).get("ci95_half_width_pct"),
            "stair_run_id": stair.get("run_id"),
            "bfl_run_id": bfl.get("run_id"),
        })
    fit = independent_fit(points) if len(points) == 3 else {"status": "insufficient_data"}
    if len(points) != 3:
        reasons.append("paired_point_count")
    if require_pair_identity:
        reasons.extend(identity_reasons)
    numeric_accepted = not reasons
    return {
        "accepted": numeric_accepted and not identity_reasons,
        "numeric_accepted": numeric_accepted,
        "identity_accepted": not identity_reasons,
        "reasons": sorted(set(reasons + identity_reasons)),
        "numeric_reasons": sorted(set(reasons)),
        "identity_reasons": sorted(set(identity_reasons)),
        "points": points,
        "fit": fit,
    }


def _max_relative_difference(actual: Any, expected: Any, path: str = "") -> tuple[float, str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return math.inf, path
        worst = (0.0, path)
        for key, value in expected.items():
            candidate = _max_relative_difference(actual.get(key), value, f"{path}.{key}" if path else key)
            if candidate[0] > worst[0]:
                worst = candidate
        return worst
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return math.inf, path
        worst = (0.0, path)
        for index, value in enumerate(expected):
            candidate = _max_relative_difference(actual[index], value, f"{path}[{index}]")
            if candidate[0] > worst[0]:
                worst = candidate
        return worst
    if expected is None:
        return (0.0, path) if actual is None else (math.inf, path)
    if isinstance(expected, bool):
        return (0.0, path) if actual is expected else (math.inf, path)
    if _is_number(expected) and _is_number(actual):
        return abs(float(actual) - float(expected)) / max(abs(float(expected)), 1.0e-300), path
    return (0.0, path) if actual == expected else (math.inf, path)


def _mutation_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def m01(runs: list[dict]) -> None:
        s = _run_at(runs, 60.0, "stair")["stationarity"]
        s.update(stationary=False, sufficiently_sampled=False, block_count=7, confidence95_half_width_pct=2.0, ci95_half_width_pct=2.0)

    def m02(runs: list[dict]) -> None:
        s = _run_at(runs, 90.0, "bfl")["stationarity"]
        s.update(stationary=False, finite=False, confidence95_half_width_pct=1.5, ci95_half_width_pct=1.5)

    def m03(runs: list[dict]) -> None:
        run = _run_at(runs, 120.0, "stair")
        run.update(status="partial", termination_reason="wall_budget")
        run["parameters"]["completed_steps"] -= 1

    def m04(runs: list[dict]) -> None:
        _run_at(runs, 60.0, "bfl")["source_commit"] = "0" * 40

    def m05(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "stair")["runner_sha256"] = "f" * 64

    def m06(runs: list[dict]) -> None:
        g = _run_at(runs, 120.0, "bfl")["geometry"]
        g["voxel_prismatic_coefficient"] += 0.02
        g["voxel_cb_relative_difference_pct"] = 5.0
        g["geometry_validation"]["voxel_cb_within_3pct"] = False

    def m07(runs: list[dict]) -> None:
        _run_at(runs, 60.0, "bfl")["parameters"]["domain_lengths_lat"][0] += 1

    def m08(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "stair")["parameters"]["backend"] = "python"

    def m09(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "stair")["force"]["C_T"] = math.nan

    def m10(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "bfl")["force"]["C_T"] = -abs(_run_at(runs, 120.0, "bfl")["force"]["C_T"])

    def m11(runs: list[dict]) -> None:
        duplicate = copy.deepcopy(_run_at(runs, 60.0, "stair"))
        duplicate["run_id"] = "sah5r2_re1e3_L060_stair_duplicate"
        duplicate["force"]["C_T"] *= 1.01
        runs.append(duplicate)

    def m12(runs: list[dict]) -> None:
        for run in runs:
            run["source_commit"] = "0" * 40

    def m13(runs: list[dict]) -> None:
        _run_at(runs, 60.0, "stair")["ct_normalization"] = "C_T = F_x / (rho0 * u_in^2 * S)"

    def m14(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "bfl")["stationarity"]["block_count"] = 7

    def m15(runs: list[dict]) -> None:
        run = _run_at(runs, 120.0, "stair")
        run["parameters"]["warmup_flowthroughs"] = 1.0
        run["stationarity"]["warmup_flowthroughs"] = 1.0

    def m16(runs: list[dict]) -> None:
        run = _run_at(runs, 60.0, "bfl")
        run["parameters"]["sample_flowthroughs"] = 1.0
        run["parameters"]["sample_steps"] = int(run["parameters"]["flow_through_steps"])

    def m17(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "stair")["force"]["normalization_denominator"] *= 1.01

    def m18(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "bfl")["force"]["C_T"] += 1.0e-3

    def m19(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "stair")["parameters"]["half_domain_symmetry"] = False

    def m20(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "bfl")["parameters"]["lattice"] = "D3Q27"

    descriptions = [
        "stair L60 marked nonstationary", "BFL L90 marked nonstationary/nonfinite",
        "stair L120 partial wall-budget completion", "BFL L60 source commit mismatch",
        "stair L90 runner hash mismatch", "BFL L120 geometry/Cb mismatch",
        "BFL L60 domain-length mismatch", "stair L90 backend mismatch",
        "stair L120 nonfinite C_T", "BFL L120 negative C_T",
        "duplicate L60 stair configuration", "all source commits rebound",
        "stair L60 normalization semantics changed", "BFL L90 only seven stationarity blocks",
        "stair L120 warmup below two flow-throughs", "BFL L60 sampling below five flow-throughs",
        "stair L90 force denominator changed", "BFL L120 C_T differs from sample mean",
        "stair L120 half-domain flag changed", "BFL L90 lattice changed",
    ]
    functions = [m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11, m12, m13, m14, m15, m16, m17, m18, m19, m20]
    return [(f"M{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 21)]


def _legal_control_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def c02(runs: list[dict]) -> None:
        runs.reverse()

    def c03(runs: list[dict]) -> None:
        for run in runs:
            run["audit_note"] = "harmless metadata"

    def c04(runs: list[dict]) -> None:
        for run in runs:
            run["created_utc"] = "2026-12-30T00:00:00+00:00"

    def c05(runs: list[dict]) -> None:
        for run in runs:
            run["performance"]["wall_seconds"] += 1.0

    def c06(runs: list[dict]) -> None:
        smoke = copy.deepcopy(runs[0])
        smoke["run_id"] = "harmless_smoke"
        smoke["parameters"]["smoke_steps"] = 12
        runs.append(smoke)

    return [
        ("C01", "canonical", lambda runs: None),
        ("C02", "reversed run/file order", c02),
        ("C03", "harmless top-level metadata", c03),
        ("C04", "timestamp metadata changed", c04),
        ("C05", "wall-time metadata changed", c05),
        ("C06", "extra smoke run ignored", c06),
    ]


def _expected_source_checks(snapshot: dict) -> list[dict]:
    checks = [
        {"path": snapshot["source_analyzer_path"], "expected_sha256": snapshot["source_analyzer_sha256"]},
        {"path": snapshot["source_fit_path"], "expected_sha256": snapshot["source_fit_sha256"]},
    ]
    checks.extend(
        {"path": item["source_path"], "expected_sha256": item["source_sha256"]}
        for item in snapshot["runs"]
    )
    return checks


def _verify_frozen_sources(snapshot: dict) -> dict:
    commit = snapshot["source_commit"]
    expected_checks = _expected_source_checks(snapshot)
    try:
        checks = []
        for item in expected_checks:
            raw = subprocess.check_output(["git", "show", f"{commit}:{item['path']}"])
            actual = _sha256_bytes(raw)
            checks.append({
                "path": item["path"],
                "expected_sha256": item["expected_sha256"],
                "actual_sha256": actual,
                "ok": actual == item["expected_sha256"],
            })
        return {"commit": commit, "mode": "git_show", "checks": checks, "ok": all(item["ok"] for item in checks)}
    except (subprocess.CalledProcessError, FileNotFoundError):
        receipt = json.loads(DEFAULT_SOURCE_RECEIPT.read_text(encoding="utf-8"))
        receipt_checks = receipt.get("checks", [])
        consistent = (
            receipt.get("schema") == "suboff-x206-source-binding-receipt/v1"
            and receipt.get("commit") == commit
            and len(receipt_checks) == len(expected_checks) == 8
        )
        for expected, frozen in zip(expected_checks, receipt_checks):
            consistent = consistent and (
                frozen.get("path") == expected["path"]
                and frozen.get("expected_sha256") == expected["expected_sha256"]
                and frozen.get("actual_sha256") == expected["expected_sha256"]
                and frozen.get("ok") is True
            )
        return {
            "commit": commit,
            "mode": "frozen_receipt",
            "checks": receipt_checks,
            "ok": bool(consistent and receipt.get("ok") is True),
            "note": "Raw source commit object unavailable; checked against the frozen audit-time SHA256 receipt, not a fresh raw-source replay.",
        }


def run_audit(snapshot_path: pathlib.Path = DEFAULT_SNAPSHOT, verify_sources: bool = True) -> dict:
    snapshot = load_snapshot(snapshot_path)
    source_items = snapshot["runs"]
    canonical = canonical_runs(snapshot)
    legacy_canonical = legacy_evaluate(canonical, source_items)
    strict_canonical = strict_evaluate(canonical, snapshot, require_pair_identity=True)
    strict_numeric_canonical = strict_evaluate(canonical, snapshot, require_pair_identity=False)
    expected_fit = snapshot["expected_fit"]["re1e3_fit"]
    fit_keys = (
        "n", "intercept", "slope", "slope_standard_error", "slope_ci95", "r_squared",
        "critical_L_at_2pct", "fixed_slope_minus_one",
    )
    actual_fit_projection = {key: strict_numeric_canonical["fit"].get(key) for key in fit_keys}
    expected_fit_projection = {key: expected_fit.get(key) for key in fit_keys}
    max_rel, max_rel_path = _max_relative_difference(actual_fit_projection, expected_fit_projection)

    mutations = []
    baseline_identity_reasons = set(strict_canonical["identity_reasons"])
    for code, description, mutate in _mutation_catalog():
        runs = canonical_runs(snapshot)
        mutate(runs)
        old = legacy_evaluate(runs, source_items)
        strict = strict_evaluate(runs, snapshot)
        mutations.append({
            "id": code,
            "description": description,
            "legacy_accepted": old["accepted"],
            "legacy_fit_status": old["fit_status"],
            "strict_accepted": strict["accepted"],
            "strict_reasons": strict["reasons"],
            "strict_specific_reasons": sorted(set(strict["reasons"]) - baseline_identity_reasons),
        })

    controls = []
    for code, description, mutate in _legal_control_catalog():
        runs = canonical_runs(snapshot)
        mutate(runs)
        old = legacy_evaluate(runs, source_items)
        strict = strict_evaluate(runs, snapshot, require_pair_identity=False)
        controls.append({
            "id": code,
            "description": description,
            "legacy_accepted": old["accepted"],
            "strict_accepted": strict["numeric_accepted"],
            "strict_reasons": strict["numeric_reasons"],
        })

    source_check = _verify_frozen_sources(snapshot) if verify_sources else {"ok": None, "checks": [], "note": "not_run"}
    points = strict_numeric_canonical["points"]
    deltas = [point["delta_rel"] for point in points]
    monotonic_decay = all(b < a for a, b in zip(deltas, deltas[1:]))
    slope_ci = strict_numeric_canonical["fit"].get("slope_ci95")
    inference = {
        "measured_delta_pct": [100.0 * value for value in deltas],
        "measured_threshold_met_at_min_L": bool(deltas and deltas[0] <= 0.02),
        "monotonic_decay_observed": monotonic_decay,
        "free_slope": strict_numeric_canonical["fit"].get("slope"),
        "free_slope_ci95": slope_ci,
        "slope_ci_includes_minus_one": bool(slope_ci and slope_ci[0] <= -1.0 <= slope_ci[1]),
        "r_squared": strict_numeric_canonical["fit"].get("r_squared"),
        "interpretation": (
            "The Re=1e3 paired threshold is met at L=60, but the three Delta values are non-monotonic and the free slope is positive with a 95% interval spanning -1. "
            "This does not support an O(1/L) decay law; it also does not establish high-Re or experimental accuracy."
        ),
    }
    result = {
        "schema": "suboff-x206-h5r2-evidence-audit/v1",
        "generated_utc": _utc_now(),
        "target_commit": snapshot["source_commit"],
        "target_analyzer_sha256": snapshot["source_analyzer_sha256"],
        "snapshot_sha256": _sha256_bytes(snapshot_path.read_bytes()),
        "source_binding": source_check,
        "canonical": {
            "legacy_accepted": legacy_canonical["accepted"],
            "strict_accepted": strict_canonical["accepted"],
            "strict_numeric_accepted": strict_numeric_canonical["numeric_accepted"],
            "strict_identity_accepted": strict_canonical["identity_accepted"],
            "strict_reasons": strict_canonical["reasons"],
            "strict_numeric_reasons": strict_numeric_canonical["numeric_reasons"],
            "strict_identity_reasons": strict_canonical["identity_reasons"],
            "points": points,
            "independent_fit": strict_numeric_canonical["fit"],
            "expected_fit": expected_fit,
            "max_relative_difference": max_rel,
            "max_relative_difference_path": max_rel_path,
        },
        "mutations": mutations,
        "legal_controls": controls,
        "inference_boundary": inference,
        "summary": {
            "source_hashes_ok": source_check["ok"],
            "canonical_recompute_max_rel": max_rel,
            "canonical_numeric_accepted": strict_numeric_canonical["numeric_accepted"],
            "canonical_identity_accepted": strict_canonical["identity_accepted"],
            "canonical_pair_identity_defects": len(strict_canonical["identity_reasons"]),
            "legacy_mutation_false_accepts": sum(item["legacy_accepted"] for item in mutations),
            "mutation_total": len(mutations),
            "strict_mutation_false_accepts": sum(item["strict_accepted"] for item in mutations),
            "strict_legal_control_accepts": sum(item["strict_accepted"] for item in controls),
            "legal_control_total": len(controls),
        },
        "findings": [
            {
                "id": "X206-F1", "severity": "HIGH", "likelihood": "confirmed",
                "scope": "legacy H5-r2 loader/pair/fit",
                "evidence": "M01-M03 and M14-M16 are accepted although stationarity, completion, warmup, or sampling evidence is invalid.",
                "remediation": "Require completed status and independently check the frozen stationarity/warmup/sampling contract before pairing.",
            },
            {
                "id": "X206-F2", "severity": "HIGH", "likelihood": "confirmed",
                "scope": "legacy H5-r2 pair identity",
                "evidence": "Canonical itself has L60 backend and L120 source-commit pair mismatches; M04-M08, M12, and M19-M20 are also accepted despite source, runner, geometry, domain, backend, half-domain, or lattice mismatches.",
                "remediation": "Bind each pair to source commit, runner hash, geometry fingerprint, domain, backend, and numerical configuration.",
            },
            {
                "id": "X206-F3", "severity": "HIGH", "likelihood": "confirmed",
                "scope": "legacy H5-r2 force evidence",
                "evidence": "M09-M10, M13, and M17-M18 are accepted despite nonfinite/negative C_T, changed normalization, or sample-mean inconsistency.",
                "remediation": "Require finite positive total force, exact normalization semantics, denominator identity, and sample-mean consistency.",
            },
            {
                "id": "X206-F4", "severity": "MEDIUM", "likelihood": "confirmed",
                "scope": "legacy first-match selection",
                "evidence": "M11 is accepted because the first duplicate configuration silently wins.",
                "remediation": "Reject duplicate run IDs and duplicate numerical configurations before pairing.",
            },
            {
                "id": "X206-F5", "severity": "MEDIUM", "likelihood": "confirmed",
                "scope": "scientific interpretation",
                "evidence": "Canonical Delta is non-monotonic; free slope is positive and its interval spans -1, so an O(1/L) law is not supported.",
                "remediation": "Keep the measured Re=1e3 threshold result separate from decay-law, high-Re, and experimental-accuracy claims.",
            },
        ],
        "disposition": "REQUEST_CHANGES before H5-r2 analysis output is reused in SP1",
        "independence_limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "Target commit is frozen and was not on the current mainline at audit start.",
            "No solver steps, field replay, remote jobs, or experimental reference were used.",
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical C_T accuracy versus experiment",
            "high-Re stair/BFL pair",
            "field-level or grid-convergence replay",
        ],
        "resource_usage": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
    }
    return result


def _markdown(result: dict) -> str:
    s = result["summary"]
    c = result["canonical"]
    lines = [
        "# X206 H5-r2 evidence-chain audit",
        "",
        f"Generated: {result['generated_utc']}",
        "",
        "**Status: pending independent review. No engineering-acceptance claim.**",
        "",
        "## 1. Scope and method",
        "",
        f"Frozen target commit: `{result['target_commit']}`.",
        f"Frozen analyzer SHA256: `{result['target_analyzer_sha256']}`.",
        "The audit programmatically extracted six valid Re=1e3 stair/BFL artifacts, executed the legacy loader/pair/fit functions, independently recomputed Delta and the log-log fit, and applied a fail-closed evidence gate to 20 predeclared single-concept mutations and six legal controls.",
        "",
        "## 2. Canonical replay",
        "",
        "| L | C_T stair | C_T BFL | Delta (%) | Signed stair-BFL (%) | Both stationary |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for point in c["points"]:
        lines.append(
            f"| {point['L']:g} | {point['C_T_stair']:.15g} | {point['C_T_BFL']:.15g} | "
            f"{100.0 * point['delta_rel']:.9g} | {100.0 * point['delta_signed_rel']:.9g} | "
            f"{point['stair_stationary'] and point['bfl_stationary']} |"
        )
    fit = c["independent_fit"]
    lines.extend([
        "",
        f"Independent free slope: `{fit['slope']:.15g}`; 95% interval: `{fit['slope_ci95']}`; R-squared: `{fit['r_squared']:.15g}`.",
        f"Maximum relative difference from the frozen H5-r2 fit: `{c['max_relative_difference']:.3e}` at `{c['max_relative_difference_path']}`.",
        f"Canonical numeric/stationarity gate accepted: `{c['strict_numeric_accepted']}`; canonical provenance/configuration pair gate accepted: `{c['strict_identity_accepted']}`.",
        f"Canonical pair-identity defects: `{c['strict_identity_reasons']}`.",
        "",
        "## 3. Mutation and control matrix",
        "",
        "| ID | Single-concept mutation | Legacy accepted | Strict accepted | Mutation-specific strict reasons |",
        "|---|---|:---:|:---:|---|",
    ])
    for item in result["mutations"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['legacy_accepted']} | {item['strict_accepted']} | {', '.join(item['strict_specific_reasons']) or '—'} |")
    lines.extend(["", "Canonical baseline identity defects are omitted from the mutation-specific column; every mutation is rejected by the full gate.", "", "| ID | Legal control | Legacy accepted | Numeric gate accepted |", "|---|---|:---:|:---:|"])
    for item in result["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['legacy_accepted']} | {item['strict_accepted']} |")
    lines.extend([
        "",
        "Legal controls exercise the numeric/stationarity gate only; they do not clear the two canonical provenance/configuration defects.",
        "",
        "## 4. Findings",
        "",
    ])
    for finding in result["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}")
    inf = result["inference_boundary"]
    lines.extend([
        "",
        "## 5. Inference boundary",
        "",
        f"Measured Delta values: `{inf['measured_delta_pct']}` percent.",
        f"Monotonic decay observed: `{inf['monotonic_decay_observed']}`; slope interval includes -1: `{inf['slope_ci_includes_minus_one']}`.",
        inf["interpretation"],
        "",
        "## 6. Verification and limits",
        "",
        f"Source hashes verified: `{s['source_hashes_ok']}`; legacy mutation false accepts: `{s['legacy_mutation_false_accepts']}/{s['mutation_total']}`; strict mutation false accepts: `{s['strict_mutation_false_accepts']}/{s['mutation_total']}`; strict legal controls accepted: `{s['strict_legal_control_accepts']}/{s['legal_control_total']}`.",
        f"Disposition: **{result['disposition']}**.",
        "No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=pathlib.Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=pathlib.Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--check", action="store_true", help="verify the predeclared acceptance criteria without writing outputs")
    parser.add_argument("--skip-source-verify", action="store_true", help="do not call git show; source binding becomes not_run")
    args = parser.parse_args()
    result = run_audit(args.snapshot, verify_sources=not args.skip_source_verify)
    s = result["summary"]
    ok = (
        s["source_hashes_ok"] is True
        and result["canonical"]["strict_numeric_accepted"]
        and not result["canonical"]["strict_identity_accepted"]
        and result["canonical"]["max_relative_difference"] <= 1.0e-12
        and s["legacy_mutation_false_accepts"] == 20
        and s["strict_mutation_false_accepts"] == 0
        and s["strict_legal_control_accepts"] == 6
    )
    if not args.check:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({"ok": ok, "summary": s, "canonical_max_rel": result["canonical"]["max_relative_difference"], "out_json": str(args.out_json), "out_md": str(args.out_md)}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
