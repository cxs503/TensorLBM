#!/usr/bin/env python3
"""X209 adversarial audit of the frozen X206 H5-r2 evidence gate.

The audit loads the exact X206 gate and six-artifact snapshot from a frozen
commit, isolates two known baseline identity defects in memory, and tests
whether the gate binds raw sample histories and configuration metadata to
their summaries.  It performs no solver steps and makes no experimental
accuracy or engineering-acceptance claim.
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
import sys
import types
from typing import Any, Callable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET_COMMIT = "5f24d0f4d4ec7c7ca621c110d53a6822436d2e60"
TARGET_GATE_PATH = "tools/suboff_accuracy/x206_h5r2_evidence_audit.py"
TARGET_LEGACY_PATH = "tools/suboff_accuracy/x206_legacy_h5r2_analyze.py"
TARGET_SNAPSHOT_PATH = "docs/suboff_accuracy/X206_h5r2_canonical_snapshot.json"
TARGET_GATE_SHA256 = "50943e3770376e1ded58d9c8dd4c8954c9481d0f55f4f59fa0a0311ebe81f57e"
TARGET_SNAPSHOT_SHA256 = "3e4bf331d304c39f3fff6c04f0ed6c56c70cc2f0ff2a87c1cf87bebe90712e3a"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X209_x206_gate_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X209_x206_gate_audit.md"

_T975 = (
    math.inf, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
    2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
    2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(path: str) -> bytes:
    try:
        return subprocess.check_output(["git", "show", f"{TARGET_COMMIT}:{path}"], cwd=ROOT)
    except subprocess.CalledProcessError:
        # A merged checkout may retain the files without the original branch
        # ref.  The frozen SHA256 checks below still reject any changed source.
        candidate = ROOT / path
        if candidate.is_file():
            return candidate.read_bytes()
        raise


def _load_target() -> tuple[types.ModuleType, dict, dict]:
    """Load the frozen gate, its frozen legacy dependency, and snapshot."""
    sys.path.insert(0, str(ROOT))
    import tools.suboff_accuracy  # noqa: F401

    legacy_raw = _git_show(TARGET_LEGACY_PATH)
    legacy_module = types.ModuleType("tools.suboff_accuracy.x206_legacy_h5r2_analyze")
    legacy_module.__file__ = str(ROOT / TARGET_LEGACY_PATH)
    exec(compile(legacy_raw, legacy_module.__file__, "exec"), legacy_module.__dict__)
    sys.modules[legacy_module.__name__] = legacy_module

    gate_raw = _git_show(TARGET_GATE_PATH)
    gate_module = types.ModuleType("x209_frozen_x206_gate")
    gate_module.__file__ = str(ROOT / TARGET_GATE_PATH)
    exec(compile(gate_raw, gate_module.__file__, "exec"), gate_module.__dict__)

    snapshot_raw = _git_show(TARGET_SNAPSHOT_PATH)
    snapshot = json.loads(snapshot_raw)
    identity = {
        "target_commit": TARGET_COMMIT,
        "target_gate_path": TARGET_GATE_PATH,
        "target_gate_sha256": _sha256(gate_raw),
        "target_snapshot_path": TARGET_SNAPSHOT_PATH,
        "target_snapshot_sha256": _sha256(snapshot_raw),
        "target_gate_hash_ok": _sha256(gate_raw) == TARGET_GATE_SHA256,
        "target_snapshot_hash_ok": _sha256(snapshot_raw) == TARGET_SNAPSHOT_SHA256,
    }
    return gate_module, snapshot, identity


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _close(actual: Any, expected: Any, rel: float = 1.0e-10, abs_: float = 1.0e-12) -> bool:
    return _is_number(actual) and _is_number(expected) and math.isclose(
        float(actual), float(expected), rel_tol=rel, abs_tol=abs_
    )


def _student_t_975(dof: int) -> float:
    if dof < 1:
        return math.inf
    return _T975[dof] if dof < len(_T975) else 1.96


def _run_at(runs: list[dict], length: float, wall: str) -> dict:
    matches = [
        run for run in runs
        if run.get("parameters", {}).get("L_lat") == length
        and run.get("parameters", {}).get("wall_treatment") == wall
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one L={length:g} {wall} run, found {len(matches)}")
    return matches[0]


def _identity_normalized_runs(snapshot: dict) -> list[dict]:
    """Return an in-memory gate control with the two X206 baseline defects aligned.

    This is not a repair of archived evidence.  It only isolates mutation
    behavior from the already-known L60 backend and L120 source-commit pair
    defects, and is labelled as a synthetic control in every output.
    """
    runs = [copy.deepcopy(item["data"]) for item in snapshot["runs"]]
    stair60 = _run_at(runs, 60.0, "stair")
    bfl60 = _run_at(runs, 60.0, "bfl")
    stair120 = _run_at(runs, 120.0, "stair")
    bfl120 = _run_at(runs, 120.0, "bfl")
    stair60["parameters"]["backend"] = bfl60["parameters"]["backend"]
    stair120["source_commit"] = bfl120["source_commit"]
    return runs


def _recompute_stationarity(samples: list[float], block_size: int) -> dict:
    values = tuple(float(value) for value in samples)
    finite = bool(values) and all(math.isfinite(value) for value in values)
    if block_size < 1:
        raise ValueError("block_size must be positive")
    block_count = len(values) // block_size
    blocks = tuple(
        sum(values[index * block_size:(index + 1) * block_size]) / block_size
        for index in range(block_count)
    ) if finite else ()
    if not blocks:
        return {
            "sample_count": len(values), "block_size": block_size, "block_count": 0,
            "mean": math.nan, "block_means": [], "relative_range_pct": math.inf,
            "half_mean_drift_pct": math.inf, "linear_trend_pct": math.inf,
            "standard_error_pct": math.inf, "confidence95_half_width_pct": math.inf,
            "finite": finite, "sufficiently_sampled": False, "stationary": False,
        }
    mean = sum(blocks) / len(blocks)
    scale = abs(mean) if abs(mean) > 1.0e-30 else 1.0e-30
    relative_range = (max(blocks) - min(blocks)) / scale * 100.0
    if len(blocks) == 1:
        return {
            "sample_count": len(values), "block_size": block_size, "block_count": 1,
            "mean": mean, "block_means": list(blocks), "relative_range_pct": relative_range,
            "half_mean_drift_pct": math.inf, "linear_trend_pct": math.inf,
            "standard_error_pct": math.inf, "confidence95_half_width_pct": math.inf,
            "finite": finite, "sufficiently_sampled": False, "stationary": False,
        }
    split = len(blocks) // 2
    early = sum(blocks[:split]) / split
    late = sum(blocks[split:]) / (len(blocks) - split)
    half_drift = abs(late - early) / scale * 100.0
    x_mean = (len(blocks) - 1) / 2.0
    denominator = sum((index - x_mean) ** 2 for index in range(len(blocks)))
    slope = (
        sum((index - x_mean) * (value - mean) for index, value in enumerate(blocks)) / denominator
        if denominator > 0.0 else math.inf
    )
    trend = abs(slope) * max(len(blocks) - 1, 1) / scale * 100.0
    variance = sum((value - mean) ** 2 for value in blocks) / (len(blocks) - 1)
    standard_error = math.sqrt(variance / len(blocks)) / scale * 100.0
    ci95 = _student_t_975(len(blocks) - 1) * standard_error
    sufficiently_sampled = len(blocks) >= 8
    stationary = finite and sufficiently_sampled and half_drift <= 2.0 and trend <= 1.0 and ci95 <= 1.0
    return {
        "sample_count": len(values), "block_size": block_size, "block_count": len(blocks),
        "mean": mean, "block_means": list(blocks), "relative_range_pct": relative_range,
        "half_mean_drift_pct": half_drift, "linear_trend_pct": trend,
        "standard_error_pct": standard_error, "confidence95_half_width_pct": ci95,
        "finite": finite, "sufficiently_sampled": sufficiently_sampled,
        "stationary": stationary,
    }


def _max_relative_difference(actual: Any, expected: Any) -> float:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return math.inf
        return max((_max_relative_difference(actual.get(key), value) for key, value in expected.items()), default=0.0)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return math.inf
        return max((_max_relative_difference(a, e) for a, e in zip(actual, expected)), default=0.0)
    if isinstance(expected, bool) or expected is None:
        return 0.0 if actual is expected else math.inf
    if _is_number(expected) and _is_number(actual):
        return abs(float(actual) - float(expected)) / max(abs(float(expected)), 1.0e-300)
    return 0.0 if actual == expected else math.inf


def _archive_recompute(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        p = run["parameters"]
        samples = [float(row[1]) for row in run["samples"]]
        recomputed = _recompute_stationarity(samples, int(p["stationarity_block_samples"]))
        stored = run["stationarity"]
        keys = (
            "sample_count", "block_size", "block_count", "mean", "block_means",
            "relative_range_pct", "half_mean_drift_pct", "linear_trend_pct",
            "standard_error_pct", "confidence95_half_width_pct", "finite",
            "sufficiently_sampled", "stationary",
        )
        projection = {key: recomputed[key] for key in keys}
        stored_projection = {key: stored.get(key) for key in keys}
        max_rel = _max_relative_difference(stored_projection, projection)
        rows.append({
            "run_id": run["run_id"], "L": p["L_lat"], "wall_treatment": p["wall_treatment"],
            "sample_count": len(samples), "block_count": recomputed["block_count"],
            "max_relative_difference": max_rel,
            "recomputed": {key: recomputed[key] for key in (
                "mean", "half_mean_drift_pct", "linear_trend_pct", "confidence95_half_width_pct", "stationary"
            )},
        })
    return rows


def _additional_run_reasons(run: dict) -> list[str]:
    reasons: list[str] = []

    def require(condition: bool, code: str) -> None:
        if not condition:
            reasons.append(code)

    p = run.get("parameters", {})
    for key in ("nx", "ny", "nz", "cells_total", "threads"):
        require(isinstance(p.get(key), int) and not isinstance(p.get(key), bool), f"{key}_not_int")
    if all(isinstance(p.get(key), int) and not isinstance(p.get(key), bool) for key in ("nx", "ny", "nz", "cells_total")):
        require(p["nx"] > 0 and p["ny"] > 0 and p["nz"] > 0, "grid_nonpositive")
        require(p["cells_total"] == p["nx"] * p["ny"] * p["nz"], "cells_total_product")
        require(p.get("domain_lengths_lat") == [p["nx"], p["ny"], p["nz"]], "domain_lengths_grid")
    require(isinstance(p.get("threads"), int) and p.get("threads", 0) >= 1, "threads_positive")

    flow_through_steps = float(p.get("flow_through_steps", 0.0))
    require(flow_through_steps > 0.0, "flow_through_steps_positive")
    if flow_through_steps > 0.0:
        require(_close(p.get("warmup_flowthroughs"), p.get("warmup_steps") / flow_through_steps), "warmup_flowthrough_identity")
        require(_close(p.get("sample_flowthroughs"), p.get("sample_steps") / flow_through_steps), "sample_flowthrough_identity")
    require(p.get("completed_steps") == p.get("warmup_steps") + p.get("sample_steps"), "completed_step_sum")

    samples = run.get("samples", [])
    block_size = p.get("stationarity_block_samples")
    if isinstance(block_size, int) and block_size > 0 and samples:
        require(p.get("expected_stationarity_blocks") == len(samples) // block_size, "expected_block_count")
        recomputed = _recompute_stationarity([float(row[1]) for row in samples], block_size)
        stored = run.get("stationarity", {})
        for key in (
            "sample_count", "block_size", "block_count", "mean", "block_means",
            "relative_range_pct", "half_mean_drift_pct", "linear_trend_pct",
            "standard_error_pct", "confidence95_half_width_pct", "finite",
            "sufficiently_sampled", "stationary",
        ):
            require(_close(stored.get(key), recomputed[key]) if not isinstance(recomputed[key], (list, bool)) else stored.get(key) == recomputed[key], f"stationarity_{key}")
        require(_close(stored.get("half_window_mean_difference_pct"), recomputed["half_mean_drift_pct"]), "stationarity_half_alias")
        require(_close(stored.get("ci95_half_width_pct"), recomputed["confidence95_half_width_pct"]), "stationarity_ci_alias")
        require(_close(stored.get("warmup_flowthroughs"), p.get("warmup_flowthroughs")), "stationarity_warmup_identity")
    else:
        reasons.append("stationarity_block_size")

    force = run.get("force", {})
    denominator = force.get("normalization_denominator")
    if _is_number(denominator) and denominator != 0.0 and samples:
        ct_values = [float(row[1]) for row in samples]
        expected_std = float(np.std(ct_values, ddof=1)) if len(ct_values) > 1 else math.nan
        require(_close(force.get("C_T_sample_std"), expected_std), "force_sample_std")
        max_row_residual = max(abs(float(row[1]) - float(row[2]) / denominator) for row in samples)
        require(max_row_residual <= 1.0e-12 + 1.0e-10 * abs(float(force.get("C_T", 0.0))), "force_row_normalization")

    geometry = run.get("geometry", {})
    voxel_cb = geometry.get("voxel_prismatic_coefficient")
    analytic_cb = geometry.get("analytic_prismatic_coefficient")
    if _is_number(voxel_cb) and _is_number(analytic_cb) and analytic_cb != 0.0:
        computed = abs(float(voxel_cb) - float(analytic_cb)) / abs(float(analytic_cb)) * 100.0
        require(_close(geometry.get("voxel_cb_relative_difference_pct"), computed), "voxel_cb_difference_identity")
        expected_flag = computed <= 3.0
        require(geometry.get("geometry_validation", {}).get("voxel_cb_within_3pct") is expected_flag, "voxel_cb_flag")

    scaling = p.get("domain_scaling")
    physical = p.get("physical_domain_scaling")
    hull_center = p.get("hull_center")
    if isinstance(scaling, list) and isinstance(physical, list) and isinstance(hull_center, list):
        if p.get("half_domain_symmetry") is True:
            require(len(scaling) == 3 and len(physical) == 3 and len(hull_center) == 3, "half_domain_schema")
            require(_close(scaling[0], physical[0]) and _close(scaling[1], physical[1]), "half_domain_xy_scaling")
            require(_close(2.0 * scaling[2], physical[2]), "half_domain_z_scaling")
            require(_close(hull_center[2], 0.0), "half_domain_center")
        elif p.get("half_domain_symmetry") is False:
            require(scaling == physical, "full_domain_scaling")
            require(_close(hull_center[2], (p.get("nz", 0) - 1) / 2.0), "full_domain_center")
        else:
            reasons.append("half_domain_flag_type")
    else:
        reasons.append("domain_scaling_schema")
    return reasons


def _x209_evaluate(gate: types.ModuleType, runs: list[dict], snapshot: dict, require_pair_identity: bool = True) -> dict:
    target = gate.strict_evaluate(runs, snapshot, require_pair_identity=require_pair_identity)
    additional: list[str] = []
    for run in runs:
        if run.get("parameters", {}).get("smoke_steps") is None:
            additional.extend(f"{run.get('run_id', 'unknown')}:{code}" for code in _additional_run_reasons(run))
    additional = sorted(set(additional))
    base_accepted = target["accepted"] if require_pair_identity else target["numeric_accepted"]
    base_reasons = target["reasons"] if require_pair_identity else target["numeric_reasons"]
    return {
        "x206_accepted": base_accepted,
        "x206_numeric_accepted": target["numeric_accepted"],
        "x206_identity_accepted": target["identity_accepted"],
        "x206_reasons": base_reasons,
        "x209_accepted": base_accepted and not additional,
        "x209_reasons": sorted(set(base_reasons + additional)),
        "x209_additional_reasons": additional,
    }


def _mutation_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def m01(runs: list[dict]) -> None:
        run = _run_at(runs, 60.0, "stair")
        rows = run["samples"]
        mean = float(run["force"]["C_T"])
        denominator = float(run["force"]["normalization_denominator"])
        count = len(rows)
        values = mean + 0.20 * mean * np.linspace(-1.0, 1.0, count)
        values[-1] = mean * count - float(np.sum(values[:-1]))
        for row, value in zip(rows, values):
            row[1] = float(value)
            row[2] = float(value * denominator)

    def m02(runs: list[dict]) -> None:
        rows = _run_at(runs, 90.0, "stair")["samples"]
        fx = [row[2] for row in rows]
        for index, row in enumerate(rows):
            row[2] = fx[(index + 1) % len(fx)]

    def m03(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "bfl")["force"]["C_T_sample_std"] = 0.0

    def m04(runs: list[dict]) -> None:
        _run_at(runs, 60.0, "bfl")["parameters"]["cells_total"] += 1

    def m05(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "bfl")["parameters"]["nx"] += 1

    def m06(runs: list[dict]) -> None:
        _run_at(runs, 120.0, "stair")["parameters"]["threads"] = 0

    def m07(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 90.0, wall)["parameters"]["domain_lengths_lat"][0] += 1

    def m08(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 120.0, wall)["parameters"]["half_domain_symmetry"] = False

    def m09(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["parameters"]["expected_stationarity_blocks"] = 999

    def m10(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["parameters"]["sample_flowthroughs"] += 1.0

    def m11(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["geometry"]["voxel_cb_relative_difference_pct"] = 0.0

    def m12(runs: list[dict]) -> None:
        _run_at(runs, 90.0, "bfl")["stationarity"]["block_count"] = 7

    descriptions = [
        "raw L60 stair sample history replaced by a same-mean linear ramp",
        "L90 stair sample Fx values rotated without changing Ct",
        "L120 BFL force sample standard deviation set to zero",
        "L60 BFL cells_total incremented without changing grid shape",
        "L90 BFL nx incremented without changing domain metadata",
        "L120 stair thread count set to zero",
        "both L90 domain x lengths incremented without changing nx",
        "both L120 half-domain flags cleared while half-domain geometry remains",
        "both L60 expected stationarity block counts set to 999",
        "both L60 sample flow-through summaries incremented by one",
        "both L60 voxel Cb relative-difference summaries set to zero",
        "L90 BFL stationarity block count set to seven",
    ]
    functions = [m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11, m12]
    return [(f"M{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 13)]


def _probe_mutation(code: str, runs: list[dict]) -> dict:
    if code == "M01":
        run = _run_at(runs, 60.0, "stair")
        stat = _recompute_stationarity([row[1] for row in run["samples"]], run["parameters"]["stationarity_block_samples"])
        return {key: stat[key] for key in ("half_mean_drift_pct", "linear_trend_pct", "confidence95_half_width_pct", "stationary")}
    if code == "M02":
        run = _run_at(runs, 90.0, "stair")
        denominator = run["force"]["normalization_denominator"]
        return {"max_abs_row_residual": max(abs(row[1] - row[2] / denominator) for row in run["samples"])}
    if code == "M03":
        run = _run_at(runs, 120.0, "bfl")
        return {
            "stored_std": run["force"]["C_T_sample_std"],
            "recomputed_std": float(np.std([row[1] for row in run["samples"]], ddof=1)),
        }
    if code == "M04":
        p = _run_at(runs, 60.0, "bfl")["parameters"]
        return {"cells_total": p["cells_total"], "grid_product": p["nx"] * p["ny"] * p["nz"]}
    if code == "M05":
        p = _run_at(runs, 90.0, "bfl")["parameters"]
        return {"nx": p["nx"], "domain_x": p["domain_lengths_lat"][0]}
    if code == "M06":
        return {"threads": _run_at(runs, 120.0, "stair")["parameters"]["threads"]}
    if code == "M07":
        p = _run_at(runs, 90.0, "bfl")["parameters"]
        return {"domain_x": p["domain_lengths_lat"][0], "nx": p["nx"]}
    if code == "M08":
        p = _run_at(runs, 120.0, "bfl")["parameters"]
        return {"half_domain_symmetry": p["half_domain_symmetry"], "domain_scaling": p["domain_scaling"], "physical_domain_scaling": p["physical_domain_scaling"], "hull_center": p["hull_center"]}
    if code == "M09":
        run = _run_at(runs, 60.0, "bfl")
        return {"expected_blocks": run["parameters"]["expected_stationarity_blocks"], "actual_blocks": len(run["samples"]) // run["parameters"]["stationarity_block_samples"]}
    if code == "M10":
        p = _run_at(runs, 60.0, "bfl")["parameters"]
        return {"stored_flowthroughs": p["sample_flowthroughs"], "computed_flowthroughs": p["sample_steps"] / p["flow_through_steps"]}
    if code == "M11":
        g = _run_at(runs, 60.0, "bfl")["geometry"]
        computed = abs(g["voxel_prismatic_coefficient"] - g["analytic_prismatic_coefficient"]) / g["analytic_prismatic_coefficient"] * 100.0
        return {"stored_difference_pct": g["voxel_cb_relative_difference_pct"], "computed_difference_pct": computed}
    if code == "M12":
        return {"block_count": _run_at(runs, 90.0, "bfl")["stationarity"]["block_count"]}
    return {}


def _legal_controls(gate: types.ModuleType, snapshot: dict, normalized: list[dict]) -> list[dict]:
    canonical = [copy.deepcopy(item["data"]) for item in snapshot["runs"]]
    controls = [("C01", "canonical numeric control", canonical, False)]
    controls.append(("C02", "identity-normalized canonical full control", copy.deepcopy(normalized), True))

    reversed_runs = copy.deepcopy(normalized)
    reversed_runs.reverse()
    controls.append(("C03", "reversed run order", reversed_runs, True))

    metadata = copy.deepcopy(normalized)
    for run in metadata:
        run["audit_note"] = "harmless metadata"
    controls.append(("C04", "harmless top-level metadata", metadata, True))

    timestamps = copy.deepcopy(normalized)
    for run in timestamps:
        run["created_utc"] = "2026-12-30T00:00:00+00:00"
    controls.append(("C05", "timestamp metadata changed", timestamps, True))

    wall = copy.deepcopy(normalized)
    for run in wall:
        run["performance"]["wall_seconds"] += 1.0
    controls.append(("C06", "wall-time metadata changed", wall, True))

    smoke = copy.deepcopy(normalized)
    extra = copy.deepcopy(smoke[0])
    extra["run_id"] = "harmless_smoke"
    extra["parameters"]["smoke_steps"] = 12
    smoke.append(extra)
    controls.append(("C07", "extra smoke run ignored", smoke, True))

    rows = []
    for code, description, runs, require_identity in controls:
        result = _x209_evaluate(gate, runs, snapshot, require_pair_identity=require_identity)
        rows.append({"id": code, "description": description, "require_pair_identity": require_identity, **result})
    return rows


def run_audit() -> dict:
    gate, snapshot, identity = _load_target()
    canonical = [copy.deepcopy(item["data"]) for item in snapshot["runs"]]
    normalized = _identity_normalized_runs(snapshot)
    canonical_numeric = _x209_evaluate(gate, canonical, snapshot, require_pair_identity=False)
    normalized_full = _x209_evaluate(gate, normalized, snapshot, require_pair_identity=True)
    archive = _archive_recompute(canonical)
    archive_max_rel = max(row["max_relative_difference"] for row in archive)

    mutations = []
    for code, description, mutate in _mutation_catalog():
        runs = copy.deepcopy(normalized)
        mutate(runs)
        result = _x209_evaluate(gate, runs, snapshot, require_pair_identity=True)
        mutations.append({
            "id": code, "description": description, "probe": _probe_mutation(code, runs), **result,
        })

    controls = _legal_controls(gate, snapshot, normalized)
    x206_false_accepts = sum(item["x206_accepted"] for item in mutations)
    x209_false_accepts = sum(item["x209_accepted"] for item in mutations)
    legal_accepts = sum(item["x209_accepted"] for item in controls)
    m01 = next(item for item in mutations if item["id"] == "M01")
    m02 = next(item for item in mutations if item["id"] == "M02")
    findings = [
        {
            "id": "X209-F1", "severity": "HIGH", "likelihood": "confirmed",
            "evidence": f"M01 is accepted by X206 although the raw ramp recomputes half drift={m01['probe']['half_mean_drift_pct']:.9g}%, trend={m01['probe']['linear_trend_pct']:.9g}%, CI95={m01['probe']['confidence95_half_width_pct']:.9g}% and stationary={m01['probe']['stationary']}.",
            "remediation": "Recompute block means, half drift, trend, standard error, and Student-t interval from raw samples; bind every stationarity summary field to that recomputation.",
            "scope": "X206 strict stationarity gate",
        },
        {
            "id": "X209-F2", "severity": "HIGH", "likelihood": "confirmed",
            "evidence": f"M02 is accepted by X206 with max row-level |Ct-Fx/denominator|={m02['probe']['max_abs_row_residual']:.9g}; only the two sample means are checked.",
            "remediation": "Check Ct = Fx / normalization_denominator for every sample row in addition to the mean identities.",
            "scope": "X206 strict force gate",
        },
        {
            "id": "X209-F3", "severity": "HIGH", "likelihood": "confirmed",
            "evidence": "M03 is accepted by X206 after C_T_sample_std is set to zero while the raw sample standard deviation is nonzero.",
            "remediation": "Recompute C_T_sample_std with ddof=1 from raw Ct samples and require agreement.",
            "scope": "X206 strict force gate",
        },
        {
            "id": "X209-F4", "severity": "HIGH", "likelihood": "confirmed",
            "evidence": "M04, M05, and M07 are accepted by X206 although cells_total, nx, and domain_lengths_lat are mutually inconsistent.",
            "remediation": "Require positive integer grid dimensions, cells_total=nx*ny*nz, and domain_lengths_lat=[nx,ny,nz].",
            "scope": "X206 strict configuration gate",
        },
        {
            "id": "X209-F5", "severity": "MEDIUM", "likelihood": "confirmed",
            "evidence": "M08-M11 are accepted by X206 although half-domain semantics, expected block count, sample flow-through summary, and voxel-Cb difference summary contradict their source fields.",
            "remediation": "Recompute flow-through ratios, block counts, Cb relative differences, and half-domain scaling/center identities from primitive fields.",
            "scope": "X206 strict configuration/geometry gate",
        },
        {
            "id": "X209-F6", "severity": "INFO", "likelihood": "confirmed",
            "evidence": "M12 is rejected by both gates, so the X206 gate is not universally fail-open.",
            "remediation": "Retain the existing block-count lower bound while adding the missing raw-data bindings.",
            "scope": "X206 strict stationarity gate",
        },
    ]
    summary = {
        "mutation_total": len(mutations),
        "x206_false_accepts": x206_false_accepts,
        "x209_false_accepts": x209_false_accepts,
        "legal_control_total": len(controls),
        "x209_legal_control_accepts": legal_accepts,
        "archive_rows": len(archive),
        "archive_max_relative_difference": archive_max_rel,
        "canonical_numeric_accepted": canonical_numeric["x209_accepted"],
        "identity_normalized_full_accepted": normalized_full["x209_accepted"],
    }
    return {
        "schema": "suboff-x209-x206-gate-audit/v1",
        "generated_utc": _utc_now(),
        "target": identity,
        "canonical_numeric_control": canonical_numeric,
        "identity_normalized_control": {
            "description": "Synthetic in-memory gate control only: L60 stair backend aligned to BFL and L120 stair source_commit aligned to BFL; archived evidence is not modified.",
            **normalized_full,
        },
        "archive_recompute": archive,
        "mutations": mutations,
        "legal_controls": controls,
        "findings": findings,
        "summary": summary,
        "resource_usage": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "independence_limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "The identity-normalized control isolates gate behavior and is not a physical evidence repair.",
            "No solver steps, field replay, remote jobs, high-Re pair, or experimental reference were used.",
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical solver replay",
            "field/grid-convergence replay",
            "high-Re stair/BFL pair",
            "experimental C_T accuracy and engineering acceptance",
        ],
        "disposition": "REQUEST_CHANGES to X206 before H5-r2 output is reused in SP1; X209 companion gate is pending independent review",
    }


def _markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# X209 adversarial audit of the X206 H5-r2 strict gate", "",
        f"Generated: {result['generated_utc']}", "",
        "**Status: pending independent review. No engineering-acceptance claim.**", "",
        "## 1. Scope and method", "",
        f"Frozen X206 commit: `{result['target']['target_commit']}`.",
        f"Gate SHA256: `{result['target']['target_gate_sha256']}`; snapshot SHA256: `{result['target']['target_snapshot_sha256']}`.",
        "The audit executes the frozen X206 gate on six archived Re=1e3 stair/BFL artifacts, recomputes stationarity from raw samples, and applies 12 predeclared single-concept mutations plus seven legal controls. A synthetic in-memory identity-normalized control isolates the two already-known X206 baseline pair defects; it is not a repair of archived evidence.", "",
        "## 2. Canonical and archive replay", "",
        f"Canonical numeric control accepted by X209: `{s['canonical_numeric_accepted']}`.",
        f"Identity-normalized full control accepted by X209: `{s['identity_normalized_full_accepted']}`.",
        f"Raw-sample stationarity recomputation: `{s['archive_rows']}/6` rows; maximum relative difference `{s['archive_max_relative_difference']:.3e}`.", "",
        "| Run | L | Wall | Samples | Blocks | Max relative difference | Recomputed stationary |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ]
    for row in result["archive_recompute"]:
        lines.append(f"| {row['run_id']} | {row['L']:g} | {row['wall_treatment']} | {row['sample_count']} | {row['block_count']} | {row['max_relative_difference']:.3e} | {row['recomputed']['stationary']} |")
    lines.extend(["", "## 3. Mutation matrix", "", "| ID | Single-concept mutation | X206 accepted | X209 accepted | X209 additional reasons | Probe |", "|---|---|:---:|:---:|---|---|"])
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        lines.append(f"| {item['id']} | {item['description']} | {item['x206_accepted']} | {item['x209_accepted']} | {', '.join(item['x209_additional_reasons']) or '—'} | `{probe}` |")
    lines.extend(["", "## 4. Legal controls", "", "| ID | Control | Pair identity required | X206 accepted | X209 accepted |", "|---|---|:---:|:---:|:---:|"])
    for item in result["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['require_pair_identity']} | {item['x206_accepted']} | {item['x209_accepted']} |")
    lines.extend(["", "## 5. Findings", ""])
    for finding in result["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}")
    lines.extend([
        "", "## 6. Verification and limits", "",
        f"X206 false accepts: `{s['x206_false_accepts']}/{s['mutation_total']}`; X209 false accepts: `{s['x209_false_accepts']}/{s['mutation_total']}`; X209 legal controls accepted: `{s['x209_legal_control_accepts']}/{s['legal_control_total']}`.",
        f"Disposition: **{result['disposition']}**.",
        "No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.", "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=pathlib.Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--check", action="store_true", help="verify predeclared acceptance criteria without writing outputs")
    args = parser.parse_args()
    result = run_audit()
    s = result["summary"]
    ok = (
        result["target"]["target_gate_hash_ok"]
        and result["target"]["target_snapshot_hash_ok"]
        and s["canonical_numeric_accepted"]
        and s["identity_normalized_full_accepted"]
        and s["archive_rows"] == 6
        and s["archive_max_relative_difference"] <= 1.0e-10
        and s["x206_false_accepts"] >= 10
        and s["x209_false_accepts"] == 0
        and s["x209_legal_control_accepts"] >= 6
    )
    if not args.check:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")
        args.out_md.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({"ok": ok, "summary": s, "out_json": str(args.out_json), "out_md": str(args.out_md)}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
