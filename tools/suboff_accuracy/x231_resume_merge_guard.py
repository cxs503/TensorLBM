#!/usr/bin/env python3
"""X231: fail-closed identity and summary gate for SUBOFF resume merges.

The production driver historically prepended an existing force series without
checking run identity or step continuity.  This module provides an executable
merge gate and a self-contained audit of that path.  It does not modify the
production driver; the companion report contains the minimal integration diff.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tensorlbm.force_convergence import assess_force_stationarity

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x231-resume-merge-guard/v1"

META_IDENTITY_KEYS = (
    "run_id",
    "anchor",
    "grid",
    "hull_configuration",
    "hull_type",
    "mesh_source",
    "anchor_speed_kn",
    "anchor_speed_mps",
    "anchor_RT_N",
    "anchor_source_citation",
    "ct_reference",
    "ct_reference_source",
    "ct_reference_formula",
    "ct_reference_registry",
    "re_anchor",
    "re_anchor_formula",
    "L_max_m",
    "nu_m2_s",
    "rho_kg_m3",
    "wsa_m2",
    "resolved_reynolds",
    "grid_shape",
    "hull_length_lu",
    "window_start_steps",
    "device",
)

CONFIG_IDENTITY_KEYS = (
    "hull_type",
    "mesh_source",
    "shape_zyx",
    "hull_length",
    "reynolds",
    "resolved_reynolds",
    "lattice_speed",
    "wall_nu",
    "collision_nu",
    "tau",
    "ramp_steps",
    "wall_law",
    "wall_mode",
    "smagorinsky_cs",
    "positivity_limiter",
    "y_plus_bounds",
    "sponge_width",
    "sponge_strength",
    "cv_margin",
    "stress_exchange_distance",
    "guo_forcing",
    "guo_direction_chunk_size",
    "low_memory_macroscopic",
    "solid_handling",
    "collision_kernel",
    "device",
    "reference_area_convention",
    "reference_source",
)

SERIES_NUMERIC_KEYS = (
    "ct_fric",
    "ct_wall_total",
    "ct_cv",
    "ct_cv_import",
    "ct_cv_change",
)

SUMMARY_KEYS = (
    "Ct_fric",
    "Ct_cv",
    "Ct_wall_total",
    "ct_reference",
    "reference_error_pct",
    "observer_difference_pct",
    "drag_stationarity",
    "finite",
    "diverged_at_step",
    "steps_completed",
)

SOURCE_FILES = (
    "benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
    "src/tensorlbm/suboff_wallmodel_les_runner.py",
    "tools/suboff_accuracy/x231_resume_merge_guard.py",
)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _strict_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return math.isfinite(left) and left == right
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    return left == right


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _strict_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_series(series: Any, expected_first_step: int) -> list[dict[str, Any]]:
    """Return strictly typed, contiguous force samples."""
    if not isinstance(series, list) or not series:
        raise ValueError("ct_time_series must be a non-empty list")
    rows: list[dict[str, Any]] = []
    expected_keys = {"step", *SERIES_NUMERIC_KEYS}
    for index, raw in enumerate(series):
        row = _mapping(raw, f"ct_time_series[{index}]")
        if set(row) != expected_keys:
            raise ValueError(
                f"ct_time_series[{index}] keys must be {sorted(expected_keys)}"
            )
        step = _strict_int(row["step"], f"ct_time_series[{index}].step")
        expected = expected_first_step + index
        if step != expected:
            raise ValueError(
                f"force steps must be contiguous: row {index} has {step}, expected {expected}"
            )
        clean: dict[str, Any] = {"step": step}
        for key in SERIES_NUMERIC_KEYS:
            clean[key] = _strict_float(row[key], f"ct_time_series[{index}].{key}")
        rows.append(clean)
    return rows


def _identity_errors(
    previous: dict[str, Any],
    meta: dict[str, Any],
    config: dict[str, Any],
    current_schema: Any = None,
    current_wall_scheme: Any = None,
    current_result: dict[str, Any] | None = None,
) -> list[str]:
    errors: list[str] = []
    previous_meta = _mapping(previous.get("benchmark_meta"), "previous.benchmark_meta")
    previous_config = _mapping(previous.get("configuration"), "previous.configuration")
    previous_result = _mapping(previous.get("result"), "previous.result")
    for key in META_IDENTITY_KEYS:
        if key not in previous_meta or key not in meta:
            errors.append(f"benchmark_meta.{key} is missing")
        elif not _strict_equal(previous_meta[key], meta[key]):
            errors.append(f"benchmark_meta.{key} does not match previous run")
    for key in CONFIG_IDENTITY_KEYS:
        if key not in previous_config or key not in config:
            errors.append(f"configuration.{key} is missing")
        elif not _strict_equal(previous_config[key], config[key]):
            errors.append(f"configuration.{key} does not match previous run")
    for key, current_value in (
        ("schema", current_schema),
        ("wall_traction_source_scheme", current_wall_scheme),
    ):
        if key not in previous:
            errors.append(f"{key} is missing")
        elif current_value is not None and not _strict_equal(previous[key], current_value):
            errors.append(f"{key} does not match current run")
    if "reference_area" not in previous_result:
        errors.append("result.reference_area is missing")
    if "ct_reference" not in previous_result or "ct_reference" not in previous_meta:
        errors.append("result.ct_reference or benchmark_meta.ct_reference is missing")
    elif not _strict_equal(previous_result["ct_reference"], previous_meta["ct_reference"]):
        errors.append("previous result.ct_reference disagrees with benchmark_meta.ct_reference")
    if current_result is not None:
        for key in ("reference_area", "ct_reference"):
            if key not in current_result:
                errors.append(f"current result.{key} is missing")
            elif key in previous_result and not _strict_equal(previous_result[key], current_result[key]):
                errors.append(f"result.{key} does not match previous run")
    return errors


def validate_resume_identity(
    previous: dict[str, Any],
    current_meta: dict[str, Any],
    current_config: dict[str, Any],
    current_schema: Any = None,
    current_wall_scheme: Any = None,
    current_result: dict[str, Any] | None = None,
) -> None:
    """Reject a previous artifact that belongs to another run or physics setup."""
    previous = _mapping(previous, "previous")
    meta = _mapping(current_meta, "current_meta")
    config = _mapping(current_config, "current_config")
    errors = _identity_errors(
        previous, meta, config, current_schema, current_wall_scheme, current_result
    )
    if errors:
        raise ValueError("resume identity mismatch: " + "; ".join(errors))


def _summary_from_rows(
    rows: list[dict[str, Any]], ct_reference: float, diverged_at_step: Any
) -> dict[str, Any]:
    if diverged_at_step is not None:
        raise ValueError("cannot merge a diverged force history")
    means = {
        key: math.fsum(float(row[key]) for row in rows) / len(rows)
        for key in ("ct_fric", "ct_cv", "ct_wall_total")
    }
    cv_mean = means["ct_cv"]
    wall_mean = means["ct_wall_total"]
    stationarity = assess_force_stationarity(
        [row["ct_cv"] for row in rows], block_size=max(1, len(rows) // 8)
    ).to_dict()
    reference = _strict_float(ct_reference, "result.ct_reference")
    if reference < 0.0:
        raise ValueError("result.ct_reference must be non-negative")
    return {
        "Ct_fric": means["ct_fric"],
        "Ct_cv": cv_mean,
        "Ct_wall_total": wall_mean,
        "ct_reference": reference,
        "reference_error_pct": (
            abs(cv_mean - reference) / reference * 100.0 if reference > 0.0 else None
        ),
        "observer_difference_pct": (
            abs(cv_mean - wall_mean) / max(abs(cv_mean), 1.0e-30) * 100.0
        ),
        "drag_stationarity": stationarity,
        "finite": True,
        "diverged_at_step": None,
        "steps_completed": rows[-1]["step"],
    }


def recompute_merged_summary(artifact: dict[str, Any]) -> dict[str, Any]:
    """Recompute every force-derived summary after a series merge."""
    artifact = copy.deepcopy(_mapping(artifact, "artifact"))
    rows = validate_series(artifact.get("ct_time_series"), 1)
    result = _mapping(artifact.get("result"), "artifact.result")
    config = _mapping(artifact.get("configuration"), "artifact.configuration")
    meta = _mapping(artifact.get("benchmark_meta"), "artifact.benchmark_meta")
    summary = _summary_from_rows(rows, result.get("ct_reference"), result.get("diverged_at_step"))
    result.update(summary)
    config["steps"] = rows[-1]["step"]
    meta["steps"] = rows[-1]["step"]
    meta["n_series_samples"] = len(rows)
    return artifact


def merge_resume_artifacts(
    previous: dict[str, Any],
    current: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Merge a real continuation, or accept a runner that already carries it.

    Returns ``(merged_artifact, mode)``.  The result summary is always
    recomputed from the complete merged series.  Identity, prefix, ordering,
    and gap checks fail closed.
    """
    previous = _mapping(previous, "previous")
    current = _mapping(current, "current")
    meta = copy.deepcopy(
        current_meta if current_meta is not None else current.get("benchmark_meta")
    )
    config = copy.deepcopy(
        current_config if current_config is not None else current.get("configuration")
    )
    meta = _mapping(meta, "current_meta")
    config = _mapping(config, "current_config")
    validate_resume_identity(
        previous,
        meta,
        config,
        current.get("schema"),
        current.get("wall_traction_source_scheme"),
        _mapping(current.get("result"), "current.result"),
    )

    previous_rows = validate_series(previous.get("ct_time_series"), 1)
    raw_current = current.get("ct_time_series")
    if not isinstance(raw_current, list) or not raw_current:
        raise ValueError("current ct_time_series must be a non-empty list")
    first_step = _strict_int(
        _mapping(raw_current[0], "current ct_time_series[0]").get("step"),
        "current first step",
    )
    current_rows = validate_series(raw_current, first_step)
    previous_last = previous_rows[-1]["step"]

    if first_step == 1:
        if len(current_rows) <= len(previous_rows):
            raise ValueError("current series is a fresh rerun, not a continuation")
        if not _strict_equal(current_rows[: len(previous_rows)], previous_rows):
            raise ValueError("runner-carried prefix does not match previous artifact")
        merged_rows = current_rows
        mode = "runner_carried_prefix"
    elif first_step == previous_last + 1:
        merged_rows = previous_rows + current_rows
        mode = "append_new_chunk"
    else:
        raise ValueError(
            f"current first step {first_step} must follow previous last step {previous_last}"
        )

    merged = copy.deepcopy(current)
    merged["ct_time_series"] = merged_rows
    merged["benchmark_meta"] = meta
    merged["configuration"] = config
    return recompute_merged_summary(merged), mode


def validate_merged_artifact(
    previous: dict[str, Any],
    current: dict[str, Any],
    merged: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> list[str]:
    """Return all inconsistencies between a claimed merge and a fresh safe merge."""
    try:
        expected, mode = merge_resume_artifacts(
            previous, current, current_meta, current_config
        )
    except ValueError as exc:
        return [str(exc)]
    merged = _mapping(merged, "merged")
    errors: list[str] = []
    meta = _mapping(merged.get("benchmark_meta"), "merged.benchmark_meta")
    config = _mapping(merged.get("configuration"), "merged.configuration")
    result = _mapping(merged.get("result"), "merged.result")
    expected_meta = expected["benchmark_meta"]
    expected_config = expected["configuration"]
    expected_result = expected["result"]
    for key in (*META_IDENTITY_KEYS, "steps", "n_series_samples"):
        if key not in meta or key not in expected_meta:
            errors.append(f"merged.benchmark_meta.{key} is missing")
        elif not _strict_equal(meta[key], expected_meta[key]):
            errors.append(f"merged.benchmark_meta.{key} is inconsistent")
    for key in (*CONFIG_IDENTITY_KEYS, "steps"):
        if key not in config or key not in expected_config:
            errors.append(f"merged.configuration.{key} is missing")
        elif not _strict_equal(config[key], expected_config[key]):
            errors.append(f"merged.configuration.{key} is inconsistent")
    for key in SUMMARY_KEYS:
        if key not in result or key not in expected_result:
            errors.append(f"merged.result.{key} is missing")
        elif not _strict_equal(result[key], expected_result[key]):
            errors.append(f"merged.result.{key} is inconsistent")
    if not _strict_equal(merged.get("ct_time_series"), expected["ct_time_series"]):
        errors.append("merged.ct_time_series is inconsistent")
    for key in ("schema", "wall_traction_source_scheme"):
        if not _strict_equal(merged.get(key), expected.get(key)):
            errors.append(f"merged.{key} is inconsistent")
    if errors:
        errors.append(f"merge_mode={mode}")
    return errors


def legacy_merge(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the old unconditional prepend without any validation."""
    merged = copy.deepcopy(current)
    previous_rows = previous.get("ct_time_series")
    current_rows = current.get("ct_time_series")
    if not isinstance(previous_rows, list) or not isinstance(current_rows, list):
        raise ValueError("legacy merge requires two series lists")
    merged["ct_time_series"] = copy.deepcopy(previous_rows) + copy.deepcopy(current_rows)
    meta = _mapping(merged.get("benchmark_meta"), "current.benchmark_meta")
    meta["n_series_samples"] = len(merged["ct_time_series"])
    return merged


def legacy_violations(previous: dict[str, Any], merged: dict[str, Any]) -> list[str]:
    """Invariant violations that the old driver would silently store."""
    violations: list[str] = []
    try:
        validate_resume_identity(
            previous,
            _mapping(merged.get("benchmark_meta"), "merged.benchmark_meta"),
            _mapping(merged.get("configuration"), "merged.configuration"),
            merged.get("schema"),
            merged.get("wall_traction_source_scheme"),
            _mapping(merged.get("result"), "merged.result"),
        )
    except ValueError as exc:
        violations.append(str(exc))
    series = merged.get("ct_time_series")
    try:
        rows = validate_series(series, 1)
    except ValueError as exc:
        violations.append(str(exc))
        rows = []
    result = _mapping(merged.get("result"), "merged.result")
    if rows:
        mean = math.fsum(row["ct_cv"] for row in rows) / len(rows)
        stored = _strict_float(result.get("Ct_cv"), "result.Ct_cv")
        if not math.isclose(stored, mean, rel_tol=1.0e-12, abs_tol=0.0):
            violations.append("stored Ct_cv is not the merged-series mean")
        if result.get("steps_completed") != rows[-1]["step"]:
            violations.append("steps_completed is not the merged-series last step")
        stationarity = result.get("drag_stationarity")
        if not isinstance(stationarity, dict) or stationarity.get("sample_count") != len(rows):
            violations.append("stationarity sample_count is not the merged-series length")
    return violations


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _sanitize_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Keep only deterministic physics/evidence fields; drop host and paths."""
    artifact = copy.deepcopy(_mapping(artifact, "artifact"))
    meta = _mapping(artifact.get("benchmark_meta"), "artifact.benchmark_meta")
    config = _mapping(artifact.get("configuration"), "artifact.configuration")
    result = _mapping(artifact.get("result"), "artifact.result")
    clean_meta = {key: copy.deepcopy(meta[key]) for key in META_IDENTITY_KEYS if key in meta}
    for key in ("steps", "n_series_samples", "chunks"):
        if key in meta:
            clean_meta[key] = copy.deepcopy(meta[key])
    clean_config = {key: copy.deepcopy(config[key]) for key in CONFIG_IDENTITY_KEYS if key in config}
    for key in ("steps", "warmup_steps", "resumed_from_step"):
        if key in config:
            clean_config[key] = copy.deepcopy(config[key])
    clean_result = {key: copy.deepcopy(result[key]) for key in SUMMARY_KEYS if key in result}
    if "reference_area" in result:
        clean_result["reference_area"] = copy.deepcopy(result["reference_area"])
    return {
        "schema": artifact.get("schema"),
        "wall_traction_source_scheme": artifact.get("wall_traction_source_scheme"),
        "benchmark_meta": clean_meta,
        "configuration": clean_config,
        "result": clean_result,
        "ct_time_series": copy.deepcopy(artifact.get("ct_time_series")),
    }


def derive_raw_current(production: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the runner output that existed before the driver prepend."""
    production = _mapping(production, "production")
    result = _mapping(production.get("result"), "production.result")
    config = _mapping(production.get("configuration"), "production.configuration")
    series = production.get("ct_time_series")
    if not isinstance(series, list):
        raise ValueError("production ct_time_series must be a list")
    completed = _strict_int(result.get("steps_completed"), "result.steps_completed")
    resumed = _strict_int(config.get("resumed_from_step"), "configuration.resumed_from_step")
    n_new = completed - resumed
    if n_new <= 0 or n_new > len(series):
        raise ValueError("cannot derive raw current sample count")
    raw = copy.deepcopy(production)
    raw["ct_time_series"] = copy.deepcopy(series[-n_new:])
    meta = _mapping(raw.get("benchmark_meta"), "production.benchmark_meta")
    meta["n_series_samples"] = n_new
    return raw


def _observation(artifact: dict[str, Any]) -> dict[str, Any]:
    raw_series = artifact.get("ct_time_series")
    if not isinstance(raw_series, list) or not raw_series:
        raise ValueError("observation requires a non-empty force series")
    series: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_series):
        row = _mapping(raw, f"ct_time_series[{index}]")
        clean: dict[str, Any] = {
            "step": _strict_int(row.get("step"), f"ct_time_series[{index}].step")
        }
        for key in SERIES_NUMERIC_KEYS:
            clean[key] = _strict_float(row.get(key), f"ct_time_series[{index}].{key}")
        series.append(clean)
    result = _mapping(artifact.get("result"), "artifact.result")
    meta = _mapping(artifact.get("benchmark_meta"), "artifact.benchmark_meta")
    return {
        "run_id": meta.get("run_id"),
        "anchor": meta.get("anchor"),
        "grid": meta.get("grid"),
        "n_samples": len(series),
        "steps": [row["step"] for row in series],
        "stored_Ct_cv": result.get("Ct_cv"),
        "series_mean_Ct_cv": math.fsum(row["ct_cv"] for row in series) / len(series),
        "stored_reference_error_pct": result.get("reference_error_pct"),
        "stationarity_sample_count": (
            result.get("drag_stationarity", {}).get("sample_count")
            if isinstance(result.get("drag_stationarity"), dict)
            else None
        ),
    }


def _mutation_cases(
    previous: dict[str, Any], raw_current: dict[str, Any], cross: dict[str, Any]
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, mutate) -> None:
        p = copy.deepcopy(previous)
        c = copy.deepcopy(raw_current)
        mutate(p, c)
        cases.append({"name": name, "previous": p, "current": c})

    add("wrong_run_id", lambda p, c: c["benchmark_meta"].__setitem__("run_id", "S0-A9"))
    add("wrong_anchor", lambda p, c: c["benchmark_meta"].__setitem__("anchor", "A5"))
    add("wrong_grid", lambda p, c: c["benchmark_meta"].__setitem__("grid", "G9"))
    add(
        "wrong_shape",
        lambda p, c: (
            c["configuration"].__setitem__("shape_zyx", [1, 1, 1]),
            c["benchmark_meta"].__setitem__("grid_shape", [1, 1, 1]),
        ),
    )
    add("wrong_hull_type", lambda p, c: c["configuration"].__setitem__("hull_type", "FULL"))
    add("wrong_mesh_source", lambda p, c: c["configuration"].__setitem__("mesh_source", "gradient"))
    add(
        "wrong_reference",
        lambda p, c: (
            c["result"].__setitem__("ct_reference", 0.003667),
            c["benchmark_meta"].__setitem__("ct_reference", 0.003667),
        ),
    )
    add(
        "wrong_reynolds",
        lambda p, c: (
            c["configuration"].__setitem__("reynolds", c["configuration"]["reynolds"] * 2.0),
            c["benchmark_meta"].__setitem__("re_anchor", c["benchmark_meta"]["re_anchor"] * 2.0),
        ),
    )
    add(
        "duplicate_prefix",
        lambda p, c: c.__setitem__(
            "ct_time_series",
            copy.deepcopy(p["ct_time_series"])
            + copy.deepcopy(p["ct_time_series"])
            + copy.deepcopy(c["ct_time_series"]),
        ),
    )
    add(
        "nonmonotonic_steps",
        lambda p, c: c["ct_time_series"].reverse(),
    )
    add(
        "step_gap",
        lambda p, c: [row.__setitem__("step", row["step"] + 2) for row in c["ct_time_series"]],
    )
    cases.append(
        {
            "name": "cross_anchor_series",
            "previous": copy.deepcopy(cross["previous"]),
            "current": copy.deepcopy(cross["raw_current"]),
        }
    )
    return cases


def _control_cases(
    previous: dict[str, Any], raw_current: dict[str, Any], production: dict[str, Any]
) -> list[dict[str, Any]]:
    one_previous = copy.deepcopy(previous)
    one_previous["ct_time_series"] = copy.deepcopy(previous["ct_time_series"][:1])
    three_current = copy.deepcopy(production)
    three_current["ct_time_series"] = copy.deepcopy(production["ct_time_series"][1:])
    extra = copy.deepcopy(raw_current)
    extra["benchmark_meta"]["audit_note"] = "non-physics metadata"
    return [
        {"name": "same_identity_append", "previous": previous, "current": raw_current},
        {"name": "runner_carried_prefix", "previous": previous, "current": production},
        {"name": "copied_previous_identity", "previous": copy.deepcopy(previous), "current": raw_current},
        {
            "name": "reordered_json_keys",
            "previous": _reverse_mapping_order(previous),
            "current": _reverse_mapping_order(raw_current),
        },
        {"name": "extra_non_physics_metadata", "previous": previous, "current": extra},
        {"name": "one_then_three_chunks", "previous": one_previous, "current": three_current},
    ]


def build_evidence(inputs: dict[str, Any]) -> dict[str, Any]:
    same = _mapping(inputs.get("same_resume"), "inputs.same_resume")
    cross = _mapping(inputs.get("cross_anchor"), "inputs.cross_anchor")
    previous = _mapping(same.get("previous"), "same_resume.previous")
    raw_current = _mapping(same.get("raw_current"), "same_resume.raw_current")
    production = _mapping(same.get("production"), "same_resume.production")

    safe_same, same_mode = merge_resume_artifacts(previous, raw_current)
    same_observation = _observation(production)
    expected_error = safe_same["result"]["reference_error_pct"]
    same_observation["expected_reference_error_pct_after_merge"] = expected_error
    same_observation["stored_Ct_cv_rel_diff_pct"] = (
        (same_observation["stored_Ct_cv"] - same_observation["series_mean_Ct_cv"])
        / same_observation["series_mean_Ct_cv"]
        * 100.0
    )

    cross_previous = _mapping(cross.get("previous"), "cross_anchor.previous")
    cross_raw = _mapping(cross.get("raw_current"), "cross_anchor.raw_current")
    cross_production = _mapping(cross.get("production"), "cross_anchor.production")
    cross_observation = _observation(cross_production)
    cross_observation["previous_run_id"] = cross_previous["benchmark_meta"]["run_id"]
    cross_observation["previous_anchor"] = cross_previous["benchmark_meta"]["anchor"]
    cross_observation["current_run_id"] = cross_raw["benchmark_meta"]["run_id"]
    cross_observation["current_anchor"] = cross_raw["benchmark_meta"]["anchor"]
    cross_observation["identity_mixed"] = (
        cross_observation["previous_run_id"] != cross_observation["current_run_id"]
        or cross_observation["previous_anchor"] != cross_observation["current_anchor"]
    )
    try:
        merge_resume_artifacts(cross_previous, cross_raw)
        cross_strict_error = None
    except ValueError as exc:
        cross_strict_error = str(exc)

    mutations = []
    for case in _mutation_cases(previous, raw_current, cross):
        legacy = legacy_merge(case["previous"], case["current"])
        violations = legacy_violations(case["previous"], legacy)
        try:
            merge_resume_artifacts(case["previous"], case["current"])
            strict_error = None
        except ValueError as exc:
            strict_error = str(exc)
        mutations.append(
            {
                "name": case["name"],
                "legacy_accepted": True,
                "legacy_violation_count": len(violations),
                "legacy_violations": violations,
                "strict_rejected": strict_error is not None,
                "strict_error": strict_error,
            }
        )

    controls = []
    for case in _control_cases(previous, raw_current, production):
        try:
            merged, mode = merge_resume_artifacts(case["previous"], case["current"])
            errors = validate_merged_artifact(case["previous"], case["current"], merged)
            controls.append(
                {
                    "name": case["name"],
                    "strict_accepted": not errors,
                    "mode": mode,
                    "n_samples": len(merged["ct_time_series"]),
                    "errors": errors,
                }
            )
        except ValueError as exc:
            controls.append(
                {
                    "name": case["name"],
                    "strict_accepted": False,
                    "mode": None,
                    "n_samples": None,
                    "errors": [str(exc)],
                }
            )

    source_hashes = {
        rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest() for rel in SOURCE_FILES
    }
    return {
        "schema": SCHEMA,
        "inputs": copy.deepcopy(inputs),
        "source_sha256": source_hashes,
        "same_resume": {
            "production_observation": same_observation,
            "safe_merge": {
                "mode": same_mode,
                "n_samples": len(safe_same["ct_time_series"]),
                "steps": [row["step"] for row in safe_same["ct_time_series"]],
                "Ct_cv": safe_same["result"]["Ct_cv"],
                "reference_error_pct": safe_same["result"]["reference_error_pct"],
                "stationarity_sample_count": safe_same["result"]["drag_stationarity"]["sample_count"],
            },
        },
        "cross_anchor": {
            "production_observation": cross_observation,
            "strict_error": cross_strict_error,
        },
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "legacy_false_accepts": sum(row["legacy_accepted"] for row in mutations),
            "strict_mutation_rejections": sum(row["strict_rejected"] for row in mutations),
            "legal_control_total": len(controls),
            "strict_legal_control_accepts": sum(row["strict_accepted"] for row in controls),
            "same_resume_sample_count": same_observation["n_samples"],
            "same_resume_stored_Ct_cv_rel_diff_pct": same_observation["stored_Ct_cv_rel_diff_pct"],
            "cross_anchor_sample_count": cross_observation["n_samples"],
            "cross_anchor_identity_mixed": cross_observation["identity_mixed"],
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limits": [
            "Micro-scale production-path reproduction only; no physical C_T accuracy claim.",
            "Four samples are insufficient for physical stationarity; the audit checks evidence consistency only.",
            "The production driver is not modified by this module; integration remains a reviewable proposal.",
            "Same executor performed implementation and tests; independent review is pending.",
        ],
    }


def build_from_paths(
    same_previous: Path,
    same_production: Path,
    cross_previous: Path,
    cross_production: Path,
) -> dict[str, Any]:
    def load(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    same_prev = load(same_previous)
    same_prod = load(same_production)
    cross_prev = load(cross_previous)
    cross_prod = load(cross_production)
    inputs = {
        "same_resume": {
            "previous": _sanitize_artifact(same_prev),
            "raw_current": _sanitize_artifact(derive_raw_current(same_prod)),
            "production": _sanitize_artifact(same_prod),
        },
        "cross_anchor": {
            "previous": _sanitize_artifact(cross_prev),
            "raw_current": _sanitize_artifact(derive_raw_current(cross_prod)),
            "production": _sanitize_artifact(cross_prod),
        },
    }
    return build_evidence(inputs)


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    inputs = _mapping(saved.get("inputs"), "evidence.inputs")
    fresh = build_evidence(inputs)
    problems: list[str] = []
    if set(saved) != set(fresh):
        problems.append(
            f"top-level keys differ: missing={sorted(set(fresh) - set(saved))}, "
            f"extra={sorted(set(saved) - set(fresh))}"
        )
    for key in sorted(set(saved) & set(fresh)):
        if not _strict_equal(saved[key], fresh[key]):
            problems.append(f"{key} differs from fresh recomputation")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--same-previous", type=Path)
    parser.add_argument("--same-production", type=Path)
    parser.add_argument("--cross-previous", type=Path)
    parser.add_argument("--cross-production", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        problems = validate_evidence(saved)
        print(json.dumps({"ok": not problems, "problems": problems}, sort_keys=True))
        return 0 if not problems else 1
    required = (
        args.same_previous,
        args.same_production,
        args.cross_previous,
        args.cross_production,
    )
    if any(path is None for path in required):
        parser.error("--build requires all four raw artifact paths")
    evidence = build_from_paths(*required)
    text = json.dumps(evidence, sort_keys=True, indent=2) + "\n"
    if args.build:
        args.build.write_text(text, encoding="utf-8")
        print(json.dumps(evidence["summary"], sort_keys=True))
    else:
        print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
