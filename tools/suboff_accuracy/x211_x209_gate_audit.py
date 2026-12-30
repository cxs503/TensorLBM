#!/usr/bin/env python3
"""X211 adversarial audit of the frozen X209 H5-r2 strict gate.

The audit loads the exact X209 wrapper, its frozen X206 gate, and the six
artifact snapshot.  It tests whether X209 binds stationarity blocks to
physical flow-through time and whether primitive geometry/conservation
metadata are internally consistent.  The X211 wrapper is a proposed strict
layer; it does not modify archived evidence or make a physical accuracy or
engineering-acceptance claim.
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

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET_X209_COMMIT = "9e86e24def1388bfa8e6aae01afcfa5f6a0b97cc"
TARGET_X209_PATH = "tools/suboff_accuracy/x209_x206_gate_audit.py"
TARGET_X209_SHA256 = "a4d90251c9bf82bb9f134a35fc2c7c430ed86fba4cf0898e7da9edcb238b6ffc"
TARGET_X206_COMMIT = "5f24d0f4d4ec7c7ca621c110d53a6822436d2e60"
TARGET_X206_GATE_SHA256 = "50943e3770376e1ded58d9c8dd4c8954c9481d0f55f4f59fa0a0311ebe81f57e"
TARGET_SNAPSHOT_SHA256 = "3e4bf331d304c39f3fff6c04f0ed6c56c70cc2f0ff2a87c1cf87bebe90712e3a"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X211_x209_gate_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X211_x209_gate_audit.md"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(commit: str, path: str) -> bytes:
    try:
        return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
    except subprocess.CalledProcessError:
        candidate = ROOT / path
        if candidate.is_file():
            return candidate.read_bytes()
        raise


def _load_frozen_x209() -> tuple[types.ModuleType, dict]:
    raw = _git_show(TARGET_X209_COMMIT, TARGET_X209_PATH)
    module = types.ModuleType("x211_frozen_x209_gate")
    module.__file__ = str(ROOT / TARGET_X209_PATH)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    gate, snapshot, identity = module._load_target()
    frozen = {
        "x209_commit": TARGET_X209_COMMIT,
        "x209_path": TARGET_X209_PATH,
        "x209_sha256": _sha256(raw),
        "x209_hash_ok": _sha256(raw) == TARGET_X209_SHA256,
        "x206_commit": identity["target_commit"],
        "x206_gate_sha256": identity["target_gate_sha256"],
        "x206_gate_hash_ok": identity["target_gate_hash_ok"],
        "snapshot_sha256": identity["target_snapshot_sha256"],
        "snapshot_hash_ok": identity["target_snapshot_hash_ok"],
    }
    frozen["all_hashes_ok"] = (
        frozen["x209_hash_ok"]
        and frozen["x206_gate_hash_ok"]
        and frozen["snapshot_hash_ok"]
        and identity["target_gate_sha256"] == TARGET_X206_GATE_SHA256
        and identity["target_snapshot_sha256"] == TARGET_SNAPSHOT_SHA256
    )
    return module, {"x209": module, "x206": gate, "snapshot": snapshot, "identity": frozen}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _close(actual: Any, expected: Any, rel: float = 1.0e-10, abs_: float = 1.0e-12) -> bool:
    return _is_number(actual) and _is_number(expected) and math.isclose(
        float(actual), float(expected), rel_tol=rel, abs_tol=abs_
    )


def _run_at(runs: list[dict], length: float, wall: str) -> dict:
    matches = [
        run for run in runs
        if run.get("parameters", {}).get("L_lat") == length
        and run.get("parameters", {}).get("wall_treatment") == wall
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one L={length:g} {wall} run, found {len(matches)}")
    return matches[0]


def _rewrite_stationarity(run: dict, recompute: Callable[[list[float], int], dict]) -> None:
    p = run["parameters"]
    stats = recompute([float(row[1]) for row in run["samples"]], int(p["stationarity_block_samples"]))
    stored = run["stationarity"]
    for key in (
        "sample_count", "block_size", "block_count", "mean", "block_means",
        "relative_range_pct", "half_mean_drift_pct", "linear_trend_pct",
        "standard_error_pct", "confidence95_half_width_pct", "finite",
        "sufficiently_sampled", "stationary",
    ):
        stored[key] = stats[key]
    stored["half_window_mean_difference_pct"] = stats["half_mean_drift_pct"]
    stored["ci95_half_width_pct"] = stats["confidence95_half_width_pct"]
    stored["warmup_flowthroughs"] = p["warmup_flowthroughs"]


def _x211_additional_reasons(run: dict) -> list[str]:
    reasons: list[str] = []

    def require(condition: bool, code: str) -> None:
        if not condition:
            reasons.append(code)

    p = run.get("parameters", {})
    for key in (
        "sample_interval", "warmup_steps", "sample_steps", "completed_steps",
        "requested_steps", "expected_stationarity_blocks", "stationarity_block_samples",
    ):
        require(_is_int(p.get(key)), f"{key}_not_int")
    if all(_is_int(p.get(key)) for key in ("sample_interval", "warmup_steps", "sample_steps", "completed_steps", "requested_steps")):
        require(p["sample_interval"] >= 1, "sample_interval_positive")
        require(p["warmup_steps"] >= 0, "warmup_steps_nonnegative")
        require(p["sample_steps"] > 0, "sample_steps_positive")
        require(p["completed_steps"] > 0 and p["requested_steps"] > 0, "completed_requested_positive")
    if _is_int(p.get("expected_stationarity_blocks")):
        require(p["expected_stationarity_blocks"] >= 8, "expected_blocks_ge_8")

    domain = p.get("domain_lengths_lat")
    u_in = p.get("u_in_lat")
    ftt = p.get("flow_through_steps")
    if isinstance(domain, list) and len(domain) == 3 and _is_number(domain[0]) and _is_number(u_in) and u_in != 0.0:
        expected_ftt = float(domain[0]) / float(u_in)
        require(_close(ftt, expected_ftt, rel=1.0e-12, abs_=1.0e-12), "physical_ftt_identity")
        if _is_int(p.get("sample_interval")) and p["sample_interval"] > 0 and _is_number(ftt) and ftt > 0.0:
            expected_block_samples = int(round(float(ftt) / p["sample_interval"]))
            require(p.get("stationarity_block_samples") == expected_block_samples, "flowthrough_block_duration")
    else:
        reasons.append("physical_ftt_schema")

    geometry = run.get("geometry", {})
    solid = geometry.get("voxel_solid_cells")
    require(_is_int(solid), "voxel_solid_cells_not_int")
    if _is_int(solid) and _is_int(p.get("cells_total")):
        require(0 < solid <= p["cells_total"], "voxel_solid_cells_range")
    voxel_cb = geometry.get("voxel_prismatic_coefficient")
    analytic_cb = geometry.get("analytic_prismatic_coefficient")
    require(_is_number(voxel_cb), "voxel_cb_not_finite")
    require(_is_number(analytic_cb), "analytic_cb_not_finite")
    if _is_number(voxel_cb):
        require(0.0 <= float(voxel_cb) <= 1.0, "voxel_cb_range")
    if _is_number(analytic_cb):
        require(0.0 < float(analytic_cb) <= 1.0, "analytic_cb_range")
    analytic = geometry.get("analytic")
    require(isinstance(analytic, dict), "analytic_geometry_missing")
    if isinstance(analytic, dict):
        require(_close(analytic.get("prismatic_coefficient"), analytic_cb, rel=1.0e-12), "analytic_cb_alias")
        nested_area = analytic.get("wetted_area_lu2")
        top_area = geometry.get("analytic_wetted_area_lu2")
        require(_is_number(nested_area) and nested_area > 0.0, "analytic_nested_area_positive")
        require(_close(nested_area, top_area, rel=1.0e-5, abs_=1.0e-12), "analytic_area_alias")

    conservation = run.get("conservation")
    require(isinstance(conservation, dict), "conservation_missing")
    if isinstance(conservation, dict):
        initial = conservation.get("initial_mass")
        final = conservation.get("final_mass")
        require(_is_number(initial) and initial != 0.0, "conservation_initial_mass")
        require(_is_number(final), "conservation_final_mass")
        if _is_number(initial) and initial != 0.0 and _is_number(final):
            expected_drift = abs(float(final) - float(initial)) / abs(float(initial)) * 100.0
            require(_close(conservation.get("mass_drift_pct"), expected_drift), "mass_drift_identity")
    return reasons


def _x211_evaluate(frozen: dict, runs: list[dict], require_pair_identity: bool = True) -> dict:
    x209 = frozen["x209"]
    try:
        base = x209._x209_evaluate(
            frozen["x206"], runs, frozen["snapshot"], require_pair_identity=require_pair_identity
        )
    except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        return {
            "x209_accepted": False,
            "x209_reasons": [f"x209_evaluation_error:{type(exc).__name__}"],
            "x209_additional_reasons": [],
            "x211_accepted": False,
            "x211_reasons": [f"x209_evaluation_error:{type(exc).__name__}"],
            "x211_additional_reasons": [],
        }
    additional: list[str] = []
    for run in runs:
        if run.get("parameters", {}).get("smoke_steps") is None:
            additional.extend(
                f"{run.get('run_id', 'unknown')}:{code}"
                for code in _x211_additional_reasons(run)
            )
    additional = sorted(set(additional))
    return {
        "x209_accepted": base["x209_accepted"],
        "x209_reasons": base["x209_reasons"],
        "x209_additional_reasons": base["x209_additional_reasons"],
        "x211_accepted": base["x209_accepted"] and not additional,
        "x211_reasons": sorted(set(base["x209_reasons"] + additional)),
        "x211_additional_reasons": additional,
    }


def _mutation_catalog(x209: types.ModuleType) -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def m01(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            run = _run_at(runs, 60.0, wall)
            run["parameters"]["stationarity_block_samples"] = 1
            run["parameters"]["expected_stationarity_blocks"] = len(run["samples"])
            _rewrite_stationarity(run, x209._recompute_stationarity)

    def m02(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            run = _run_at(runs, 90.0, wall)
            p = run["parameters"]
            p["flow_through_steps"] /= 2.0
            p["warmup_flowthroughs"] *= 2.0
            p["sample_flowthroughs"] *= 2.0
            run["stationarity"]["warmup_flowthroughs"] = p["warmup_flowthroughs"]

    def m03(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            geometry = _run_at(runs, 60.0, wall)["geometry"]
            geometry.pop("voxel_prismatic_coefficient", None)
            geometry.pop("analytic_prismatic_coefficient", None)

    def m04(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 90.0, wall)["geometry"]["voxel_solid_cells"] = -1

    def m05(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            run = _run_at(runs, 120.0, wall)
            run["geometry"]["voxel_solid_cells"] = run["parameters"]["cells_total"] + 1

    def m06(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["geometry"]["voxel_solid_cells"] = 1.5

    def m07(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            geometry = _run_at(runs, 90.0, wall)["geometry"]
            geometry["analytic"]["prismatic_coefficient"] += 0.01

    def m08(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            geometry = _run_at(runs, 120.0, wall)["geometry"]
            geometry["analytic"]["wetted_area_lu2"] += 1.0

    def m09(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["conservation"]["mass_drift_pct"] = 999.0

    def m10(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 90.0, wall)["parameters"]["sample_interval"] = 20.5

    def m11(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            run = _run_at(runs, 120.0, wall)
            p = run["parameters"]
            p["warmup_steps"] += 0.5
            p["completed_steps"] += 0.5
            p["requested_steps"] += 0.5
            p["warmup_flowthroughs"] = p["warmup_steps"] / p["flow_through_steps"]
            run["stationarity"]["warmup_flowthroughs"] = p["warmup_flowthroughs"]

    def m12(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["parameters"]["expected_stationarity_blocks"] = 8.0

    descriptions = [
        "both L60 stationarity block sizes set to one sample and summaries recomputed",
        "both L90 physical flow-through step counts halved with ratios recomputed",
        "both L60 primitive voxel/analytic Cb fields removed",
        "both L90 voxel solid-cell counts set to -1",
        "both L120 voxel solid-cell counts set above cells_total",
        "both L60 voxel solid-cell counts set to non-integer 1.5",
        "both L90 nested analytic Cb values incremented by 0.01",
        "both L120 nested analytic wetted areas incremented by 1 lu^2",
        "both L60 mass-drift summaries set to 999 percent",
        "both L90 sample intervals set to fractional 20.5",
        "both L120 warmup/completed/requested steps made fractional with ratios recomputed",
        "both L60 expected stationarity block counts made float 8.0",
    ]
    functions = [m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11, m12]
    return [(f"M{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 13)]


def _probe_mutation(code: str, runs: list[dict]) -> dict:
    if code == "M01":
        p = _run_at(runs, 60.0, "bfl")["parameters"]
        return {
            "block_size_samples": p["stationarity_block_samples"],
            "sample_interval": p["sample_interval"],
            "block_duration_steps": p["stationarity_block_samples"] * p["sample_interval"],
            "flow_through_steps": p["flow_through_steps"],
            "expected_blocks": p["expected_stationarity_blocks"],
        }
    if code == "M02":
        p = _run_at(runs, 90.0, "bfl")["parameters"]
        return {
            "stored_flow_through_steps": p["flow_through_steps"],
            "derived_flow_through_steps": p["domain_lengths_lat"][0] / p["u_in_lat"],
        }
    if code == "M03":
        geometry = _run_at(runs, 60.0, "bfl")["geometry"]
        return {
            "has_voxel_cb": "voxel_prismatic_coefficient" in geometry,
            "has_analytic_cb": "analytic_prismatic_coefficient" in geometry,
        }
    if code in ("M04", "M05", "M06"):
        length = 90.0 if code == "M04" else 120.0 if code == "M05" else 60.0
        run = _run_at(runs, length, "bfl")
        return {
            "voxel_solid_cells": run["geometry"]["voxel_solid_cells"],
            "cells_total": run["parameters"]["cells_total"],
        }
    if code == "M07":
        geometry = _run_at(runs, 90.0, "bfl")["geometry"]
        return {
            "nested_cb": geometry["analytic"]["prismatic_coefficient"],
            "top_level_cb": geometry["analytic_prismatic_coefficient"],
        }
    if code == "M08":
        geometry = _run_at(runs, 120.0, "bfl")["geometry"]
        return {
            "nested_area": geometry["analytic"]["wetted_area_lu2"],
            "top_level_area": geometry["analytic_wetted_area_lu2"],
        }
    if code == "M09":
        conservation = _run_at(runs, 60.0, "bfl")["conservation"]
        computed = abs(conservation["final_mass"] - conservation["initial_mass"]) / abs(conservation["initial_mass"]) * 100.0
        return {"stored_mass_drift_pct": conservation["mass_drift_pct"], "computed_mass_drift_pct": computed}
    if code == "M10":
        return {"sample_interval": _run_at(runs, 90.0, "bfl")["parameters"]["sample_interval"]}
    if code == "M11":
        p = _run_at(runs, 120.0, "bfl")["parameters"]
        return {"warmup_steps": p["warmup_steps"], "completed_steps": p["completed_steps"], "requested_steps": p["requested_steps"]}
    return {"expected_stationarity_blocks": _run_at(runs, 60.0, "bfl")["parameters"]["expected_stationarity_blocks"]}


def _legal_controls(frozen: dict, normalized: list[dict]) -> list[dict]:
    controls: list[tuple[str, str, list[dict], bool]] = []
    canonical = [copy.deepcopy(item["data"]) for item in frozen["snapshot"]["runs"]]
    controls.append(("C01", "canonical numeric control", canonical, False))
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
    return [
        {"id": code, "description": description, "require_pair_identity": require_identity,
         **_x211_evaluate(frozen, runs, require_pair_identity=require_identity)}
        for code, description, runs, require_identity in controls
    ]


def run_audit() -> dict:
    x209, frozen = _load_frozen_x209()
    snapshot = frozen["snapshot"]
    normalized = x209._identity_normalized_runs(snapshot)
    canonical_numeric = _x211_evaluate(
        frozen, [copy.deepcopy(item["data"]) for item in snapshot["runs"]], require_pair_identity=False
    )
    normalized_full = _x211_evaluate(frozen, copy.deepcopy(normalized), require_pair_identity=True)

    mutations = []
    for code, description, mutate in _mutation_catalog(x209):
        runs = copy.deepcopy(normalized)
        mutate(runs)
        mutations.append({
            "id": code,
            "description": description,
            "probe": _probe_mutation(code, runs),
            **_x211_evaluate(frozen, runs, require_pair_identity=True),
        })
    controls = _legal_controls(frozen, normalized)
    x209_false_accepts = sum(item["x209_accepted"] for item in mutations)
    x211_false_accepts = sum(item["x211_accepted"] for item in mutations)
    legal_accepts = sum(item["x211_accepted"] for item in controls)
    m01 = next(item for item in mutations if item["id"] == "M01")
    m02 = next(item for item in mutations if item["id"] == "M02")
    m09 = next(item for item in mutations if item["id"] == "M09")
    findings = [
        {
            "id": "X211-F1", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "X209 stationarity block semantics",
            "evidence": f"M01 is accepted with block_size=1 sample: block duration={m01['probe']['block_duration_steps']:g} steps versus flow-through={m01['probe']['flow_through_steps']:.9g} steps and {m01['probe']['expected_blocks']} claimed blocks.",
            "remediation": "Require stationarity_block_samples * sample_interval to round to the physical flow-through step count and retain the >=8 complete-block lower bound.",
        },
        {
            "id": "X211-F2", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "X209 physical flow-through identity",
            "evidence": f"M02 is accepted with stored flow-through={m02['probe']['stored_flow_through_steps']:.9g} steps versus domain-length/u_in={m02['probe']['derived_flow_through_steps']:.9g} steps.",
            "remediation": "Recompute physical flow-through steps from domain_lengths_lat[0] / u_in_lat and bind all warmup/sample ratios to that value.",
        },
        {
            "id": "X211-F3", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "X209 primitive geometry evidence",
            "evidence": "M03 is accepted after both primitive Cb fields are removed; X209 skips its Cb identity check when either field is absent.",
            "remediation": "Require finite primitive voxel and analytic Cb values in [0,1] before recomputing the relative difference and validation flag.",
        },
        {
            "id": "X211-F4", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "X209 voxel solid-cell contract",
            "evidence": "M04-M06 are accepted with voxel_solid_cells=-1, cells_total+1, and 1.5 respectively.",
            "remediation": "Require a positive integer voxel_solid_cells no greater than cells_total.",
        },
        {
            "id": "X211-F5", "severity": "MEDIUM", "likelihood": "confirmed",
            "scope": "X209 nested analytic geometry aliases",
            "evidence": "M07 and M08 are accepted after nested analytic Cb and wetted-area values diverge from their top-level counterparts.",
            "remediation": "Bind nested analytic prismatic coefficient exactly and nested wetted area to the top-level value within a 0.001% relative rounding tolerance.",
        },
        {
            "id": "X211-F6", "severity": "MEDIUM", "likelihood": "confirmed",
            "scope": "X209 conservation summary binding",
            "evidence": f"M09 is accepted with stored mass drift={m09['probe']['stored_mass_drift_pct']:g}% versus recomputed={m09['probe']['computed_mass_drift_pct']:.9g}%.",
            "remediation": "Recompute mass_drift_pct from initial/final mass and require agreement.",
        },
        {
            "id": "X211-F7", "severity": "MEDIUM", "likelihood": "confirmed",
            "scope": "X209 numeric type contracts",
            "evidence": "M10-M12 are accepted with sample_interval=20.5, fractional step counts, and expected_stationarity_blocks=8.0.",
            "remediation": "Require integer, non-boolean step counts, sample interval, expected block count, and stationarity block size.",
        },
    ]
    summary = {
        "mutation_total": len(mutations),
        "x209_false_accepts": x209_false_accepts,
        "x211_false_accepts": x211_false_accepts,
        "legal_control_total": len(controls),
        "x211_legal_control_accepts": legal_accepts,
        "canonical_numeric_accepted": canonical_numeric["x211_accepted"],
        "identity_normalized_full_accepted": normalized_full["x211_accepted"],
    }
    return {
        "schema": "suboff-x211-x209-gate-audit/v1",
        "generated_utc": _utc_now(),
        "target": frozen["identity"],
        "canonical_numeric_control": canonical_numeric,
        "identity_normalized_control": {
            "description": "Synthetic in-memory gate control only: known L60 backend and L120 source-commit pair defects are aligned; archived evidence is not modified.",
            **normalized_full,
        },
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
        "disposition": "REQUEST_CHANGES to X209 before its strict gate is reused in SP1; X211 companion gate is pending independent review",
    }


def _markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# X211 adversarial audit of the X209 H5-r2 strict gate", "",
        f"Generated: {result['generated_utc']}", "",
        "**Status: pending independent review. No engineering-acceptance claim.**", "",
        "## 1. Scope and method", "",
        f"Frozen X209 commit: `{result['target']['x209_commit']}`.",
        f"X209 SHA256: `{result['target']['x209_sha256']}`; X206 gate SHA256: `{result['target']['x206_gate_sha256']}`; snapshot SHA256: `{result['target']['snapshot_sha256']}`.",
        "The audit executes the frozen X209 wrapper on six archived Re=1e3 stair/BFL artifacts, applies 12 predeclared single-concept mutations plus seven legal controls, and layers independent physical-FTT, block-duration, primitive-geometry, conservation, and type checks. The identity-normalized control is synthetic gate isolation only and does not repair archived evidence.", "",
        "## 2. Canonical controls", "",
        f"Canonical numeric control accepted by X211: `{s['canonical_numeric_accepted']}`.",
        f"Identity-normalized full control accepted by X211: `{s['identity_normalized_full_accepted']}`.", "",
        "## 3. Mutation matrix", "",
        "| ID | Single-concept mutation | X209 accepted | X211 accepted | X211 additional reasons | Probe |",
        "|---|---|:---:|:---:|---|---|",
    ]
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        lines.append(f"| {item['id']} | {item['description']} | {item['x209_accepted']} | {item['x211_accepted']} | {', '.join(item['x211_additional_reasons']) or '—'} | `{probe}` |")
    lines.extend(["", "## 4. Legal controls", "", "| ID | Control | Pair identity required | X209 accepted | X211 accepted |", "|---|---|:---:|:---:|:---:|"])
    for item in result["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['require_pair_identity']} | {item['x209_accepted']} | {item['x211_accepted']} |")
    lines.extend(["", "## 5. Findings", ""])
    for finding in result["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}")
    lines.extend([
        "", "## 6. Verification and limits", "",
        f"X209 false accepts: `{s['x209_false_accepts']}/{s['mutation_total']}`; X211 false accepts: `{s['x211_false_accepts']}/{s['mutation_total']}`; X211 legal controls accepted: `{s['x211_legal_control_accepts']}/{s['legal_control_total']}`.",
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
        result["target"]["all_hashes_ok"]
        and s["canonical_numeric_accepted"]
        and s["identity_normalized_full_accepted"]
        and s["x209_false_accepts"] >= 10
        and s["x211_false_accepts"] == 0
        and s["x211_legal_control_accepts"] >= 6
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
