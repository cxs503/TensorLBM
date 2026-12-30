#!/usr/bin/env python3
"""X212 residual adversarial audit of the frozen X211 H5-r2 evidence gate.

The audit executes X211 against six compact archived Re=1e3 stair/BFL records,
then applies twelve predeclared residual semantic mutations, three malformed
container probes, the twelve X211 regression mutations, and seven legal
controls.  It performs no solver steps and writes only evidence artifacts.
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
import time
import types
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET_X211_COMMIT = "d9684e7c8f67cd89a858b2d456b03a10beecb61c"
TARGET_X211_PATH = "tools/suboff_accuracy/x211_x209_gate_audit.py"
TARGET_X211_SHA256 = "e562cc242bc712909d2a1b17b287b5c79c1312a1076ca27bb646e9e99c73bb99"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X212_x211_gate_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X212_x211_gate_audit.md"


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


def _load_frozen_x211() -> tuple[types.ModuleType, dict]:
    raw = _git_show(TARGET_X211_COMMIT, TARGET_X211_PATH)
    module = types.ModuleType("x212_frozen_x211_gate")
    module.__file__ = str(ROOT / TARGET_X211_PATH)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    x209, frozen = module._load_frozen_x209()
    identity = dict(frozen["identity"])
    identity.update({
        "x211_commit": TARGET_X211_COMMIT,
        "x211_path": TARGET_X211_PATH,
        "x211_sha256": _sha256(raw),
        "x211_hash_ok": _sha256(raw) == TARGET_X211_SHA256,
    })
    identity["all_hashes_ok"] = bool(identity["all_hashes_ok"] and identity["x211_hash_ok"])
    frozen["x211"] = module
    frozen["identity"] = identity
    return module, frozen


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
        if isinstance(run, dict)
        and isinstance(run.get("parameters"), dict)
        and run["parameters"].get("L_lat") == length
        and run["parameters"].get("wall_treatment") == wall
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one L={length:g} {wall} run, found {len(matches)}")
    return matches[0]


def _expected_control_volume(p: dict) -> tuple[int, dict]:
    length = float(p["L_lat"])
    nx, ny, nz = (int(p["nx"]), int(p["ny"]), int(p["nz"]))
    cx, cy, cz = (float(value) for value in p["hull_center"])
    radius = length / float(p["L_over_D"]) / 2.0
    margin = max(2, int(round(0.08 * length)))
    cross_half = int(math.ceil(radius)) + margin + 1
    x0 = int(math.floor(cx - length / 2.0)) - margin
    x1 = int(math.ceil(cx + length / 2.0)) + margin + 1
    y0 = int(round(cy)) - cross_half + 1
    y1 = int(round(cy)) + cross_half
    if p.get("half_domain_symmetry") is True:
        z0, z1 = 0, cross_half
    else:
        z0 = int(round(cz)) - cross_half + 1
        z1 = int(round(cz)) + cross_half
    return margin, {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z0": z0, "z1": z1}


def _x212_additional_reasons(
    run: dict, expected_by_id: dict[str, dict], require_pair_identity: bool
) -> list[str]:
    reasons: list[str] = []

    def require(condition: bool, code: str) -> None:
        if not condition:
            reasons.append(code)

    p = run.get("parameters")
    require(isinstance(p, dict), "parameters_schema")
    if not isinstance(p, dict):
        return reasons

    run_id = run.get("run_id")
    expected = expected_by_id.get(run_id) if isinstance(run_id, str) else None
    require(expected is not None, "run_id_not_bound_to_snapshot")
    if expected is not None:
        ep = expected["parameters"]
        require(p.get("L_lat") == ep.get("L_lat"), "run_id_length_mismatch")
        require(p.get("wall_treatment") == ep.get("wall_treatment"), "run_id_wall_mismatch")
        if require_pair_identity:
            require(run.get("source_commit") == expected.get("source_commit"), "source_commit_not_bound_to_snapshot")

    nx, ny, nz = p.get("nx"), p.get("ny"), p.get("nz")
    if all(_is_int(value) and value > 0 for value in (nx, ny, nz)):
        expected_center = [0.4 * nx, (ny - 1) / 2.0, 0.0 if p.get("half_domain_symmetry") is True else (nz - 1) / 2.0]
        center = p.get("hull_center")
        require(isinstance(center, list) and len(center) == 3, "hull_center_schema")
        if isinstance(center, list) and len(center) == 3:
            require(all(_close(a, b) for a, b in zip(center, expected_center)), "hull_center_grid_identity")
    else:
        require(False, "grid_schema")

    expected_domain_scaling = [3.0, 0.8, 0.4 if p.get("half_domain_symmetry") is True else 0.8]
    expected_physical_scaling = [3.0, 0.8, 0.8]
    for key, expected_scaling in (("domain_scaling", expected_domain_scaling), ("physical_domain_scaling", expected_physical_scaling)):
        scaling = p.get(key)
        require(isinstance(scaling, list) and len(scaling) == 3, f"{key}_schema")
        if isinstance(scaling, list) and len(scaling) == 3:
            require(all(_is_number(value) and value > 0.0 for value in scaling), f"{key}_positive")
            require(all(_close(a, b) for a, b in zip(scaling, expected_scaling)), f"{key}_identity")

    force = run.get("force")
    require(isinstance(force, dict), "force_schema")
    if isinstance(force, dict):
        try:
            expected_margin, expected_bounds = _expected_control_volume(p)
            require(force.get("control_volume_margin_lat") == expected_margin, "control_volume_margin_identity")
            require(force.get("control_volume_bounds_half_open") == expected_bounds, "control_volume_bounds_identity")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            require(False, f"control_volume_recompute_error:{type(exc).__name__}")

    geometry = run.get("geometry")
    require(isinstance(geometry, dict), "geometry_schema")
    if isinstance(geometry, dict):
        analytic = geometry.get("analytic")
        require(isinstance(analytic, dict), "analytic_schema")
        if isinstance(analytic, dict):
            require(analytic.get("hull_type") == "bare_hull", "analytic_hull_type")
            require(_close(analytic.get("sail_scale"), 1.0), "analytic_sail_scale")
            require(_close(analytic.get("fin_scale"), 1.0), "analytic_fin_scale")
            require(analytic.get("wetted_area_scope") == "bare_hull_surface_of_revolution", "analytic_wetted_area_scope")
            if all(_is_number(p.get(key)) and float(p[key]) > 0.0 for key in ("L_lat", "D_lat")):
                expected_ld = float(p["L_lat"]) / float(p["D_lat"])
                require(_close(analytic.get("L_D_ratio"), expected_ld, rel=1.0e-6), "analytic_L_D_identity")
                displacement = analytic.get("displacement_lu3")
                require(_is_number(displacement) and displacement > 0.0, "analytic_displacement_positive")
                if _is_number(displacement) and displacement > 0.0:
                    expected_cb = float(displacement) / (float(p["L_lat"]) * math.pi * (float(p["D_lat"]) / 2.0) ** 2)
                    require(_close(analytic.get("prismatic_coefficient"), expected_cb, rel=1.0e-3), "analytic_displacement_cb_identity")
            area_values = [
                analytic.get("bare_hull_wetted_area_lu2"),
                analytic.get("wetted_area_lu2"),
                geometry.get("analytic_wetted_area_lu2"),
            ]
            require(all(_is_number(value) and value > 0.0 for value in area_values), "analytic_area_values_positive")
            if all(_is_number(value) and value > 0.0 for value in area_values):
                require(_close(area_values[0], area_values[1], rel=1.0e-5), "analytic_bare_hull_area_alias")
                require(_close(area_values[1], area_values[2], rel=1.0e-5), "analytic_area_alias")

        bfl = geometry.get("bfl")
        if p.get("wall_treatment") == "bfl":
            require(isinstance(bfl, dict), "bfl_diagnostics_missing")
            if isinstance(bfl, dict):
                links = bfl.get("boundary_link_count")
                require(_is_int(links) and links > 0, "bfl_boundary_link_count")
                q_min, q_mean, q_max = bfl.get("q_min"), bfl.get("q_mean"), bfl.get("q_max")
                require(all(_is_number(value) for value in (q_min, q_mean, q_max)), "bfl_q_finite")
                if all(_is_number(value) for value in (q_min, q_mean, q_max)):
                    require(0.0 <= float(q_min) <= float(q_mean) <= float(q_max) <= 1.0, "bfl_q_order")
                q_linear = bfl.get("q_linear_fraction")
                require(_is_number(q_linear) and 0.0 <= float(q_linear) <= 1.0, "bfl_q_linear_fraction")
                require(bfl.get("q_method") == "analytic SUBOFF surface bisection", "bfl_q_method")
        else:
            require(bfl is None, "stair_bfl_diagnostics_present")

    conservation = run.get("conservation")
    require(isinstance(conservation, dict), "conservation_schema")
    if isinstance(conservation, dict):
        initial = conservation.get("initial_mass")
        final = conservation.get("final_mass")
        require(_is_number(initial) and initial > 0.0, "conservation_initial_positive")
        require(_is_number(final) and final > 0.0, "conservation_final_positive")
        if _is_int(p.get("cells_total")) and p["cells_total"] > 0:
            require(_close(initial, p["cells_total"], rel=1.0e-6, abs_=1.0e-3), "conservation_initial_mass_grid_identity")
        if _is_number(initial) and initial != 0.0 and _is_number(final):
            expected_drift = abs(float(final) - float(initial)) / abs(float(initial)) * 100.0
            require(_close(conservation.get("mass_drift_pct"), expected_drift), "mass_drift_identity")

    return reasons


def _safe_x211_evaluate(x211: types.ModuleType, frozen: dict, runs: list[dict], require_pair_identity: bool) -> tuple[dict | None, Exception | None]:
    try:
        return x211._x211_evaluate(frozen, runs, require_pair_identity=require_pair_identity), None
    except Exception as exc:  # X212 must fail closed on malformed containers.
        return None, exc


def _x212_evaluate(
    x211: types.ModuleType,
    frozen: dict,
    runs: list[dict],
    expected_by_id: dict[str, dict],
    require_pair_identity: bool = True,
) -> dict:
    base, exc = _safe_x211_evaluate(x211, frozen, runs, require_pair_identity)
    if exc is not None:
        return {
            "x211_accepted": False,
            "x211_crashed": True,
            "x211_reasons": [f"x211_evaluation_error:{type(exc).__name__}"],
            "x211_additional_reasons": [],
            "x212_accepted": False,
            "x212_reasons": [f"x211_evaluation_error:{type(exc).__name__}"],
            "x212_additional_reasons": [],
        }
    assert base is not None
    additional: list[str] = []
    try:
        for run in runs:
            if not isinstance(run, dict):
                additional.append("unknown:run_schema")
                continue
            p = run.get("parameters")
            if isinstance(p, dict) and p.get("smoke_steps") is not None:
                continue
            additional.extend(
                f"{run.get('run_id', 'unknown')}:{code}"
                for code in _x212_additional_reasons(run, expected_by_id, require_pair_identity)
            )
    except Exception as exc:  # Defensive fail-closed boundary for future schema drift.
        additional.append(f"x212_evaluation_error:{type(exc).__name__}")
    additional = sorted(set(additional))
    return {
        "x211_accepted": base["x211_accepted"],
        "x211_crashed": False,
        "x211_reasons": base["x211_reasons"],
        "x211_additional_reasons": base["x211_additional_reasons"],
        "x212_accepted": bool(base["x211_accepted"] and not additional),
        "x212_reasons": sorted(set(base["x211_reasons"] + additional)),
        "x212_additional_reasons": additional,
    }


def _mutation_catalog(snapshot: dict) -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def m01(runs: list[dict]) -> None:
        a, b = _run_at(runs, 60.0, "stair"), _run_at(runs, 90.0, "stair")
        a["run_id"], b["run_id"] = b["run_id"], a["run_id"]

    def m02(runs: list[dict]) -> None:
        commits = sorted({item["data"]["source_commit"] for item in snapshot["runs"]})
        current = _run_at(runs, 60.0, "stair")["source_commit"]
        replacement = next(commit for commit in commits if commit != current)
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["source_commit"] = replacement

    def m03(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            bounds = _run_at(runs, 90.0, wall)["force"]["control_volume_bounds_half_open"]
            bounds["x0"] += 1
            bounds["x1"] += 1

    def m04(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["force"]["control_volume_margin_lat"] = 999

    def m05(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 120.0, wall)["parameters"]["hull_center"][0:2] = [-1.0, -1.0]

    def m06(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            p = _run_at(runs, 90.0, wall)["parameters"]
            p["domain_scaling"][0] = -abs(p["domain_scaling"][0])
            p["physical_domain_scaling"][0] = -abs(p["physical_domain_scaling"][0])

    def m07(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 60.0, wall)["geometry"]["analytic"]["displacement_lu3"] *= 1.01

    def m08(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 120.0, wall)["geometry"]["analytic"]["bare_hull_wetted_area_lu2"] = 999.0

    def m09(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            _run_at(runs, 90.0, wall)["geometry"]["analytic"]["hull_type"] = "appendage"

    def m10(runs: list[dict]) -> None:
        for wall in ("stair", "bfl"):
            conservation = _run_at(runs, 60.0, wall)["conservation"]
            conservation["initial_mass"] *= 2.0
            conservation["final_mass"] *= 2.0

    def m11(runs: list[dict]) -> None:
        for wall in ("bfl",):
            _run_at(runs, 90.0, wall)["geometry"]["bfl"] = None

    def m12(runs: list[dict]) -> None:
        bfl = _run_at(runs, 120.0, "bfl")["geometry"]["bfl"]
        bfl["q_min"], bfl["q_max"] = 2.0, 1.0

    return [
        ("M01", "run_id labels permuted across lengths", m01),
        ("M02", "source_commit pair replaced by another allowed commit", m02),
        ("M03", "control-volume x bounds shifted by one cell", m03),
        ("M04", "control-volume margin changed to 999", m04),
        ("M05", "hull center x/y moved outside the grid", m05),
        ("M06", "domain scaling x component made negative", m06),
        ("M07", "analytic displacement increased by 1 percent", m07),
        ("M08", "bare-hull wetted-area alias changed to 999", m08),
        ("M09", "analytic hull type changed to appendage", m09),
        ("M10", "initial/final mass scaled by two with drift preserved", m10),
        ("M11", "BFL diagnostics removed from a BFL pair", m11),
        ("M12", "BFL q range inverted", m12),
    ]


def _probe_mutation(code: str, runs: list[dict]) -> dict:
    if code == "M01":
        return {"run_ids": {run["run_id"]: [run["parameters"]["L_lat"], run["parameters"]["wall_treatment"]] for run in runs}}
    if code == "M02":
        return {"source_commits": {run["run_id"]: run["source_commit"] for run in runs}}
    if code == "M03":
        return {"bounds_L90": {wall: _run_at(runs, 90.0, wall)["force"]["control_volume_bounds_half_open"] for wall in ("stair", "bfl")}}
    if code == "M04":
        return {"margin_L60": _run_at(runs, 60.0, "bfl")["force"]["control_volume_margin_lat"]}
    if code == "M05":
        return {"center_L120": _run_at(runs, 120.0, "bfl")["parameters"]["hull_center"]}
    if code == "M06":
        p = _run_at(runs, 90.0, "bfl")["parameters"]
        return {"domain_scaling": p["domain_scaling"], "physical_domain_scaling": p["physical_domain_scaling"]}
    if code == "M07":
        return {"displacement_L60": _run_at(runs, 60.0, "bfl")["geometry"]["analytic"]["displacement_lu3"]}
    if code == "M08":
        return {"bare_hull_area_L120": _run_at(runs, 120.0, "bfl")["geometry"]["analytic"]["bare_hull_wetted_area_lu2"]}
    if code == "M09":
        return {"hull_type_L90": _run_at(runs, 90.0, "bfl")["geometry"]["analytic"]["hull_type"]}
    if code == "M10":
        c = _run_at(runs, 60.0, "bfl")["conservation"]
        return {"initial_mass": c["initial_mass"], "final_mass": c["final_mass"], "mass_drift_pct": c["mass_drift_pct"]}
    if code == "M11":
        return {"bfl_L90": _run_at(runs, 90.0, "bfl")["geometry"]["bfl"]}
    bfl = _run_at(runs, 120.0, "bfl")["geometry"]["bfl"]
    return {"q_min": bfl["q_min"], "q_max": bfl["q_max"]}


def _malformed_catalog(normalized: list[dict]) -> list[tuple[str, str, str]]:
    return [("R01", "parameters container set to null", "parameters"), ("R02", "geometry container set to null", "geometry"), ("R03", "force container set to null", "force")]


def _legal_control_catalog(frozen: dict, normalized: list[dict]) -> list[tuple[str, str, list[dict], bool]]:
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
    return controls


def _independent_canonical_checks(normalized: list[dict]) -> dict:
    cv_errors: list[int] = []
    cb_errors: list[float] = []
    mass_errors: list[float] = []
    for run in normalized:
        p = run["parameters"]
        margin, bounds = _expected_control_volume(p)
        cv_errors.append(int(run["force"]["control_volume_margin_lat"] != margin or run["force"]["control_volume_bounds_half_open"] != bounds))
        analytic = run["geometry"]["analytic"]
        expected_cb = analytic["displacement_lu3"] / (p["L_lat"] * math.pi * (p["D_lat"] / 2.0) ** 2)
        cb_errors.append(abs(expected_cb - analytic["prismatic_coefficient"]) / abs(analytic["prismatic_coefficient"]))
        mass_errors.append(abs(run["conservation"]["initial_mass"] - p["cells_total"]) / p["cells_total"])
    return {
        "control_volume_mismatches": sum(cv_errors),
        "max_analytic_cb_relative_difference": max(cb_errors),
        "max_initial_mass_relative_difference": max(mass_errors),
    }


def run_audit() -> dict:
    started = time.perf_counter()
    x211, frozen = _load_frozen_x211()
    x209 = frozen["x209"]
    snapshot = frozen["snapshot"]
    normalized = x209._identity_normalized_runs(snapshot)
    expected_by_id = {run["run_id"]: run for run in normalized}

    canonical_numeric = _x212_evaluate(
        x211, frozen, [copy.deepcopy(item["data"]) for item in snapshot["runs"]], expected_by_id, False
    )
    normalized_full = _x212_evaluate(x211, frozen, copy.deepcopy(normalized), expected_by_id, True)

    mutations = []
    for code, description, mutate in _mutation_catalog(snapshot):
        runs = copy.deepcopy(normalized)
        mutate(runs)
        mutations.append({
            "id": code,
            "description": description,
            "probe": _probe_mutation(code, runs),
            **_x212_evaluate(x211, frozen, runs, expected_by_id, True),
        })

    malformed = []
    for code, description, field in _malformed_catalog(normalized):
        runs = copy.deepcopy(normalized)
        _run_at(runs, 60.0, "bfl")[field] = None
        malformed.append({
            "id": code,
            "description": description,
            "probe": {"field": field, "value": None},
            **_x212_evaluate(x211, frozen, runs, expected_by_id, True),
        })

    prior_mutations = []
    for code, description, mutate in x211._mutation_catalog(x209):
        runs = copy.deepcopy(normalized)
        mutate(runs)
        prior_mutations.append({
            "id": code,
            "description": description,
            **_x212_evaluate(x211, frozen, runs, expected_by_id, True),
        })

    controls = []
    for code, description, runs, require_identity in _legal_control_catalog(frozen, normalized):
        controls.append({
            "id": code,
            "description": description,
            "require_pair_identity": require_identity,
            **_x212_evaluate(x211, frozen, runs, expected_by_id, require_identity),
        })

    x211_false_accepts = sum(item["x211_accepted"] for item in mutations)
    x212_rejections = sum(not item["x212_accepted"] for item in mutations)
    legal_accepts = sum(item["x212_accepted"] for item in controls)
    malformed_crashes = sum(item["x211_crashed"] for item in malformed)
    malformed_rejections = sum(not item["x212_accepted"] for item in malformed)
    prior_rejections = sum(not item["x212_accepted"] for item in prior_mutations)
    findings = [
        {
            "id": "X212-F1", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "control-volume and hull-placement contract",
            "evidence": "M03-M05 are accepted after shifting the force-control box, changing its margin, or moving the hull center outside the grid.",
            "remediation": "Recompute hull center from grid parity and recompute margin/bounds from L, D, center, half-domain flag, and grid extents.",
        },
        {
            "id": "X212-F2", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "run identity and source provenance binding",
            "evidence": "M01 permutes run_id labels across lengths and M02 assigns another allowed source commit to a pair; both remain accepted.",
            "remediation": "Bind each active run_id to its frozen configuration and source_commit by snapshot identity.",
        },
        {
            "id": "X212-F3", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "analytic geometry and reference qualification",
            "evidence": "M07-M09 are accepted after changing analytic displacement, the bare-hull wetted-area alias, or the hull type.",
            "remediation": "Recompute analytic Cb from displacement and L/D, bind all wetted-area aliases, and require bare-hull type/scale/scope fields.",
        },
        {
            "id": "X212-F4", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "conservation evidence binding",
            "evidence": "M10 doubles initial/final mass while preserving mass drift and remains accepted.",
            "remediation": "Bind initial mass to cells_total within floating-point tolerance and require positive finite initial/final mass.",
        },
        {
            "id": "X212-F5", "severity": "HIGH", "likelihood": "confirmed",
            "scope": "BFL wall-model diagnostics",
            "evidence": "M11 removes BFL diagnostics and M12 inverts the q range; both remain accepted.",
            "remediation": "Require BFL diagnostics for BFL runs, null diagnostics for stair runs, positive link count, and ordered finite q statistics.",
        },
        {
            "id": "X212-F6", "severity": "MEDIUM", "likelihood": "confirmed",
            "scope": "domain scaling semantics",
            "evidence": "M06 makes the x domain scaling negative in both scaling fields and remains accepted.",
            "remediation": "Require positive finite domain scalings [3.0, 0.8, 0.4/0.8] in hull-length units and physical scaling [3.0, 0.8, 0.8].",
        },
        {
            "id": "X212-F7", "severity": "MEDIUM", "likelihood": "confirmed",
            "scope": "malformed-container fail-closed behavior",
            "evidence": "R01-R03 trigger uncaught AttributeError in X211 rather than a structured rejection.",
            "remediation": "Catch all ordinary evaluation exceptions at the wrapper boundary and return a fail-closed result.",
        },
    ]
    summary = {
        "mutation_total": len(mutations),
        "x211_false_accepts": x211_false_accepts,
        "x212_mutation_rejections": x212_rejections,
        "legal_control_total": len(controls),
        "x212_legal_control_accepts": legal_accepts,
        "canonical_numeric_accepted": canonical_numeric["x212_accepted"],
        "identity_normalized_full_accepted": normalized_full["x212_accepted"],
        "malformed_probe_total": len(malformed),
        "x211_malformed_crashes": malformed_crashes,
        "x212_malformed_rejections": malformed_rejections,
        "prior_mutation_total": len(prior_mutations),
        "x212_prior_mutation_rejections": prior_rejections,
        "independent_canonical_checks": _independent_canonical_checks(normalized),
    }
    return {
        "schema": "suboff-x212-x211-gate-audit/v1",
        "generated_utc": _utc_now(),
        "target": frozen["identity"],
        "canonical_numeric_control": {
            "description": "Synthetic numeric control only; known pair-identity defects are not repaired.",
            **canonical_numeric,
        },
        "identity_normalized_control": {
            "description": "Synthetic in-memory gate control only; archived evidence is not modified.",
            **normalized_full,
        },
        "mutations": mutations,
        "malformed_probes": malformed,
        "prior_x211_mutations": prior_mutations,
        "legal_controls": controls,
        "findings": findings,
        "summary": summary,
        "resource_usage": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "wall_s": time.perf_counter() - started,
        },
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
        "disposition": "REQUEST_CHANGES to X211 before its strict gate is reused in SP1; X212 companion gate is pending independent review",
    }


def _markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# X212 residual adversarial audit of the X211 H5-r2 strict gate", "",
        f"Generated: {result['generated_utc']}", "",
        "**Status: pending independent review. No engineering-acceptance claim.**", "",
        "## 1. Scope and method", "",
        f"Frozen X211 commit: `{result['target']['x211_commit']}`.",
        f"X211 SHA256: `{result['target']['x211_sha256']}`; X209 SHA256: `{result['target']['x209_sha256']}`; X206 gate SHA256: `{result['target']['x206_gate_sha256']}`; snapshot SHA256: `{result['target']['snapshot_sha256']}`.",
        "The audit executes X211 on six compact archived Re=1e3 stair/BFL records, applies twelve new residual semantic mutations and three malformed-container probes, re-runs the twelve X211 mutations as cumulative regressions, and checks seven legal controls. No solver steps or remote jobs are used.", "",
        "## 2. Canonical controls", "",
        f"Canonical numeric control accepted by X212: `{s['canonical_numeric_accepted']}`.",
        f"Identity-normalized full control accepted by X212: `{s['identity_normalized_full_accepted']}`.",
        f"Independent canonical checks: `{json.dumps(s['independent_canonical_checks'], sort_keys=True)}`.", "",
        "## 3. Residual mutation matrix", "",
        "| ID | Single-concept mutation | X211 accepted | X212 accepted | X212 additional reasons | Probe |",
        "|---|---|:---:|:---:|---|---|",
    ]
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        lines.append(f"| {item['id']} | {item['description']} | {item['x211_accepted']} | {item['x212_accepted']} | {', '.join(item['x212_additional_reasons']) or '—'} | `{probe}` |")
    lines.extend(["", "## 4. Malformed-container probes", "", "| ID | Probe | X211 crashed | X212 accepted | X212 reasons |", "|---|---|:---:|:---:|---|"])
    for item in result["malformed_probes"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['x211_crashed']} | {item['x212_accepted']} | {', '.join(item['x212_reasons'])} |")
    lines.extend(["", "## 5. Cumulative X211 mutation regressions", "", "| ID | X211 mutation | X212 accepted | X212 additional reasons |", "|---|---|:---:|---|"])
    for item in result["prior_x211_mutations"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['x212_accepted']} | {', '.join(item['x212_additional_reasons']) or '—'} |")
    lines.extend(["", "## 6. Legal controls", "", "| ID | Control | Pair identity required | X211 accepted | X212 accepted |", "|---|---|:---:|:---:|:---:|"])
    for item in result["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['require_pair_identity']} | {item['x211_accepted']} | {item['x212_accepted']} |")
    lines.extend(["", "## 7. Findings", ""])
    for finding in result["findings"]:
        lines.append(f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}")
    lines.extend([
        "", "## 8. Verification and limits", "",
        f"X211 residual false accepts: `{s['x211_false_accepts']}/{s['mutation_total']}`; X212 residual rejections: `{s['x212_mutation_rejections']}/{s['mutation_total']}`.",
        f"X212 legal controls accepted: `{s['x212_legal_control_accepts']}/{s['legal_control_total']}`; malformed X211 crashes: `{s['x211_malformed_crashes']}/{s['malformed_probe_total']}`; X212 malformed rejections: `{s['x212_malformed_rejections']}/{s['malformed_probe_total']}`.",
        f"X212 cumulative X211 mutation rejections: `{s['x212_prior_mutation_rejections']}/{s['prior_mutation_total']}`.",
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
        and s["x211_false_accepts"] == 12
        and s["x212_mutation_rejections"] == 12
        and s["x212_legal_control_accepts"] == 7
        and s["x211_malformed_crashes"] == 3
        and s["x212_malformed_rejections"] == 3
        and s["x212_prior_mutation_rejections"] == 12
        and s["independent_canonical_checks"]["control_volume_mismatches"] == 0
    )
    if not args.check:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        args.out_md.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({"ok": ok, "summary": s, "out_json": str(args.out_json), "out_md": str(args.out_md)}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
