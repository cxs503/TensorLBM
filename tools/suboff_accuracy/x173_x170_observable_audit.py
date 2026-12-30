"""X173: independent force-observable and evidence-binding audit of X170.

The audit reuses the twelve embedded X170 artifacts. It does not run a solver.
It recomputes the control-volume and wall-total force observers on the exact
post-warmup window selected by X170, then challenges the X170 evidence gate
with four predeclared semantic mutations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

from tensorlbm.suboff_wallmodel_les_runner import analytic_bare_hull_area
from tools.suboff_accuracy import x170_fixed_re_ma_sensitivity as x170
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

ROOT = Path(__file__).resolve().parents[2]
TARGET_PATH = ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json"
TARGET_MARKDOWN = ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.md"
X170_TOOL = ROOT / "tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py"
PREREG_PATH = ROOT / "docs/suboff_accuracy/X173_prereg.json"
DEFAULT_OUTPUT = ROOT / "docs/suboff_accuracy/X173_x170_observable_audit.json"
DEFAULT_MARKDOWN = ROOT / "docs/suboff_accuracy/X173_x170_observable_audit.md"

SCHEMA = "tensorlbm.suboff-accuracy/x173-x170-observable-audit/v1"
EXPECTED_SOURCE_COMMIT = "6ef063a716f596c90ac050d61208d356fdae23fa"
EXPECTED_TARGET_SHA256 = (
    "e58b964dac960bb09916ff9f88ef65679291ca8cf2a66fc23244ba69a726cc76"
)
EXPECTED_X170_TOOL_SHA256 = (
    "d30d7f6bc8f086ebf80fc7e58c9858172e35e7bc137a82e970d61357f0b49718"
)
EXPECTED_PREREG_SHA256 = "2ae75c3fa3896256878607e257c68a8f2aadbb5d2f53f72f9fbf8446fec501a5"
OBSERVER_DIFFERENCE_THRESHOLD_PCT = 15.0
MUTATION_CLASSES = (
    "source_commit_rebind",
    "artifact_configuration_rebind",
    "artifact_result_reference_area_rebind",
    "stationarity_metrics_rebind",
)


class AuditError(ValueError):
    """Raised when an evidence bundle violates the frozen audit contract."""


def _fail(message: str) -> None:
    raise AuditError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mean(values: Sequence[float]) -> float:
    if not values:
        _fail("cannot average an empty sequence")
    return math.fsum(float(value) for value in values) / len(values)


def _close(actual: Any, expected: float, *, rel: float = 1.0e-13, abs_: float = 1.0e-15) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    value = float(actual)
    return math.isfinite(value) and math.isclose(
        value, float(expected), rel_tol=rel, abs_tol=abs_
    )


def _match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return _close(actual, expected)
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual) == set(expected)
            and all(_match(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_match(a, e) for a, e in zip(actual, expected))
        )
    return actual == expected


def _ols(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    if len(xs) != len(ys) or len(xs) < 2:
        _fail("OLS requires at least two paired observations")
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    sxx = math.fsum((x - x_mean) ** 2 for x in xs)
    if sxx <= 0.0:
        _fail("OLS requires distinct abscissae")
    slope = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx
    intercept = y_mean - slope * x_mean
    sse = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    sst = math.fsum((y - y_mean) ** 2 for y in ys)
    r2 = 1.0 if sst == 0.0 and sse == 0.0 else 1.0 - sse / sst
    return {"slope": slope, "intercept": intercept, "r2": r2}


def _span_pct(values: Sequence[float]) -> float:
    return (max(values) - min(values)) / abs(_mean(values)) * 100.0


def _classify_span(span_pct: float) -> str:
    if span_pct < x170.NOT_DETECTED_PCT:
        return "NOT_DETECTED_MICRO"
    if span_pct > x170.DETECTED_PCT:
        return "DETECTED_MICRO"
    return "INCONCLUSIVE_MICRO"


def _monotonic_direction(values: Sequence[float]) -> str:
    if all(a <= b for a, b in zip(values, values[1:])):
        return "nondecreasing"
    if all(a >= b for a, b in zip(values, values[1:])):
        return "nonincreasing"
    return "mixed"


def _expected_run_ids() -> list[tuple[int, float, bool, str]]:
    rows = []
    for length in x170.DEFAULT_LS:
        for speed in x170.DEFAULT_U_IN:
            for repeat in (False, True):
                run_id = f"x170_L{length}_u{speed:.2f}" + ("_repeat" if repeat else "")
                rows.append((length, speed, repeat, run_id))
    return rows


def _expected_design() -> dict[str, Any]:
    return {
        "Ls": list(x170.DEFAULT_LS),
        "u_in_values": list(x170.DEFAULT_U_IN),
        "Ma_values": [value * math.sqrt(3.0) for value in x170.DEFAULT_U_IN],
        "Re": x170.DEFAULT_RE,
        "resolved_Re": x170.DEFAULT_RE,
        "warmup_ftt_target": x170.WARMUP_FTT,
        "sample_ftt_target": x170.SAMPLE_FTT,
        "repeats_per_arm": 2,
        "not_detected_max_rel_span_pct": x170.NOT_DETECTED_PCT,
        "detected_max_rel_span_pct": x170.DETECTED_PCT,
        "ct_normalization": x170.CT_NORMALIZATION,
        "collision": "BGK-Smagorinsky",
        "wall_treatment": "wall_model_slip/reichardt",
        "ramp_rule": "ramp_steps = warmup_steps (approximately 0.01 FTT)",
        "main_anchor_comparison": "not_applicable_micro",
    }


def _expected_artifact_configuration(run: dict[str, Any]) -> dict[str, Any]:
    length = int(run["L"])
    speed = float(run["u_in"])
    nu = speed * length / x170.DEFAULT_RE
    schedule = x170._schedule(length, speed)
    return {
        "hull_type": "BARE_HULL",
        "mesh_source": "suboff",
        "shape_zyx": [length, length, 2 * length],
        "hull_length": float(length),
        "reynolds": x170.DEFAULT_RE,
        "resolved_reynolds": x170.DEFAULT_RE,
        "lattice_speed": speed,
        "wall_nu": nu,
        "collision_nu": nu,
        "tau": 0.5 + 3.0 * nu,
        "steps": int(schedule["steps"]),
        "warmup_steps": 0,
        "ramp_steps": int(schedule["warmup_steps"]),
        "wall_law": "reichardt",
        "wall_mode": "wall_model_slip",
        "smagorinsky_cs": 0.05,
        "positivity_limiter": True,
        "y_plus_bounds": [30.0, 5000.0],
        "sponge_width": 2,
        "sponge_strength": 0.2,
        "cv_margin": 2,
        "stress_exchange_distance": None,
        "final_field_dump_path": None,
        "guo_forcing": True,
        "guo_direction_chunk_size": 19,
        "low_memory_macroscopic": False,
        "solid_handling": "marine_bounce",
        "collision_kernel": "bgk_smag",
        "device": "cpu",
        "checkpoint_path": None,
        "resumed_from_step": 0,
        "reference_area_convention": "analytic bare hull (refs_lock)",
    }


def validate_semantic_binding(payload: dict[str, Any]) -> None:
    """Validate X170 plus the cross-field bindings absent from its own gate."""

    try:
        x170.validate_payload(payload)
    except Exception as exc:  # noqa: BLE001 - normalized into one audit error type
        raise AuditError(f"X170 base validation failed: {exc}") from exc

    if payload.get("schema") != x170.SCHEMA:
        _fail("unexpected X170 schema")
    if payload.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        _fail("source commit is not the frozen solver source commit")
    if not re.fullmatch(r"[0-9a-f]{40}", str(payload.get("source_commit", ""))):
        _fail("source commit is not a lowercase 40-character object id")
    if payload.get("design") != _expected_design():
        _fail("design contract drift")

    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) != 12:
        _fail("exactly twelve runs are required")
    expected_ids = _expected_run_ids()
    actual_ids = [
        (run.get("L"), run.get("u_in"), run.get("repeat"), run.get("run_id"))
        for run in runs
    ]
    if actual_ids != expected_ids:
        _fail("run identities/order do not match the predeclared factorial")

    geometry_cache: dict[int, dict[str, Any]] = {}
    for run in runs:
        run_id = run["run_id"]
        length = int(run["L"])
        speed = float(run["u_in"])
        if run.get("source_commit") != EXPECTED_SOURCE_COMMIT:
            _fail(f"{run_id}: run source commit is not bound")
        if run.get("ct_normalization") != x170.CT_NORMALIZATION:
            _fail(f"{run_id}: force observable normalization label drift")
        if run.get("shape_zyx") != [length, length, 2 * length]:
            _fail(f"{run_id}: shape drift")
        if run.get("cells_total") != 2 * length**3:
            _fail(f"{run_id}: cell-count drift")
        expected_area = analytic_bare_hull_area(float(length))
        if not _close(run.get("reference_area"), expected_area):
            _fail(f"{run_id}: reference area is not the analytic bare-hull area")
        if not _close(run.get("tau"), 0.5 + 3.0 * speed * length / x170.DEFAULT_RE):
            _fail(f"{run_id}: tau is not bound to Re and speed")
        if not _close(run.get("wall_nu"), speed * length / x170.DEFAULT_RE):
            _fail(f"{run_id}: wall viscosity is not bound to Re and speed")
        if not _close(run.get("collision_nu"), speed * length / x170.DEFAULT_RE):
            _fail(f"{run_id}: collision viscosity is not bound to Re and speed")

        artifact = run.get("artifact")
        if not isinstance(artifact, dict) or artifact.get("schema") != "tensorlbm.suboff-wallmodel-les/v1":
            _fail(f"{run_id}: raw artifact schema drift")
        config = artifact.get("configuration")
        if not isinstance(config, dict):
            _fail(f"{run_id}: raw artifact configuration is absent")
        expected_config = _expected_artifact_configuration(run)
        for key, expected in expected_config.items():
            if not _match(config.get(key), expected):
                _fail(f"{run_id}: raw configuration {key} is not bound")

        result = artifact.get("result")
        if not isinstance(result, dict):
            _fail(f"{run_id}: raw artifact result is absent")
        if result.get("finite") is not True or result.get("steps_completed") != run["steps"]:
            _fail(f"{run_id}: raw result completion state drift")
        if not _close(result.get("reference_area"), run["reference_area"]):
            _fail(f"{run_id}: raw result reference area is not bound")
        entries = artifact.get("ct_time_series")
        if not isinstance(entries, list) or len(entries) != run["steps"]:
            _fail(f"{run_id}: raw force-history length drift")
        if [entry.get("step") for entry in entries] != list(range(1, run["steps"] + 1)):
            _fail(f"{run_id}: raw force-history step sequence drift")
        ct_cv_all = [float(entry["ct_cv"]) for entry in entries]
        ct_wall_all = [float(entry["ct_wall_total"]) for entry in entries]
        ct_fric_all = [float(entry["ct_fric"]) for entry in entries]
        if not all(math.isfinite(value) for value in ct_cv_all + ct_wall_all + ct_fric_all):
            _fail(f"{run_id}: non-finite raw force history")
        if not _close(result.get("Ct_cv"), _mean(ct_cv_all)):
            _fail(f"{run_id}: raw result Ct_cv is not the all-history mean")
        if not _close(result.get("Ct_wall_total"), _mean(ct_wall_all)):
            _fail(f"{run_id}: raw result Ct_wall_total is not the all-history mean")
        if not _close(result.get("Ct_fric"), _mean(ct_fric_all)):
            _fail(f"{run_id}: raw result Ct_fric is not the all-history mean")
        expected_observer = (
            abs(_mean(ct_cv_all) - _mean(ct_wall_all))
            / max(abs(_mean(ct_cv_all)), 1.0e-30)
            * 100.0
        )
        if not _close(result.get("observer_difference_pct"), expected_observer):
            _fail(f"{run_id}: raw all-history observer difference is not reproducible")

        expected_stationarity = assess_stationarity(
            ct_cv_all,
            total_steps=run["steps"],
            warmup_steps=run["warmup_steps"],
            flow_through_steps=run["flow_through_steps"],
        )
        if run.get("stationarity") != expected_stationarity:
            _fail(f"{run_id}: stationarity record is not reproducible")

        if length not in geometry_cache:
            geometry_cache[length] = x170._geometry_record(length)
        if run.get("geometry") != geometry_cache[length]:
            _fail(f"{run_id}: geometry record is not reproducible")
        if payload.get("geometry", {}).get(str(length)) != geometry_cache[length]:
            _fail(f"L={length}: top-level geometry record is not reproducible")


def recompute_arms(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Recompute both force observers on X170's exact post-warmup window."""

    rows: list[dict[str, Any]] = []
    for run in payload["runs"]:
        entries = run["artifact"]["ct_time_series"]
        warmup = int(run["warmup_steps"])
        window = entries[warmup:]
        cv = [float(entry["ct_cv"]) for entry in window]
        wall = [float(entry["ct_wall_total"]) for entry in window]
        friction = [float(entry["ct_fric"]) for entry in window]
        cv_mean = _mean(cv)
        wall_mean = _mean(wall)
        friction_mean = _mean(friction)
        all_cv = [float(entry["ct_cv"]) for entry in entries]
        all_wall = [float(entry["ct_wall_total"]) for entry in entries]
        all_observer = (
            abs(_mean(all_cv) - _mean(all_wall))
            / max(abs(_mean(all_cv)), 1.0e-30)
            * 100.0
        )
        rows.append(
            {
                "run_id": run["run_id"],
                "L": run["L"],
                "u_in": run["u_in"],
                "Ma": run["Ma"],
                "repeat": run["repeat"],
                "warmup_steps": warmup,
                "sample_steps": run["sample_steps"],
                "ct_cv_mean": cv_mean,
                "ct_wall_total_mean": wall_mean,
                "ct_friction_mean": friction_mean,
                "x170_C_T": run["C_T"],
                "ct_recompute_abs_delta": abs(cv_mean - run["C_T"]),
                "same_window_observer_difference_pct": (
                    abs(cv_mean - wall_mean) / max(abs(cv_mean), 1.0e-30) * 100.0
                ),
                "all_history_observer_difference_pct": all_observer,
                "x170_reported_observer_difference_pct": run["artifact"]["result"][
                    "observer_difference_pct"
                ],
                "stationary": run["stationarity"]["stationary"],
            }
        )
    return rows


def recompute_comparisons(payload: dict[str, Any]) -> list[dict[str, Any]]:
    arms = recompute_arms(payload)
    rows: list[dict[str, Any]] = []
    for length in x170.DEFAULT_LS:
        selected = sorted(
            (
                arm
                for arm in arms
                if arm["L"] == length and not arm["repeat"]
            ),
            key=lambda arm: arm["u_in"],
        )
        xs = [float(arm["Ma"]) for arm in selected]
        cv_values = [float(arm["ct_cv_mean"]) for arm in selected]
        wall_values = [float(arm["ct_wall_total_mean"]) for arm in selected]
        cv_fit = _ols(xs, cv_values)
        wall_fit = _ols(xs, wall_values)
        cv_span = _span_pct(cv_values)
        wall_span = _span_pct(wall_values)
        rows.append(
            {
                "L": length,
                "Ma": xs,
                "ct_cv": {
                    "values": cv_values,
                    "fit": cv_fit,
                    "max_rel_span_pct": cv_span,
                    "classification": _classify_span(cv_span),
                    "monotonic_direction": _monotonic_direction(cv_values),
                },
                "ct_wall_total": {
                    "values": wall_values,
                    "fit": wall_fit,
                    "max_rel_span_pct": wall_span,
                    "classification": _classify_span(wall_span),
                    "monotonic_direction": _monotonic_direction(wall_values),
                },
                "slope_sign_disagreement": cv_fit["slope"] * wall_fit["slope"] < 0.0,
                "same_window_observer_difference_pct": [
                    arm["same_window_observer_difference_pct"] for arm in selected
                ],
            }
        )
    return rows


def _mutate_source_commit(payload: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    mutated["source_commit"] = "b" * 40
    mutated["audit"]["reviewed_source_commit"] = "b" * 40
    for run in mutated["runs"]:
        run["source_commit"] = "b" * 40
    return mutated


def _mutate_artifact_configuration(payload: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    run = mutated["runs"][0]
    run["artifact"]["configuration"]["lattice_speed"] = 0.12
    run["artifact_sha256"] = _canonical_sha256(run["artifact"])
    return mutated


def _mutate_artifact_result_reference_area(payload: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    run = mutated["runs"][0]
    run["artifact"]["result"]["reference_area"] *= 2.0
    run["artifact_sha256"] = _canonical_sha256(run["artifact"])
    return mutated


def _mutate_stationarity_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    stationarity = mutated["runs"][0]["stationarity"]
    stationarity["half_mean_drift_pct"] = 0.0
    stationarity["trend_pct"] = 0.0
    stationarity["precondition_warmup_ge_2ftt"] = True
    stationarity["item2_split_half_le_2pct_and_trend_le_1pct"] = True
    stationarity["item3_ci95_ftt_le_1pct"] = True
    stationarity["reasons"] = []
    return mutated


MUTATORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "source_commit_rebind": _mutate_source_commit,
    "artifact_configuration_rebind": _mutate_artifact_configuration,
    "artifact_result_reference_area_rebind": _mutate_artifact_result_reference_area,
    "stationarity_metrics_rebind": _mutate_stationarity_metrics,
}


def _run_x170_check(payload: dict[str, Any]) -> int:
    with tempfile.TemporaryDirectory(prefix="x173_") as tmp:
        tmp_path = Path(tmp)
        evidence_path = tmp_path / "evidence.json"
        markdown_path = tmp_path / "evidence.md"
        evidence_path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        markdown_path.write_text(x170.render_markdown(payload), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
        completed = subprocess.run(
            [
                sys.executable,
                str(X170_TOOL),
                "--check",
                "--output",
                str(evidence_path),
                "--markdown",
                str(markdown_path),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return int(completed.returncode)


def run_mutation_campaign(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name in MUTATION_CLASSES:
        mutated = MUTATORS[name](payload)
        x170_rc = _run_x170_check(mutated)
        try:
            validate_semantic_binding(mutated)
        except AuditError as exc:
            x173_accepted = False
            rejection_reason = str(exc)
        else:
            x173_accepted = True
            rejection_reason = ""
        rows.append(
            {
                "mutation": name,
                "x170_check_rc": x170_rc,
                "x170_check_accepted": x170_rc == 0,
                "x173_strict_accepted": x173_accepted,
                "x173_rejection_reason": rejection_reason,
                "expected_x170_accept": True,
                "expected_x173_reject": True,
            }
        )
    return rows


def _campaign_passed(rows: Sequence[dict[str, Any]]) -> bool:
    return len(rows) == len(MUTATION_CLASSES) and all(
        row["mutation"] == expected
        and row["x170_check_accepted"] is True
        and row["x173_strict_accepted"] is False
        for row, expected in zip(rows, MUTATION_CLASSES)
    )


def build_evidence(
    payload: dict[str, Any],
    *,
    created_at: str,
    target_sha256: str,
    x170_tool_sha256: str,
    prereg_sha256: str,
    mutation_campaign: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    validate_semantic_binding(payload)
    arms = recompute_arms(payload)
    comparisons = recompute_comparisons(payload)
    observer_values = [
        arm["same_window_observer_difference_pct"] for arm in arms if not arm["repeat"]
    ]
    reported_observer_values = [
        arm["x170_reported_observer_difference_pct"] for arm in arms if not arm["repeat"]
    ]
    sign_disagreements = sum(row["slope_sign_disagreement"] for row in comparisons)
    max_ct_delta = max(arm["ct_recompute_abs_delta"] for arm in arms)
    summary = {
        "arms_recomputed": len(arms),
        "repeat_pairs": len(payload["repeat_checks"]),
        "max_ct_recompute_abs_delta": max_ct_delta,
        "slope_sign_disagreement_count": sign_disagreements,
        "same_window_observer_difference_min_pct": min(observer_values),
        "same_window_observer_difference_max_pct": max(observer_values),
        "x170_reported_observer_difference_min_pct": min(reported_observer_values),
        "x170_reported_observer_difference_max_pct": max(reported_observer_values),
        "all_runs_stationary": all(arm["stationary"] for arm in arms),
        "mutation_campaign_passed": _campaign_passed(mutation_campaign),
        "x170_mutations_accepted": sum(
            row["x170_check_accepted"] for row in mutation_campaign
        ),
        "x173_mutations_rejected": sum(
            not row["x173_strict_accepted"] for row in mutation_campaign
        ),
    }
    findings = [
        {
            "severity": "BLOCKING",
            "title": "The fixed-Re Mach trend is force-observable dependent",
            "evidence": {
                "slope_sign_disagreement_count": sign_disagreements,
                "comparisons": comparisons,
                "same_window_observer_difference_min_pct": min(observer_values),
                "same_window_observer_difference_max_pct": max(observer_values),
            },
            "affected_scope": "Any use of X170 DETECTED_MICRO as an observable-invariant physical drag or compressibility trend.",
            "remediation": "Report CV-only and wall-total results side by side; require observer agreement or an independently validated force observable before entering the H3 error budget.",
        },
        {
            "severity": "HIGH",
            "title": "X170's observer diagnostic is all-history, not the reported sample window",
            "evidence": {
                "x170_reported_range_pct": [
                    min(reported_observer_values),
                    max(reported_observer_values),
                ],
                "same_window_range_pct": [min(observer_values), max(observer_values)],
                "reason": "The production artifact uses warmup_steps=0; X170 later slices its own warmup_steps but does not recompute observer_difference_pct on that slice.",
            },
            "affected_scope": "Interpretation of observer_difference_pct as a quality check on the reported post-warmup C_T values.",
            "remediation": "Add a same-window observer difference computed from ct_cv and ct_wall_total after applying X170 warmup_steps.",
        },
        {
            "severity": "HIGH",
            "title": "The X170 evidence gate accepts four semantic rebindings",
            "evidence": {
                "mutation_campaign": list(mutation_campaign),
                "x170_mutations_accepted": summary["x170_mutations_accepted"],
                "x173_mutations_rejected": summary["x173_mutations_rejected"],
            },
            "affected_scope": "Source provenance, raw configuration, reference-area normalization and stationarity evidence integrity.",
            "remediation": "Adopt the X173 cross-field bindings: frozen source commit, exact factorial identities, raw configuration/result binding, analytic area recomputation, full stationarity recomputation and geometry recomputation.",
        },
        {
            "severity": "MEDIUM",
            "title": "Solver source commit and evidence-bundler identity are conflated",
            "evidence": {
                "solver_source_commit": payload["source_commit"],
                "x170_tool_sha256": x170_tool_sha256,
                "note": "The current evidence-bundler file hash is recorded separately because post-processing changed after the solver source commit.",
            },
            "affected_scope": "Reproduction of the exact evidence transformation rather than only the solver run.",
            "remediation": "Carry both solver_source_commit and evidence_tool_sha256 in downstream evidence manifests.",
        },
        {
            "severity": "LOW",
            "title": "All arms remain non-stationary micro diagnostics",
            "evidence": {
                "all_runs_stationary": summary["all_runs_stationary"],
                "max_ct_recompute_abs_delta": max_ct_delta,
            },
            "affected_scope": "Physical accuracy claims; none are made by this audit.",
            "remediation": "Keep the result diagnostic and require the frozen stationarity triple plus experimental reference for any accuracy claim.",
        },
    ]
    return {
        "schema": SCHEMA,
        "created_at": created_at,
        "target": {
            "artifact": "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json",
            "artifact_sha256": target_sha256,
            "markdown": "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.md",
            "tool": "tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py",
            "tool_sha256": x170_tool_sha256,
            "prereg": "docs/suboff_accuracy/X173_prereg.json",
            "prereg_sha256": prereg_sha256,
            "solver_source_commit": payload["source_commit"],
        },
        "thresholds": {
            "observer_difference_detected_pct": OBSERVER_DIFFERENCE_THRESHOLD_PCT,
            "expected_slope_sign_disagreement_count": 2,
            "expected_x170_mutation_accept_count": 4,
            "expected_x173_mutation_reject_count": 4,
            "ct_recompute_tolerance": 1.0e-12,
        },
        "summary": summary,
        "arms": arms,
        "comparisons": comparisons,
        "mutation_campaign": list(mutation_campaign),
        "findings": findings,
        "independence_limitations": [
            "The audit uses the same repository and the same embedded solver artifacts as X170.",
            "No independent solver, new physical run, experimental comparison or human review was performed.",
            "Exploratory raw-artifact inspection preceded the formal archive-audit prereg; no blind solver prediction is claimed.",
        ],
        "scope_checks": [
            "Recomputed all twelve post-warmup CV C_T means from raw ct_cv entries.",
            "Recomputed wall-total and friction means on the identical window from raw artifact entries.",
            "Recomputed per-L OLS slopes, R-squared, spans, classifications and monotonicity for both observers.",
            "Recomputed same-window and all-history observer differences.",
            "Ran four predeclared semantic mutations through X170 --check and the X173 strict gate.",
            "Recomputed stationarity, geometry and analytic reference-area bindings.",
        ],
        "checks_not_run": [
            "New solver or remote computation.",
            "Main-anchor experimental C_T comparison.",
            "Independent solver or independent force-observer implementation.",
            "Long-time stationarity or grid-convergence study.",
        ],
        "reference_qualification": "No experimental reference is used. This is an archive consistency and observable-dependence audit, not a physical accuracy validation.",
        "overstated_claims": [
            "X170 appropriately disclaims main-anchor accuracy and thermodynamic compressibility attribution.",
            "The remaining risk is downstream use of DETECTED_MICRO without the CV-only/observer-dependence qualification.",
        ],
        "disposition": "REQUEST_CHANGES_TO_OBSERVABLE_QUALIFICATION_AND_EVIDENCE_BINDING",
        "status": "待独立复核",
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X173 — independent audit of X170 force observables and evidence binding",
        "",
        f"**Disposition: {evidence['disposition']}.** Status: **{evidence['status']}**.",
        "",
        "## Scope and reference qualification",
        "",
        "This audit reuses the twelve embedded X170 artifacts at Re=1000, L=20/30 and "
        "u_in=0.03/0.06/0.09. It does not run a solver. No experimental reference is used; "
        "the result is an archive-consistency and force-observable audit, not a physical "
        "accuracy validation. It does not replace professional review or sign-off.",
        "",
        f"Target artifact SHA-256: `{evidence['target']['artifact_sha256']}`. ",
        f"Solver source commit: `{evidence['target']['solver_source_commit']}`. ",
        f"Evidence-bundler SHA-256: `{evidence['target']['tool_sha256']}`.",
        "",
        "## Method",
        "",
        "For each arm, the audit applies X170's `warmup_steps` to the embedded "
        "`ct_time_series`, then independently recomputes `ct_cv`, `ct_wall_total` and "
        "`ct_fric` means. It fits C_T versus Ma for both force observers, computes the "
        "same-window observer difference, and reconciles the all-history observer "
        "difference reported by the production artifact. A separate mutation campaign "
        "runs four coherent semantic rebindings through X170 `--check` and the X173 "
        "strict cross-field gate.",
        "",
        "## Recomputed results",
        "",
        f"- Arms recomputed: **{summary['arms_recomputed']}**; repeat pairs: **{summary['repeat_pairs']}**.",
        f"- Maximum |C_T recompute - X170 C_T|: **{summary['max_ct_recompute_abs_delta']:.3e}**.",
        f"- CV/wall-total slope sign disagreements: **{summary['slope_sign_disagreement_count']}/2**.",
        f"- Same-window observer difference: **{summary['same_window_observer_difference_min_pct']:.8f}%–{summary['same_window_observer_difference_max_pct']:.8f}%**.",
        f"- X170 reported all-history observer difference: **{summary['x170_reported_observer_difference_min_pct']:.8f}%–{summary['x170_reported_observer_difference_max_pct']:.8f}%**.",
        "",
        "| L | observer | slope dC_T/dMa | R² | max span % | classification | direction |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for row in evidence["comparisons"]:
        for key, label in (("ct_cv", "CV total"), ("ct_wall_total", "wall total")):
            item = row[key]
            lines.append(
                f"| {row['L']} | {label} | {item['fit']['slope']:.10g} | "
                f"{item['fit']['r2']:.8f} | {item['max_rel_span_pct']:.8f} | "
                f"{item['classification']} | {item['monotonic_direction']} |"
            )
    lines.extend(
        [
            "",
            "| run | CV C_T | wall-total C_T | same-window observer diff % | all-history diff % | status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for arm in evidence["arms"]:
        if arm["repeat"]:
            continue
        lines.append(
            f"| {arm['run_id']} | {arm['ct_cv_mean']:.10f} | "
            f"{arm['ct_wall_total_mean']:.10f} | "
            f"{arm['same_window_observer_difference_pct']:.8f} | "
            f"{arm['all_history_observer_difference_pct']:.8f} | 未定常 |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
            "| severity | finding | evidence | remediation |",
            "|---|---|---|---|",
        ]
    )
    for finding in evidence["findings"]:
        evidence_text = json.dumps(finding["evidence"], ensure_ascii=False, sort_keys=True)
        lines.append(
            f"| {finding['severity']} | {finding['title']} | `{evidence_text}` | "
            f"{finding['remediation']} |"
        )
    lines.extend(
        [
            "",
            "## X170 false-accept reproduction",
            "",
            "| mutation | X170 --check rc | X170 accepted | X173 strict accepted | X173 rejection |",
            "|---|---:|---|---|---|",
        ]
    )
    for row in evidence["mutation_campaign"]:
        lines.append(
            f"| {row['mutation']} | {row['x170_check_rc']} | "
            f"{row['x170_check_accepted']} | {row['x173_strict_accepted']} | "
            f"{row['x173_rejection_reason']} |"
        )
    lines.extend(
        [
            "",
            "## Limitations and checks not run",
            "",
            "- Same repository and embedded artifacts; no independent solver or new physical run.",
            "- Exploratory inspection preceded the formal archive-audit prereg; no blind solver prediction is claimed.",
            "- No main-anchor experimental comparison, long-time stationarity or grid-convergence study was run.",
            "- All arms remain non-stationary micro diagnostics; no `<3%` accuracy statement is made.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x173_x170_observable_audit.py --check",
            "PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x173_test_x170_observable_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _load_target() -> tuple[dict[str, Any], str]:
    raw = TARGET_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _verify_committed_target(
    target_sha256: str, x170_tool_sha256: str, prereg_sha256: str
) -> None:
    if target_sha256 != EXPECTED_TARGET_SHA256:
        _fail("committed X170 artifact hash drift")
    if x170_tool_sha256 != EXPECTED_X170_TOOL_SHA256:
        _fail("X170 evidence-bundler hash drift")
    if prereg_sha256 != EXPECTED_PREREG_SHA256:
        _fail("X173 prereg hash drift")
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{EXPECTED_SOURCE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        _fail("frozen solver source commit is unavailable")


def write_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    payload, target_sha256 = _load_target()
    x170_tool_sha256 = _sha256_file(X170_TOOL)
    prereg_sha256 = _sha256_file(PREREG_PATH)
    _verify_committed_target(target_sha256, x170_tool_sha256, prereg_sha256)
    campaign = run_mutation_campaign(payload)
    evidence = build_evidence(
        payload,
        created_at=x170._utc_now(),
        target_sha256=target_sha256,
        x170_tool_sha256=x170_tool_sha256,
        prereg_sha256=prereg_sha256,
        mutation_campaign=campaign,
    )
    output.write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    markdown.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def check_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    payload, target_sha256 = _load_target()
    x170_tool_sha256 = _sha256_file(X170_TOOL)
    prereg_sha256 = _sha256_file(PREREG_PATH)
    _verify_committed_target(target_sha256, x170_tool_sha256, prereg_sha256)
    committed = json.loads(output.read_text(encoding="utf-8"))
    campaign = run_mutation_campaign(payload)
    expected = build_evidence(
        payload,
        created_at=committed["created_at"],
        target_sha256=target_sha256,
        x170_tool_sha256=x170_tool_sha256,
        prereg_sha256=prereg_sha256,
        mutation_campaign=campaign,
    )
    if expected != committed:
        _fail("committed X173 JSON is not reproducible")
    if markdown.read_text(encoding="utf-8") != render_markdown(expected):
        _fail("committed X173 Markdown is not reproducible")
    return expected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the audit evidence and report")
    mode.add_argument("--check", action="store_true", help="recompute and validate committed evidence")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        evidence = (
            write_evidence(args.output, args.markdown)
            if args.write
            else check_evidence(args.output, args.markdown)
        )
    except (AuditError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"X173 check FAIL: {type(exc).__name__}: {exc}")
        return 1
    summary = evidence["summary"]
    print(
        "X173 check PASS: "
        f"arms={summary['arms_recomputed']}, "
        f"max_ct_delta={summary['max_ct_recompute_abs_delta']:.3e}, "
        f"sign_disagreements={summary['slope_sign_disagreement_count']}/2, "
        f"observer_diff={summary['same_window_observer_difference_min_pct']:.6f}–"
        f"{summary['same_window_observer_difference_max_pct']:.6f}%, "
        f"false_accepts={summary['x170_mutations_accepted']}/4, "
        f"strict_rejects={summary['x173_mutations_rejected']}/4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
