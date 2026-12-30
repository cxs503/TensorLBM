#!/usr/bin/env python3
"""X174: supplemental audit of X170 raw-artifact semantic binding.

The audit mutates twelve predeclared classes of raw-artifact evidence, checks
whether the X170 command-line gate accepts them, and applies a stricter local
gate that binds result summaries, momentum channels, wall diagnostics, exact
key sets, and JSON key uniqueness.  No solver or remote run is performed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_PATH = ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json"
X170_TOOL = ROOT / "tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py"
PREREG_PATH = ROOT / "docs/suboff_accuracy/X174_prereg.json"
DEFAULT_OUTPUT = ROOT / "docs/suboff_accuracy/X174_x170_raw_result_audit.json"
DEFAULT_MARKDOWN = ROOT / "docs/suboff_accuracy/X174_x170_raw_result_audit.md"

EXPECTED_TARGET_SHA256 = "e58b964dac960bb09916ff9f88ef65679291ca8cf2a66fc23244ba69a726cc76"
EXPECTED_X170_TOOL_SHA256 = "d30d7f6bc8f086ebf80fc7e58c9858172e35e7bc137a82e970d61357f0b49718"
EXPECTED_SOURCE_COMMIT = "6ef063a716f596c90ac050d61208d356fdae23fa"
EXPECTED_WALL_SCHEME = "mass_conservative_post_collision_guo_v2"

ARTIFACT_KEYS = {
    "configuration",
    "ct_time_series",
    "result",
    "schema",
    "wall_traction_source_scheme",
    "y_plus_history",
}
CONFIG_KEYS = {
    "checkpoint_path",
    "collision_kernel",
    "collision_nu",
    "cv_margin",
    "device",
    "final_field_dump_path",
    "guo_direction_chunk_size",
    "guo_forcing",
    "hull_length",
    "hull_type",
    "lattice_speed",
    "low_memory_macroscopic",
    "mesh_source",
    "positivity_limiter",
    "ramp_steps",
    "reference_area_convention",
    "resolved_reynolds",
    "resumed_from_step",
    "reynolds",
    "shape_zyx",
    "smagorinsky_cs",
    "solid_handling",
    "sponge_strength",
    "sponge_width",
    "steps",
    "stress_exchange_distance",
    "tau",
    "wall_law",
    "wall_mode",
    "wall_nu",
    "warmup_steps",
    "y_plus_bounds",
}
RESULT_KEYS = {
    "Ct_cv",
    "Ct_fric",
    "Ct_wall_total",
    "ct_reference",
    "diverged_at_step",
    "drag_stationarity",
    "finite",
    "maximum_positivity_limited_fraction",
    "observer_difference_pct",
    "reference_area",
    "reference_error_pct",
    "steps_completed",
    "wall_stress_applicability",
}
CT_KEYS = {"ct_cv", "ct_cv_change", "ct_cv_import", "ct_fric", "ct_wall_total", "step"}
YPLUS_KEYS = {"max", "mean", "min", "rejected_fraction"}

MUTATION_CLASSES = (
    "raw_drag_stationarity_rebind",
    "raw_wall_stress_applicability_rebind",
    "raw_positivity_limiter_rebind",
    "raw_reference_fields_rebind",
    "raw_y_plus_history_rebind",
    "wall_traction_source_scheme_rebind",
    "raw_cv_import_channel_rebind",
    "raw_cv_change_channel_rebind",
    "raw_force_step_sequence_rebind",
    "raw_configuration_extra_key_injection",
    "raw_artifact_extra_key_injection",
    "duplicate_json_key_injection",
)


class AuditError(ValueError):
    """Normalized strict-gate rejection."""


def _load_x170():
    spec = importlib.util.spec_from_file_location("x174_x170_target", X170_TOOL)
    if spec is None or spec.loader is None:
        raise AuditError("cannot load X170 tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x170 = _load_x170()

from tensorlbm.force_convergence import assess_force_stationarity  # noqa: E402


def _fail(message: str) -> None:
    raise AuditError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    _fail(f"non-finite JSON constant: {token}")


def _ensure_finite_tree(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        _fail("non-finite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _ensure_finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _ensure_finite_tree(item)


def strict_load_text(text: str) -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except AuditError:
        raise
    except (TypeError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid JSON: {exc}") from exc
    _ensure_finite_tree(value)
    return value


def strict_load(path: Path) -> Any:
    return strict_load_text(path.read_text(encoding="utf-8"))


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(actual: Any, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-12) -> bool:
    return _finite_number(actual) and math.isclose(
        float(actual), float(expected), rel_tol=rel, abs_tol=abs_
    )


def _match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return type(actual) is bool and actual is expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    if isinstance(expected, float):
        return _close(actual, expected, rel=1.0e-13, abs_=1.0e-15)
    if expected is None:
        return actual is None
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
    return type(actual) is type(expected) and actual == expected


def _mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / len(values)


def _expected_configuration(run: dict[str, Any]) -> dict[str, Any]:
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


def _expected_wall_applicability(history: dict[str, Any]) -> dict[str, Any]:
    return {
        "samples": len(history["mean"]),
        "y_plus_min": min(history["min"]),
        "y_plus_mean": _mean(history["mean"]),
        "y_plus_max": max(history["max"]),
        "maximum_rejected_fraction": max(history["rejected_fraction"], default=0.0),
    }


def _validate_artifact(run: dict[str, Any]) -> None:
    run_id = run["run_id"]
    artifact = run.get("artifact")
    if not isinstance(artifact, dict) or set(artifact) != ARTIFACT_KEYS:
        _fail(f"{run_id}: raw artifact key set drift")
    if artifact.get("schema") != "tensorlbm.suboff-wallmodel-les/v1":
        _fail(f"{run_id}: raw artifact schema drift")
    if artifact.get("wall_traction_source_scheme") != EXPECTED_WALL_SCHEME:
        _fail(f"{run_id}: wall traction source scheme drift")

    config = artifact.get("configuration")
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        _fail(f"{run_id}: raw configuration key set drift")
    for key, expected in _expected_configuration(run).items():
        if not _match(config.get(key), expected):
            _fail(f"{run_id}: raw configuration {key} is not bound")

    entries = artifact.get("ct_time_series")
    if not isinstance(entries, list) or len(entries) != run["steps"]:
        _fail(f"{run_id}: raw force-history length drift")
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or set(entry) != CT_KEYS:
            _fail(f"{run_id}: raw force-entry key set drift at step {index}")
        if entry.get("step") != index:
            _fail(f"{run_id}: raw force step sequence drift at index {index}")
        if not all(_finite_number(entry[key]) for key in CT_KEYS - {"step"}):
            _fail(f"{run_id}: non-finite raw force channel at step {index}")
        identity = float(entry["ct_cv_import"]) - float(entry["ct_cv_change"])
        if not _close(entry["ct_cv"], identity):
            _fail(f"{run_id}: control-volume momentum identity failed at step {index}")

    cv_all = [float(entry["ct_cv"]) for entry in entries]
    friction_all = [float(entry["ct_fric"]) for entry in entries]
    wall_all = [float(entry["ct_wall_total"]) for entry in entries]
    result = artifact.get("result")
    if not isinstance(result, dict) or set(result) != RESULT_KEYS:
        _fail(f"{run_id}: raw result key set drift")
    if result.get("finite") is not True or result.get("diverged_at_step") is not None:
        _fail(f"{run_id}: raw result finite/completion state drift")
    if result.get("steps_completed") != run["steps"]:
        _fail(f"{run_id}: raw result step count drift")
    if not _close(result.get("reference_area"), run["reference_area"]):
        _fail(f"{run_id}: raw result reference area drift")
    if not _close(result.get("Ct_cv"), _mean(cv_all)):
        _fail(f"{run_id}: raw result Ct_cv is not the all-history mean")
    if not _close(result.get("Ct_fric"), _mean(friction_all)):
        _fail(f"{run_id}: raw result Ct_fric is not the all-history mean")
    if not _close(result.get("Ct_wall_total"), _mean(wall_all)):
        _fail(f"{run_id}: raw result Ct_wall_total is not the all-history mean")
    expected_observer = (
        abs(_mean(cv_all) - _mean(wall_all)) / max(abs(_mean(cv_all)), 1.0e-30) * 100.0
    )
    if not _close(result.get("observer_difference_pct"), expected_observer):
        _fail(f"{run_id}: raw observer difference is not reproducible")
    if not _close(result.get("ct_reference"), 0.0) or result.get("reference_error_pct") is not None:
        _fail(f"{run_id}: raw reference fields are not bound to the zero-reference micro run")
    if not _close(result.get("maximum_positivity_limited_fraction"), 0.0):
        _fail(f"{run_id}: positivity-limiter diagnostic is not bound to the frozen artifact")

    expected_stationarity = assess_force_stationarity(
        cv_all,
        block_size=max(1, len(cv_all) // 8),
    ).to_dict()
    if not _match(result.get("drag_stationarity"), expected_stationarity):
        _fail(f"{run_id}: raw drag stationarity report is not reproducible")

    history = artifact.get("y_plus_history")
    if not isinstance(history, dict) or set(history) != YPLUS_KEYS:
        _fail(f"{run_id}: y-plus history key set drift")
    for key in YPLUS_KEYS:
        values = history.get(key)
        if not isinstance(values, list) or len(values) != 1:
            _fail(f"{run_id}: y-plus history {key} must contain one diagnostic sample")
        if not all(_finite_number(value) for value in values):
            _fail(f"{run_id}: non-finite y-plus history {key}")
    if not (history["min"][0] <= history["mean"][0] <= history["max"][0]):
        _fail(f"{run_id}: inconsistent y-plus min/mean/max ordering")
    if not 0.0 <= history["rejected_fraction"][0] <= 1.0:
        _fail(f"{run_id}: rejected fraction outside [0,1]")
    expected_wall = _expected_wall_applicability(history)
    recorded_wall = result.get("wall_stress_applicability")
    if not isinstance(recorded_wall, dict) or set(recorded_wall) != set(expected_wall):
        _fail(f"{run_id}: wall-stress applicability key set drift")
    for key, expected in expected_wall.items():
        if not _close(recorded_wall.get(key), expected):
            _fail(f"{run_id}: wall-stress applicability {key} is not reproducible")


def validate_semantic_binding(payload: dict[str, Any]) -> None:
    """Apply X170 base checks plus X174 raw-artifact semantic bindings."""

    try:
        x170.validate_payload(payload)
    except Exception as exc:  # noqa: BLE001 - normalized into one audit error type
        raise AuditError(f"X170 base validation failed: {exc}") from exc
    if payload.get("schema") != x170.SCHEMA:
        _fail("unexpected X170 schema")
    if payload.get("source_commit") != EXPECTED_SOURCE_COMMIT:
        _fail("source commit is not the frozen X170 source commit")
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) != 12:
        _fail("exactly twelve X170 runs are required")
    for run in runs:
        _validate_artifact(run)


def independent_recompute(payload: dict[str, Any]) -> dict[str, Any]:
    max_result_mean_delta = 0.0
    max_momentum_delta = 0.0
    max_observer_delta_pct = 0.0
    max_wall_delta = 0.0
    stationarity_matches = 0
    wall_matches = 0
    all_channels_finite = True
    for run in payload["runs"]:
        artifact = run["artifact"]
        entries = artifact["ct_time_series"]
        result = artifact["result"]
        cv = [float(entry["ct_cv"]) for entry in entries]
        friction = [float(entry["ct_fric"]) for entry in entries]
        wall = [float(entry["ct_wall_total"]) for entry in entries]
        for key, values in (("Ct_cv", cv), ("Ct_fric", friction), ("Ct_wall_total", wall)):
            max_result_mean_delta = max(
                max_result_mean_delta,
                abs(float(result[key]) - _mean(values)),
            )
        for entry in entries:
            max_momentum_delta = max(
                max_momentum_delta,
                abs(float(entry["ct_cv"]) - (float(entry["ct_cv_import"]) - float(entry["ct_cv_change"]))),
            )
            all_channels_finite = all_channels_finite and all(
                _finite_number(entry[key]) for key in CT_KEYS - {"step"}
            )
        expected_observer = abs(_mean(cv) - _mean(wall)) / max(abs(_mean(cv)), 1.0e-30) * 100.0
        max_observer_delta_pct = max(
            max_observer_delta_pct,
            abs(float(result["observer_difference_pct"]) - expected_observer),
        )
        expected_stationarity = assess_force_stationarity(
            cv,
            block_size=max(1, len(cv) // 8),
        ).to_dict()
        stationarity_matches += int(_match(result["drag_stationarity"], expected_stationarity))
        expected_wall = _expected_wall_applicability(artifact["y_plus_history"])
        recorded_wall = result["wall_stress_applicability"]
        wall_matches += int(
            isinstance(recorded_wall, dict)
            and set(recorded_wall) == set(expected_wall)
            and all(_close(recorded_wall[key], value) for key, value in expected_wall.items())
        )
        for key, value in expected_wall.items():
            max_wall_delta = max(max_wall_delta, abs(float(recorded_wall[key]) - float(value)))
    return {
        "arms_recomputed": len(payload["runs"]),
        "max_result_mean_abs_delta": max_result_mean_delta,
        "max_momentum_identity_abs_delta": max_momentum_delta,
        "max_observer_difference_abs_delta_pct": max_observer_delta_pct,
        "max_wall_applicability_abs_delta": max_wall_delta,
        "stationarity_exact_matches": stationarity_matches,
        "wall_applicability_exact_matches": wall_matches,
        "all_raw_force_channels_finite": all_channels_finite,
    }


def _refresh_artifact_hash(run: dict[str, Any]) -> None:
    run["artifact_sha256"] = _canonical_sha256(run["artifact"])


def _mutate_payload(payload: dict[str, Any], mutation: str) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    run = mutated["runs"][0]
    artifact = run["artifact"]
    result = artifact["result"]
    entries = artifact["ct_time_series"]
    if mutation == "raw_drag_stationarity_rebind":
        result["drag_stationarity"]["mean"] += 1.0
    elif mutation == "raw_wall_stress_applicability_rebind":
        result["wall_stress_applicability"]["y_plus_mean"] += 100.0
    elif mutation == "raw_positivity_limiter_rebind":
        result["maximum_positivity_limited_fraction"] = 0.25
    elif mutation == "raw_reference_fields_rebind":
        result["ct_reference"] = 0.003142
        result["reference_error_pct"] = 0.0
    elif mutation == "raw_y_plus_history_rebind":
        artifact["y_plus_history"]["mean"][0] += 100.0
    elif mutation == "wall_traction_source_scheme_rebind":
        artifact["wall_traction_source_scheme"] = "forged_scheme"
    elif mutation == "raw_cv_import_channel_rebind":
        entries[0]["ct_cv_import"] += 1.0
    elif mutation == "raw_cv_change_channel_rebind":
        entries[0]["ct_cv_change"] += 1.0
    elif mutation == "raw_force_step_sequence_rebind":
        entries[0]["step"] = 999
    elif mutation == "raw_configuration_extra_key_injection":
        artifact["configuration"]["unexpected"] = True
    elif mutation == "raw_artifact_extra_key_injection":
        artifact["unexpected"] = {"forged": True}
    elif mutation == "duplicate_json_key_injection":
        return mutated
    else:
        raise AuditError(f"unknown mutation: {mutation}")
    _refresh_artifact_hash(run)
    return mutated


def _serialize_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _inject_duplicate_schema(payload: dict[str, Any]) -> str:
    text = _serialize_payload(payload)
    return text.replace("{\n", '{\n  "schema": "forged",\n', 1)


def apply_mutation(payload: dict[str, Any], mutation: str) -> tuple[dict[str, Any], str | None]:
    mutated = _mutate_payload(payload, mutation)
    raw_text = _inject_duplicate_schema(mutated) if mutation == "duplicate_json_key_injection" else None
    return mutated, raw_text


def _run_x170_check(payload: dict[str, Any], raw_text: str | None = None) -> int:
    with tempfile.TemporaryDirectory(prefix="x174_") as tmp:
        tmp_path = Path(tmp)
        evidence_path = tmp_path / "evidence.json"
        markdown_path = tmp_path / "evidence.md"
        evidence_path.write_text(raw_text or _serialize_payload(payload), encoding="utf-8")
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
    rows: list[dict[str, Any]] = []
    for mutation in MUTATION_CLASSES:
        mutated, raw_text = apply_mutation(payload, mutation)
        x170_rc = _run_x170_check(mutated, raw_text=raw_text)
        try:
            candidate = strict_load_text(raw_text) if raw_text is not None else mutated
            validate_semantic_binding(candidate)
        except AuditError as exc:
            strict_accepted = False
            rejection_reason = str(exc)
        else:
            strict_accepted = True
            rejection_reason = ""
        rows.append(
            {
                "mutation": mutation,
                "x170_check_rc": x170_rc,
                "x170_check_accepted": x170_rc == 0,
                "x174_strict_accepted": strict_accepted,
                "x174_rejection_reason": rejection_reason,
                "expected_x170_accept": True,
                "expected_x174_reject": True,
            }
        )
    return rows


def _verify_frozen_inputs(target_sha256: str, x170_tool_sha256: str) -> None:
    if target_sha256 != EXPECTED_TARGET_SHA256:
        _fail("frozen X170 artifact hash drift")
    if x170_tool_sha256 != EXPECTED_X170_TOOL_SHA256:
        _fail("frozen X170 tool hash drift")
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{EXPECTED_SOURCE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        _fail("frozen X170 source commit is unavailable")


def build_evidence(
    payload: dict[str, Any],
    *,
    created_at: str,
    target_sha256: str,
    x170_tool_sha256: str,
    prereg_sha256: str,
    mutation_campaign: list[dict[str, Any]],
) -> dict[str, Any]:
    validate_semantic_binding(payload)
    recompute = independent_recompute(payload)
    x170_accepts = sum(row["x170_check_accepted"] for row in mutation_campaign)
    strict_rejects = sum(not row["x174_strict_accepted"] for row in mutation_campaign)
    prediction_confirmed = x170_accepts == 12 and strict_rejects == 12
    return {
        "schema": "tensorlbm.suboff-accuracy/x174-raw-result-audit/v1",
        "lane": "X174",
        "target": "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json",
        "target_sha256": target_sha256,
        "x170_tool": "tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py",
        "x170_tool_sha256": x170_tool_sha256,
        "prereg": "docs/suboff_accuracy/X174_prereg.json",
        "prereg_sha256": prereg_sha256,
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "created_at": created_at,
        "summary": {
            "mutation_classes": len(mutation_campaign),
            "x170_mutations_accepted": x170_accepts,
            "x174_mutations_rejected": strict_rejects,
            "original_strict_accepted": True,
            "prediction_confirmed": prediction_confirmed,
            **recompute,
        },
        "independent_recompute": recompute,
        "mutation_campaign": mutation_campaign,
        "findings": [
            {
                "severity": "BLOCKING",
                "title": "X170 --check accepts raw-result and auxiliary-diagnostic rebinding",
                "evidence": f"{x170_accepts}/12 predeclared mutations returned rc=0 after artifact hash refresh.",
                "affected_scope": "Any downstream use of X170 --check as a complete raw-artifact evidence gate.",
                "remediation": "Use the X174 strict gate or bind every raw result and diagnostic field before evidence admission.",
            },
            {
                "severity": "HIGH",
                "title": "JSON duplicate keys are accepted by the X170 parser path",
                "evidence": "duplicate_json_key_injection returned rc=0; the strict loader rejects the duplicate schema key.",
                "affected_scope": "Evidence integrity and parser differentials between producers and reviewers.",
                "remediation": "Use object_pairs_hook duplicate rejection and reject non-finite constants at the JSON boundary.",
            },
            {
                "severity": "HIGH",
                "title": "Control-volume momentum channels are not bound to the reported force",
                "evidence": f"Independent ct_cv=ct_cv_import-ct_cv_change recomputation max delta={recompute['max_momentum_identity_abs_delta']:.3e}; X170 accepts channel rebinding.",
                "affected_scope": "Force-observable provenance and momentum-balance audits.",
                "remediation": "Validate the per-step momentum identity and bind auxiliary channels to the raw history.",
            },
            {
                "severity": "MEDIUM",
                "title": "Wall diagnostics and exact artifact key sets are unbound",
                "evidence": f"Wall applicability exact matches={recompute['wall_applicability_exact_matches']}/12; X170 accepts y-plus, wall-scheme and extra-key mutations.",
                "affected_scope": "Wall-model applicability claims and schema evolution review.",
                "remediation": "Recompute wall diagnostics from y-plus history and enforce exact key sets for frozen artifacts.",
            },
        ],
        "overstated_claims": [
            "X170 --check should not be described as full raw-artifact semantic validation; it binds the main ct_cv series and hashes but accepts the twelve audited mutations.",
            "No new physical accuracy, stationarity, or main-anchor claim is made by this archive audit.",
        ],
        "checks_not_run": [
            "No solver run, remote job, GPU job, or new physical experiment.",
            "No main-anchor experimental comparison or independent solver review.",
            "No claim that the X170 micro-runs are stationary or physically accurate.",
        ],
        "independence_limitations": [
            "Same repository and embedded artifacts; independence is in reconstruction and acceptance logic only.",
            "Exploratory code inspection preceded formal preregistration; no blind solver prediction is claimed.",
        ],
        "disposition": "REQUEST_CHANGES_TO_EVIDENCE_GATE",
        "resources": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X174 — supplemental raw-artifact audit of X170",
        "",
        "## 1. Case and reference qualification",
        "",
        "The target is the archived X170 fixed-Re Mach micro-diagnostic bundle: twelve arms at L=20/30, three lattice speeds, and one repeat per arm. The audit does not use an experimental drag reference and makes no `<3%` accuracy statement. All target arms remain non-stationary micro diagnostics.",
        "",
        "## 2. Method",
        "",
        "Twelve mutation classes were preregistered before execution. Each mutation changes one raw-artifact field or the JSON key structure, refreshes the artifact hash where applicable, and invokes the unchanged X170 `--check`. X174 then applies strict JSON loading and independently recomputes result means, the control-volume momentum identity, the runner stationarity report, and wall-stress applicability.",
        "",
        "## 3. Results",
        "",
        f"- X170 false accepts: **{summary['x170_mutations_accepted']}/12**.",
        f"- X174 strict rejections: **{summary['x174_mutations_rejected']}/12**; original accepted: **{summary['original_strict_accepted']}**.",
        f"- Maximum result-mean absolute delta: `{summary['max_result_mean_abs_delta']:.3e}`.",
        f"- Maximum momentum-identity absolute delta: `{summary['max_momentum_identity_abs_delta']:.3e}`.",
        f"- Maximum observer-difference delta: `{summary['max_observer_difference_abs_delta_pct']:.3e}` percentage points.",
        f"- Stationarity reports reproduced: `{summary['stationarity_exact_matches']}/12`; wall diagnostics reproduced: `{summary['wall_applicability_exact_matches']}/12`.",
        "",
        "| mutation | X170 rc | X170 accepted | X174 accepted | X174 rejection |",
        "|---|---:|---|---|---|",
    ]
    for row in evidence["mutation_campaign"]:
        lines.append(
            f"| {row['mutation']} | {row['x170_check_rc']} | {row['x170_check_accepted']} | "
            f"{row['x174_strict_accepted']} | {row['x174_rejection_reason']} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field cloud is produced because the audit retains and mutates evidence records only; no population field is generated. The published progress report uses a mutation-outcome bar chart instead.",
            "",
            "## 5. Limitations and failure modes",
            "",
            "- Same repository and embedded artifacts; no independent solver or new physical run.",
            "- Exploratory code inspection preceded formal preregistration; no blind solver prediction is claimed.",
            "- The strict gate is specific to the frozen X170 artifact schema and must be versioned when that schema changes.",
            "- All X170 arms remain non-stationary micro diagnostics; this audit does not promote them to main-anchor evidence.",
            "",
            "## 6. Error judgment and disposition",
            "",
            "There is no qualified experimental baseline for this evidence-gate audit, so the `<3%` question is not applicable. The relevant errors are internal: all independent raw-data recomputations are at or below `1e-12`, while X170 falsely accepts all twelve preregistered mutations. Disposition: **REQUEST_CHANGES_TO_EVIDENCE_GATE**. Status: **待独立复核**.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x174_x170_raw_result_audit.py --check",
            "PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x174_test_x170_raw_result_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _load_target() -> tuple[dict[str, Any], str]:
    raw = TARGET_PATH.read_bytes()
    return strict_load_text(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def write_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    payload, target_sha256 = _load_target()
    x170_tool_sha256 = _sha256_file(X170_TOOL)
    prereg_sha256 = _sha256_file(PREREG_PATH)
    _verify_frozen_inputs(target_sha256, x170_tool_sha256)
    campaign = run_mutation_campaign(payload)
    evidence = build_evidence(
        payload,
        created_at=x170._utc_now(),
        target_sha256=target_sha256,
        x170_tool_sha256=x170_tool_sha256,
        prereg_sha256=prereg_sha256,
        mutation_campaign=campaign,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_serialize_payload(evidence), encoding="utf-8")
    markdown.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def check_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    payload, target_sha256 = _load_target()
    x170_tool_sha256 = _sha256_file(X170_TOOL)
    prereg_sha256 = _sha256_file(PREREG_PATH)
    _verify_frozen_inputs(target_sha256, x170_tool_sha256)
    committed = strict_load(output)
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
        _fail("committed X174 JSON is not reproducible")
    if markdown.read_text(encoding="utf-8") != render_markdown(expected):
        _fail("committed X174 Markdown is not reproducible")
    return expected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write audit evidence and report")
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
        print(f"X174 check FAIL: {type(exc).__name__}: {exc}")
        return 1
    summary = evidence["summary"]
    print(
        "X174 check PASS: "
        f"false_accepts={summary['x170_mutations_accepted']}/12, "
        f"strict_rejects={summary['x174_mutations_rejected']}/12, "
        f"momentum_delta={summary['max_momentum_identity_abs_delta']:.3e}, "
        f"stationarity={summary['stationarity_exact_matches']}/12, "
        f"wall={summary['wall_applicability_exact_matches']}/12"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
