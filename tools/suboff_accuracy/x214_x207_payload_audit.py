"""Residual adversarial audit of the X207 audit-payload validator.

The target validator binds the X200 raw evidence but checks only a subset of
its own audit payload.  This tool replays predeclared single-concept mutations
against that payload gate and provides a cumulative strict companion gate.

No solver trajectory or experimental C_T claim is produced.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tools.suboff_accuracy import x207_audit_x200 as x207

SCHEMA = "suboff-x214-x207-payload-audit/v1"
TARGET_COMMIT = "b000382d0c6eec9a083ca94fbb8f9c97897c3ec1"
EXPECTED_AUDIT_COMMIT = "dafb8e56717f1edb7a0e5f5331672a15c871ac9a"
CANONICAL_PATH = _REPO_ROOT / "docs/suboff_accuracy/X207_x200_adversarial_audit.json"
CANONICAL_FILE_SHA256 = "5b1a27ab2d39fafd1693ea901a4249f9d8547b8d1ee805e0ee389c2103d561f9"
CANONICAL_SEMANTIC_SHA256 = "b306aedaccc1dfd3760827e6bf5e80f79daac9826f7df894c4daa1651fd6fe2b"
X200_SEMANTIC_SHA256 = "fc623bb47ab592626647d41d0fc647de2c6375f85858f526ba588729b71a80b5"
DEFAULT_OUT = _REPO_ROOT / "docs/suboff_accuracy/X214_x207_payload_audit.json"
DEFAULT_MARKDOWN = _REPO_ROOT / "docs/suboff_accuracy/X214_x207_payload_audit.md"

MUTATIONS = (
    ("parity_source_commit", "change L20 recorded source commit"),
    ("parity_Re", "change L20 physical Reynolds number"),
    ("parity_steps", "change L20 physical step count"),
    ("parity_analytic_cb", "change L20 analytic prismatic coefficient"),
    ("parity_force_delta", "forge L20 maximum force difference"),
    ("parity_ct_delta", "forge L20 maximum C_T difference"),
    ("parity_momentum_delta", "forge L20 maximum momentum-delta difference"),
    ("parity_compared_entries", "forge L20 compared population count"),
    ("parity_stationarity_label", "change L20 label to stationary while flag remains false"),
    ("mutation_row_result", "flip one mutation row strict result without changing summary"),
    ("legal_control_row_result", "flip one legal-control row strict result without changing summary"),
    ("parity_wall_negative", "set aggregate parity wall time negative"),
    ("independence_empty", "remove independence limitations"),
    ("checks_not_run_empty", "remove checks-not-run disclosures"),
    ("parity_summary_force", "forge parity-summary maximum force difference"),
    ("canonical_source_commit", "change canonical evidence recorded source commit"),
)

LEGAL_CONTROLS = (
    ("top_level_created_utc", "change only the volatile top-level timestamp"),
    ("parity_L20_wall_s", "change only the positive L20 wall time"),
    ("parity_L30_wall_s", "change only the positive L30 wall time"),
    ("resources_parity_wall_s", "change only the positive aggregate wall time"),
    ("reverse_dict_order", "reverse dictionary insertion order recursively"),
    ("json_whitespace_roundtrip", "round-trip through JSON whitespace"),
)

EXPECTED_LIMITATIONS = [
    "same executor and same geometry helpers as X200",
    "production parity uses the public sparse BFL kernel but the same X200 micro-trajectory",
    "no different-model review has been performed",
]
EXPECTED_CHECKS_NOT_RUN = [
    "long-run stationarity",
    "remote or GPU execution",
    "grid convergence",
    "experimental C_T accuracy",
    "different-model independent review",
]
EXPECTED_SCOPE = "local micro-state parity and static evidence mutation replay; no experimental accuracy claim"
EXPECTED_REFERENCE_NOTE = "No experimental reference is used at Re=1000; parity is diagnostic only."
EXPECTED_STATIONARITY_REASON = "micro-run has fewer than eight complete flow-through blocks"

EXPECTED_CASES = {
    "L20": {
        "L": 20.0,
        "links": 794,
        "compared": 9883800,
        "differing": 2973,
        "area": 126.30594035397053,
        "voxel_cb": 0.9000621537515257,
        "cb_difference_pct": 13.65856216081899,
        "geometry_qualified": False,
        "parameters": {
            "Ma": 0.1,
            "Re": 1000.0,
            "steps": 40,
            "warmup_steps": 10,
            "sample_count": 30,
            "nx": 60,
            "ny": 17,
            "nz": 17,
            "flow_through_steps": 1039.2304845413262,
            "warmup_flowthroughs": 0.009622504486493764,
            "sample_window_fraction": 0.75,
            "complete_flow_through_blocks": 0,
            "dtype": "float32",
            "lattice": "D3Q19",
            "collision": "BGK",
        },
    },
    "L30": {
        "L": 30.0,
        "links": 1530,
        "compared": 32062500,
        "differing": 7319,
        "area": 284.1883657964337,
        "voxel_cb": 0.7862014772548199,
        "cb_difference_pct": 0.7196013063745578,
        "geometry_qualified": True,
        "parameters": {
            "Ma": 0.1,
            "Re": 1000.0,
            "steps": 40,
            "warmup_steps": 10,
            "sample_count": 30,
            "nx": 90,
            "ny": 25,
            "nz": 25,
            "flow_through_steps": 1558.8457268119894,
            "warmup_flowthroughs": 0.006415002990995842,
            "sample_window_fraction": 0.75,
            "complete_flow_through_blocks": 0,
            "dtype": "float32",
            "lattice": "D3Q19",
            "collision": "BGK",
        },
    },
}


class AuditError(ValueError):
    pass


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()


def strict_load_text(text: str) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise AuditError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise AuditError(f"non-finite JSON constant: {value}")

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant)


def strict_load(path: Path) -> Any:
    return strict_load_text(path.read_text(encoding="utf-8"))


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_dict_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def _semantic_hash(payload: dict[str, Any]) -> str:
    normalized = copy.deepcopy(payload)
    normalized.pop("created_utc", None)
    for key in ("L20", "L30"):
        normalized.get("parity", {}).get(key, {}).pop("wall_s", None)
    normalized.get("resources", {}).pop("parity_wall_s", None)
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _typed_equal(actual: Any, expected: Any) -> bool:
    return type(actual) is type(expected) and actual == expected


def _close(actual: Any, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-12) -> bool:
    return _is_number(actual) and math.isclose(float(actual), expected, rel_tol=rel, abs_tol=abs_)


def _require(condition: bool, errors: list[str], code: str) -> None:
    if not condition:
        errors.append(code)


def _strict_invariant_errors(payload: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload_not_object"]
    if payload.get("schema") != x207.SCHEMA:
        errors.append("schema")
    if payload.get("target_commit") != x207.TARGET_COMMIT:
        errors.append("target_commit")
    if payload.get("audit_commit") != EXPECTED_AUDIT_COMMIT:
        errors.append("audit_commit")
    if payload.get("scope") != EXPECTED_SCOPE:
        errors.append("scope")
    if payload.get("independence_limitations") != EXPECTED_LIMITATIONS:
        errors.append("independence_limitations")
    if payload.get("checks_not_run") != EXPECTED_CHECKS_NOT_RUN:
        errors.append("checks_not_run")
    canonical = payload.get("canonical_evidence", {})
    expected_canonical = {
        "path": "docs/suboff_accuracy/X200_bfl_observer_audit.json",
        "semantic_sha256": X200_SEMANTIC_SHA256,
        "recorded_source_commit": "aeba3976a918c251bd9131f4de6e3d11d42dd183",
    }
    if canonical != expected_canonical:
        errors.append("canonical_evidence")

    parity = payload.get("parity", {})
    if not isinstance(parity, dict) or set(parity) != {"L20", "L30"}:
        errors.append("parity_case_set")
        parity = parity if isinstance(parity, dict) else {}
    current_sources = x207._source_hashes()
    for key, expected in EXPECTED_CASES.items():
        case = parity.get(key, {})
        prefix = f"parity:{key}"
        if not isinstance(case, dict):
            errors.append(f"{prefix}:not_object")
            continue
        if not _typed_equal(case.get("L"), expected["L"]):
            errors.append(f"{prefix}:L")
        if case.get("source_commit") != EXPECTED_AUDIT_COMMIT:
            errors.append(f"{prefix}:source_commit")
        if case.get("source_sha256") != current_sources:
            errors.append(f"{prefix}:source_sha256")
        params = case.get("parameters", {})
        if not isinstance(params, dict):
            errors.append(f"{prefix}:parameters_not_object")
            params = {}
        for name, value in expected["parameters"].items():
            if not _typed_equal(params.get(name), value):
                errors.append(f"{prefix}:parameters:{name}")
        geometry = case.get("geometry", {})
        if not isinstance(geometry, dict):
            errors.append(f"{prefix}:geometry_not_object")
            geometry = {}
        if not _close(geometry.get("analytic_prismatic_coefficient"), 0.7919):
            errors.append(f"{prefix}:analytic_cb")
        if not _close(geometry.get("analytic_wetted_area_lu2"), expected["area"]):
            errors.append(f"{prefix}:analytic_area")
        if not _close(geometry.get("voxel_prismatic_coefficient"), expected["voxel_cb"]):
            errors.append(f"{prefix}:voxel_cb")
        if not _close(geometry.get("voxel_cb_relative_difference_pct"), expected["cb_difference_pct"]):
            errors.append(f"{prefix}:cb_difference_pct")
        if geometry.get("geometry_qualified") is not expected["geometry_qualified"]:
            errors.append(f"{prefix}:geometry_qualified")
        diagnostics = geometry.get("local_bfl_diagnostics", {})
        if not isinstance(diagnostics, dict) or diagnostics.get("boundary_link_count") != expected["links"]:
            errors.append(f"{prefix}:bfl_link_count")
        links = case.get("link_comparison", {})
        if not isinstance(links, dict):
            errors.append(f"{prefix}:links_not_object")
            links = {}
        for name in ("local_link_count", "production_link_count"):
            if links.get(name) != expected["links"]:
                errors.append(f"{prefix}:{name}")
        for name in ("symmetric_difference", "missing_in_local", "extra_in_local", "q_mismatch_count"):
            if links.get(name) != 0:
                errors.append(f"{prefix}:{name}")
        if links.get("link_set_identical") is not True:
            errors.append(f"{prefix}:link_set_identical")
        for name in ("missing_examples", "extra_examples", "q_mismatch_examples"):
            if links.get(name) != []:
                errors.append(f"{prefix}:{name}")
        metrics = case.get("parity", {})
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}:metrics_not_object")
            metrics = {}
        for name in (
            "compared_population_entries",
            "differing_population_entries",
            "max_abs_population_difference",
            "max_relative_population_difference_abs_floor_1e-6",
            "max_abs_force_difference",
            "max_abs_C_T_difference",
            "max_abs_momentum_delta_difference",
        ):
            if not _is_number(metrics.get(name)) or float(metrics[name]) < 0.0:
                errors.append(f"{prefix}:metric:{name}")
        if metrics.get("compared_population_entries") != expected["compared"]:
            errors.append(f"{prefix}:compared_population_entries")
        if metrics.get("differing_population_entries") != expected["differing"]:
            errors.append(f"{prefix}:differing_population_entries")
        if metrics.get("bitwise_identical_all_samples") is not False:
            errors.append(f"{prefix}:bitwise_identical")
        for name in (
            "max_abs_population_difference",
            "max_relative_population_difference_abs_floor_1e-6",
            "max_abs_force_difference",
            "max_abs_C_T_difference",
            "max_abs_momentum_delta_difference",
        ):
            if _is_number(metrics.get(name)) and float(metrics[name]) > 1.0e-5:
                errors.append(f"{prefix}:metric_tolerance:{name}")
        stationarity = case.get("stationarity", {})
        if stationarity != {
            "label": "未定常",
            "reason": EXPECTED_STATIONARITY_REASON,
            "stationary": False,
        }:
            errors.append(f"{prefix}:stationarity")
        if case.get("physical_C_T_claim") is not False:
            errors.append(f"{prefix}:physical_C_T_claim")
        if case.get("reference_note") != EXPECTED_REFERENCE_NOTE:
            errors.append(f"{prefix}:reference_note")
        if not _is_number(case.get("wall_s")) or float(case["wall_s"]) <= 0.0:
            errors.append(f"{prefix}:wall_s")

    summary = payload.get("parity_summary", {})
    if not isinstance(summary, dict):
        errors.append("parity_summary_not_object")
        summary = {}
    if summary.get("link_sets_identical") is not True or summary.get("bitwise_identical") is not False:
        errors.append("parity_summary:identity")
    if summary.get("within_preregistered_tolerance") is not True:
        errors.append("parity_summary:tolerance")
    for name in (
        "max_abs_population_difference",
        "max_relative_population_difference_abs_floor_1e-6",
        "max_abs_force_difference",
    ):
        if not _is_number(summary.get(name)) or float(summary[name]) < 0.0:
            errors.append(f"parity_summary:{name}")
    if all(isinstance(parity.get(key), dict) for key in ("L20", "L30")):
        for name in (
            "max_abs_population_difference",
            "max_relative_population_difference_abs_floor_1e-6",
            "max_abs_force_difference",
        ):
            values = [parity[key].get("parity", {}).get(name) for key in ("L20", "L30")]
            if all(_is_number(value) for value in values) and not _close(summary.get(name), max(values)):
                errors.append(f"parity_summary:recompute:{name}")

    replay = payload.get("mutation_replay", {})
    if not isinstance(replay, dict):
        errors.append("mutation_replay_not_object")
        replay = {}
    if replay.get("canonical_semantic_sha256") != X200_SEMANTIC_SHA256:
        errors.append("mutation_replay:canonical_semantic_sha256")
    if replay.get("old_canonical_errors") != [] or replay.get("strict_canonical_errors") != []:
        errors.append("mutation_replay:canonical_errors")
    mutation_rows = replay.get("mutations", [])
    legal_rows = replay.get("legal_controls", [])
    if not isinstance(mutation_rows, list) or len(mutation_rows) != len(MUTATIONS):
        errors.append("mutation_replay:mutation_row_count")
        mutation_rows = []
    if not isinstance(legal_rows, list) or len(legal_rows) != len(LEGAL_CONTROLS):
        errors.append("mutation_replay:legal_row_count")
        legal_rows = []
    for row, (mutation_id, description) in zip(mutation_rows, x207.MUTATIONS):
        if not isinstance(row, dict):
            errors.append(f"mutation_row:{mutation_id}:not_object")
            continue
        if row.get("id") != mutation_id:
            errors.append(f"mutation_row:{mutation_id}:identity")
        if row.get("old_accepted") is not True or row.get("old_errors") != []:
            errors.append(f"mutation_row:{mutation_id}:old_result")
        if row.get("strict_accepted") is not False:
            errors.append(f"mutation_row:{mutation_id}:strict_result")
        if not isinstance(row.get("strict_errors"), list) or not row["strict_errors"]:
            errors.append(f"mutation_row:{mutation_id}:strict_errors")
    for row, (control_id, description) in zip(legal_rows, x207.LEGAL_CONTROLS):
        if not isinstance(row, dict):
            errors.append(f"legal_row:{control_id}:not_object")
            continue
        if row.get("id") != control_id:
            errors.append(f"legal_row:{control_id}:identity")
        if row.get("old_accepted") is not True or row.get("old_errors") != []:
            errors.append(f"legal_row:{control_id}:old_result")
        if row.get("strict_accepted") is not True or row.get("strict_errors") != []:
            errors.append(f"legal_row:{control_id}:strict_result")
    expected_summary = {
        "n_mutations": 16,
        "old_false_accepts": sum(isinstance(row, dict) and row.get("old_accepted") is True for row in mutation_rows),
        "strict_rejections": sum(isinstance(row, dict) and row.get("strict_accepted") is False for row in mutation_rows),
        "n_legal_controls": 6,
        "old_legal_accepts": sum(isinstance(row, dict) and row.get("old_accepted") is True for row in legal_rows),
        "strict_legal_accepts": sum(isinstance(row, dict) and row.get("strict_accepted") is True for row in legal_rows),
    }
    if replay.get("summary") != expected_summary:
        errors.append("mutation_replay:summary")

    resources = payload.get("resources", {})
    if not isinstance(resources, dict):
        errors.append("resources_not_object")
        resources = {}
    if not _typed_equal(resources.get("remote_jobs"), 0):
        errors.append("resources:remote_jobs")
    if not _typed_equal(resources.get("gpu_jobs"), 0):
        errors.append("resources:gpu_jobs")
    if not _typed_equal(resources.get("node_hours"), 0.0):
        errors.append("resources:node_hours")
    if not _is_number(resources.get("parity_wall_s")) or float(resources["parity_wall_s"]) <= 0.0:
        errors.append("resources:parity_wall_s")
    return errors


def strict_validate_payload(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return ["payload_not_object"]
    try:
        errors = _strict_invariant_errors(payload)
        digest = _semantic_hash(payload)
    except (AuditError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        errors.append(f"evaluation_error:{type(exc).__name__}")
    else:
        if digest != CANONICAL_SEMANTIC_SHA256:
            errors.append("canonical_semantic_sha256")
    return sorted(set(errors))


def _mutate_payload(payload: dict[str, Any], mutation_id: str) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    case = mutated["parity"]["L20"]
    if mutation_id == "parity_source_commit":
        case["source_commit"] = "0" * 40
    elif mutation_id == "parity_Re":
        case["parameters"]["Re"] = 2000.0
    elif mutation_id == "parity_steps":
        case["parameters"]["steps"] = 41
    elif mutation_id == "parity_analytic_cb":
        case["geometry"]["analytic_prismatic_coefficient"] += 0.01
    elif mutation_id == "parity_force_delta":
        case["parity"]["max_abs_force_difference"] = 1.0
    elif mutation_id == "parity_ct_delta":
        case["parity"]["max_abs_C_T_difference"] = 1.0
    elif mutation_id == "parity_momentum_delta":
        case["parity"]["max_abs_momentum_delta_difference"] = 1.0
    elif mutation_id == "parity_compared_entries":
        case["parity"]["compared_population_entries"] = 0
    elif mutation_id == "parity_stationarity_label":
        case["stationarity"]["label"] = "定常"
    elif mutation_id == "mutation_row_result":
        mutated["mutation_replay"]["mutations"][0]["strict_accepted"] = True
    elif mutation_id == "legal_control_row_result":
        mutated["mutation_replay"]["legal_controls"][0]["strict_accepted"] = False
    elif mutation_id == "parity_wall_negative":
        mutated["resources"]["parity_wall_s"] = -1.0
    elif mutation_id == "independence_empty":
        mutated["independence_limitations"] = []
    elif mutation_id == "checks_not_run_empty":
        mutated["checks_not_run"] = []
    elif mutation_id == "parity_summary_force":
        mutated["parity_summary"]["max_abs_force_difference"] = 1.0
    elif mutation_id == "canonical_source_commit":
        mutated["canonical_evidence"]["recorded_source_commit"] = "0" * 40
    else:
        raise KeyError(mutation_id)
    return mutated


def _legal_control(payload: dict[str, Any], control_id: str) -> dict[str, Any]:
    controlled = copy.deepcopy(payload)
    if control_id == "top_level_created_utc":
        controlled["created_utc"] = "2030-01-01T00:00:00+00:00"
    elif control_id == "parity_L20_wall_s":
        controlled["parity"]["L20"]["wall_s"] *= 1.01
    elif control_id == "parity_L30_wall_s":
        controlled["parity"]["L30"]["wall_s"] *= 1.02
    elif control_id == "resources_parity_wall_s":
        controlled["resources"]["parity_wall_s"] *= 1.03
    elif control_id == "reverse_dict_order":
        controlled = _reverse_dict_order(controlled)
    elif control_id == "json_whitespace_roundtrip":
        controlled = json.loads(json.dumps(controlled, ensure_ascii=False))
    else:
        raise KeyError(control_id)
    return controlled


def _old_validate(payload: dict[str, Any]) -> list[str]:
    try:
        return x207.validate_audit(payload)
    except Exception as exc:  # record the public failure class, never hide it
        return [f"raised:{type(exc).__name__}"]


def replay_mutations(canonical: dict[str, Any]) -> dict[str, Any]:
    old_canonical = _old_validate(canonical)
    strict_canonical = strict_validate_payload(canonical)
    mutation_rows = []
    for mutation_id, description in MUTATIONS:
        mutated = _mutate_payload(canonical, mutation_id)
        old_errors = _old_validate(mutated)
        strict_errors = strict_validate_payload(mutated)
        mutation_rows.append(
            {
                "id": mutation_id,
                "description": description,
                "old_accepted": old_errors == [],
                "old_errors": old_errors,
                "strict_accepted": strict_errors == [],
                "strict_errors": strict_errors,
            }
        )
    legal_rows = []
    for control_id, description in LEGAL_CONTROLS:
        controlled = _legal_control(canonical, control_id)
        old_errors = _old_validate(controlled)
        strict_errors = strict_validate_payload(controlled)
        legal_rows.append(
            {
                "id": control_id,
                "description": description,
                "old_accepted": old_errors == [],
                "old_errors": old_errors,
                "strict_accepted": strict_errors == [],
                "strict_errors": strict_errors,
            }
        )
    return {
        "canonical_semantic_sha256": _semantic_hash(canonical),
        "old_canonical_errors": old_canonical,
        "strict_canonical_errors": strict_canonical,
        "mutations": mutation_rows,
        "legal_controls": legal_rows,
        "summary": {
            "n_mutations": len(mutation_rows),
            "old_false_accepts": sum(row["old_accepted"] for row in mutation_rows),
            "strict_rejections": sum(not row["strict_accepted"] for row in mutation_rows),
            "n_legal_controls": len(legal_rows),
            "old_legal_accepts": sum(row["old_accepted"] for row in legal_rows),
            "strict_legal_accepts": sum(row["strict_accepted"] for row in legal_rows),
        },
    }


def run_audit() -> dict[str, Any]:
    canonical = strict_load(CANONICAL_PATH)
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "target_commit": TARGET_COMMIT,
        "audit_commit": _git_commit(),
        "canonical_artifact": {
            "path": "docs/suboff_accuracy/X207_x200_adversarial_audit.json",
            "file_sha256": _sha256_file(CANONICAL_PATH),
            "semantic_sha256": _semantic_hash(canonical),
        },
        "source_sha256": {
            "x214_audit_tool": _sha256_file(Path(__file__)),
            "x207_audit_tool": _sha256_file(_REPO_ROOT / "tools/suboff_accuracy/x207_audit_x200.py"),
        },
        "scope": "static audit-payload mutation replay; no solver steps or experimental accuracy claim",
        "independence_limitations": [
            "same repository and executor as X207",
            "no physical solver replay or different-model review",
            "legal wall-time controls are metadata-only and are not physical evidence repairs",
        ],
        "mutation_replay": replay_mutations(canonical),
        "resources": {"remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0, "solver_steps": 0},
        "checks_not_run": [
            "physical solver replay",
            "long-run stationarity",
            "grid convergence",
            "experimental C_T accuracy",
            "different-model independent review",
        ],
    }


def validate_audit_evidence(payload: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload_not_object"]
    if payload.get("schema") != SCHEMA:
        errors.append("schema")
    if payload.get("target_commit") != TARGET_COMMIT:
        errors.append("target_commit")
    artifact = payload.get("canonical_artifact", {})
    if artifact != {
        "path": "docs/suboff_accuracy/X207_x200_adversarial_audit.json",
        "file_sha256": CANONICAL_FILE_SHA256,
        "semantic_sha256": CANONICAL_SEMANTIC_SHA256,
    }:
        errors.append("canonical_artifact")
    sources = payload.get("source_sha256", {})
    if sources.get("x207_audit_tool") != _sha256_file(_REPO_ROOT / "tools/suboff_accuracy/x207_audit_x200.py"):
        errors.append("source_sha256:x207")
    if sources.get("x214_audit_tool") != _sha256_file(Path(__file__)):
        errors.append("source_sha256:x214")
    replay = payload.get("mutation_replay", {})
    summary = replay.get("summary", {}) if isinstance(replay, dict) else {}
    expected = {
        "n_mutations": 16,
        "old_false_accepts": 16,
        "strict_rejections": 16,
        "n_legal_controls": 6,
        "old_legal_accepts": 6,
        "strict_legal_accepts": 6,
    }
    if summary != expected:
        errors.append("mutation_summary")
    if not isinstance(replay, dict) or replay.get("old_canonical_errors") != [] or replay.get("strict_canonical_errors") != []:
        errors.append("canonical_gate_errors")
    rows = replay.get("mutations", []) if isinstance(replay, dict) else []
    controls = replay.get("legal_controls", []) if isinstance(replay, dict) else []
    if len(rows) != 16 or any(row.get("old_accepted") is not True or row.get("strict_accepted") is not False for row in rows):
        errors.append("mutation_rows")
    if len(controls) != 6 or any(row.get("old_accepted") is not True or row.get("strict_accepted") is not True for row in controls):
        errors.append("legal_control_rows")
    resources = payload.get("resources", {})
    if resources != {"remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0, "solver_steps": 0}:
        errors.append("resources")
    return sorted(set(errors))


def _markdown(payload: dict[str, Any]) -> str:
    replay = payload["mutation_replay"]
    summary = replay["summary"]
    rows = []
    for row in replay["mutations"]:
        first_error = row["strict_errors"][0] if row["strict_errors"] else "none"
        rows.append(f"| {row['id']} | {row['old_accepted']} | {row['strict_accepted']} | {first_error} |")
    control_rows = [
        f"| {row['id']} | {row['old_accepted']} | {row['strict_accepted']} |"
        for row in replay["legal_controls"]
    ]
    return f"""# X214 residual adversarial audit of the X207 payload gate

## Scope and independence

Reviewed target commit: `{TARGET_COMMIT}`.  The audit reconstructs the public
`validate_audit` execution path and mutates only the frozen X207 audit payload.
It does not rerun a physical trajectory.  Independence is limited by the same
repository, executor, and source context; different-model review remains
`not_run`.

## Findings

1. **HIGH — audit-payload fail-open.** `X207.validate_audit` accepted
   **{summary['old_false_accepts']}/{summary['n_mutations']}** predeclared
   single-concept mutations.  The unchecked fields include source identity,
   physical parameters, force/C_T/momentum difference summaries, stationarity
   labels, mutation-row results, independence disclosures, and resource accounting.
2. **HIGH — row summaries are not bound to row contents.**  The validator checks
   mutation/control row counts and aggregate counts but not each row's result, so
   a row can be flipped while the summary remains unchanged.
3. **MEDIUM — non-scientific metadata policy is implicit.**  Positive wall times
   are treated as volatile legal controls, while negative aggregate wall time is
   rejected by the cumulative gate.

## Mutation replay

| mutation | X207 accepted | X214 accepted | first X214 rejection |
|---|---:|---:|---|
{chr(10).join(rows)}

The X214 cumulative gate rejected **{summary['strict_rejections']}/{summary['n_mutations']}**
mutations and accepted the canonical payload plus
**{summary['strict_legal_accepts']}/{summary['n_legal_controls']}** legal controls.

| legal control | X207 accepted | X214 accepted |
|---|---:|---:|
{chr(10).join(control_rows)}

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x214_x207_payload_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x214_test_x207_payload_audit.py
```

## Checks not run and disposition

Physical solver replay, long-run stationarity, grid convergence, experimental
C_T accuracy, and different-model independent review were not run.  All target
states remain diagnostic and **未定常**.  Disposition: **request changes to the
X207 payload gate before its audit artifact is reused as BFL evidence**; the
X214 companion gate is pending independent review.
"""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X214 residual audit of the X207 payload gate")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        payload = strict_load(args.out)
        errors = validate_audit_evidence(payload)
        print(json.dumps({"status": "OK" if not errors else "FAIL", "errors": errors}, ensure_ascii=False))
        return 0 if not errors else 1
    payload = run_audit()
    _write_json(args.out, payload)
    args.markdown.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps({"status": "OK", "summary": payload["mutation_replay"]["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
