#!/usr/bin/env python3
"""X235: residual audit of X231 merged-artifact output binding.

The audit starts from the archived real four-sample resume evidence, applies
predeclared mutations to the claimed merged artifact, and compares X231's
validator with a cumulative strict validator.  It performs no solver steps.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x231_resume_merge_guard as x231

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x235/x231-output-binding-audit/v1"
TARGET_COMMIT = "f0152e4d45a8b106c2ae3731c2c4593e3a723e56"
X231_EVIDENCE = Path("docs/suboff_accuracy/X231_resume_merge_audit.json")
PREREG = Path("docs/suboff_accuracy/X235_prereg.json")
EVIDENCE = Path("docs/suboff_accuracy/X235_x231_output_binding_audit.json")
SOURCE_FILES = (
    "tools/suboff_accuracy/x231_resume_merge_guard.py",
    "tools/suboff_accuracy/x231_test_resume_merge_guard.py",
    "docs/suboff_accuracy/X231_resume_merge_audit.json",
    "docs/suboff_accuracy/X231_resume_merge_audit.md",
    "docs/suboff_accuracy/X235_prereg.json",
    "tools/suboff_accuracy/x235_x231_output_binding_audit.py",
    "tools/suboff_accuracy/x235_test_x231_output_binding_audit.py",
)
MUTATION_NAMES = (
    "reference_area_scale",
    "reference_area_bool",
    "reference_area_string",
    "warmup_steps_shift",
    "warmup_steps_bool",
    "resumed_from_step_shift",
    "resumed_from_step_null",
    "chunks_cleared",
    "chunks_count_tampered",
    "result_extra_approval",
    "config_extra_verification",
    "meta_extra_stationarity",
)
CONTROL_NAMES = (
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "one_then_three_chunks",
    "benign_audit_note",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _strict_json_equal(left: Any, right: Any, path: str = "$") -> list[str]:
    """Type- and key-exact JSON equality with path-specific diagnostics."""
    if type(left) is not type(right):
        return [f"{path}: type {type(left).__name__} != {type(right).__name__}"]
    if isinstance(left, float):
        if not math.isfinite(left) or left != right:
            return [f"{path}: float values differ"]
        return []
    if isinstance(left, dict):
        errors: list[str] = []
        missing = sorted(set(right) - set(left))
        extra = sorted(set(left) - set(right))
        errors.extend(f"{path}.{key}: missing" for key in missing)
        errors.extend(f"{path}.{key}: unbound extra key" for key in extra)
        for key in sorted(set(left) & set(right)):
            errors.extend(_strict_json_equal(left[key], right[key], f"{path}.{key}"))
        return errors
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path}: length {len(left)} != {len(right)}"]
        errors = []
        for index, (a, b) in enumerate(zip(left, right)):
            errors.extend(_strict_json_equal(a, b, f"{path}[{index}]"))
        return errors
    return [] if left == right else [f"{path}: values differ"]


def _json_normalize(value: Any) -> Any:
    """Normalize tuples produced by scientific helpers to JSON arrays."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _critical_contract_errors(artifact: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    required = {
        "schema",
        "wall_traction_source_scheme",
        "benchmark_meta",
        "configuration",
        "result",
        "ct_time_series",
    }
    for key in sorted(required - set(artifact)):
        errors.append(f"{label}.{key}: missing")
    for key in ("schema", "wall_traction_source_scheme"):
        value = artifact.get(key)
        if not isinstance(value, str) or not value:
            errors.append(f"{label}.{key}: must be a non-empty string")
    meta = artifact.get("benchmark_meta")
    config = artifact.get("configuration")
    result = artifact.get("result")
    if not isinstance(meta, dict):
        errors.append(f"{label}.benchmark_meta: must be an object")
    if not isinstance(config, dict):
        errors.append(f"{label}.configuration: must be an object")
    if not isinstance(result, dict):
        errors.append(f"{label}.result: must be an object")
        return errors
    area = result.get("reference_area")
    if isinstance(area, bool) or not isinstance(area, (int, float)):
        errors.append(f"{label}.result.reference_area: must be numeric")
    elif not math.isfinite(float(area)) or area <= 0.0:
        errors.append(f"{label}.result.reference_area: must be positive and finite")
    reference = result.get("ct_reference")
    if isinstance(reference, bool) or not isinstance(reference, (int, float)):
        errors.append(f"{label}.result.ct_reference: must be numeric")
    elif not math.isfinite(float(reference)) or reference < 0.0:
        errors.append(f"{label}.result.ct_reference: must be non-negative and finite")
    if isinstance(config, dict):
        warmup = config.get("warmup_steps")
        if type(warmup) is not int or warmup < 0:
            errors.append(f"{label}.configuration.warmup_steps: must be a non-negative integer")
        resumed = config.get("resumed_from_step")
        if resumed is not None and (type(resumed) is not int or resumed < 0):
            errors.append(
                f"{label}.configuration.resumed_from_step: must be null or a non-negative integer"
            )
    if isinstance(meta, dict):
        for key in ("steps", "n_series_samples"):
            value = meta.get(key)
            if type(value) is not int or value <= 0:
                errors.append(f"{label}.benchmark_meta.{key}: must be a positive integer")
        chunks = meta.get("chunks")
        if not isinstance(chunks, list):
            errors.append(f"{label}.benchmark_meta.chunks: must be a list")
        else:
            for index, chunk in enumerate(chunks):
                if not isinstance(chunk, dict):
                    errors.append(f"{label}.benchmark_meta.chunks[{index}]: must be an object")
                    continue
                for key in ("n_series", "steps"):
                    value = chunk.get(key)
                    if type(value) is not int or value <= 0:
                        errors.append(
                            f"{label}.benchmark_meta.chunks[{index}].{key}: must be a positive integer"
                        )
                resumed = chunk.get("resumed_from_step")
                if resumed is not None and (type(resumed) is not int or resumed < 0):
                    errors.append(
                        f"{label}.benchmark_meta.chunks[{index}].resumed_from_step: invalid"
                    )
    return errors


def strict_validate_merged_artifact(
    previous: dict[str, Any],
    current: dict[str, Any],
    merged: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> list[str]:
    """Cumulative X231 validation plus complete output binding."""
    errors = x231.validate_merged_artifact(
        previous, current, merged, current_meta, current_config
    )
    if errors:
        return errors
    try:
        expected, _ = x231.merge_resume_artifacts(
            previous, current, current_meta, current_config
        )
    except ValueError as exc:
        return [str(exc)]
    errors.extend(_critical_contract_errors(current, "current"))
    errors.extend(_critical_contract_errors(merged, "merged"))
    errors.extend(
        _strict_json_equal(_json_normalize(merged), _json_normalize(expected), "merged")
    )
    return list(dict.fromkeys(errors))


def _load_inputs() -> dict[str, Any]:
    archived = json.loads((ROOT / X231_EVIDENCE).read_text(encoding="utf-8"))
    same = _mapping(archived.get("inputs"), "X231 inputs").get("same_resume")
    same = _mapping(same, "X231 inputs.same_resume")
    return {
        "previous": copy.deepcopy(_mapping(same.get("previous"), "same_resume.previous")),
        "raw_current": copy.deepcopy(
            _mapping(same.get("raw_current"), "same_resume.raw_current")
        ),
        "production": copy.deepcopy(
            _mapping(same.get("production"), "same_resume.production")
        ),
    }


def _safe_merge(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged, _ = x231.merge_resume_artifacts(previous, current)
    return merged


def _get_path(value: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        value = value[key]
    return value


def _set_path(value: Any, path: tuple[Any, ...], new_value: Any) -> None:
    parent = _get_path(value, path[:-1])
    parent[path[-1]] = new_value


def _mutate(base: dict[str, Any], name: str) -> tuple[dict[str, Any], tuple[Any, ...], Any, Any]:
    mutated = copy.deepcopy(base)
    if name == "reference_area_scale":
        path = ("result", "reference_area")
        before = _get_path(mutated, path)
        after = before * 2.0
    elif name == "reference_area_bool":
        path = ("result", "reference_area")
        before = _get_path(mutated, path)
        after = True
    elif name == "reference_area_string":
        path = ("result", "reference_area")
        before = _get_path(mutated, path)
        after = str(before)
    elif name == "warmup_steps_shift":
        path = ("configuration", "warmup_steps")
        before = _get_path(mutated, path)
        after = before + 1
    elif name == "warmup_steps_bool":
        path = ("configuration", "warmup_steps")
        before = _get_path(mutated, path)
        after = True
    elif name == "resumed_from_step_shift":
        path = ("configuration", "resumed_from_step")
        before = _get_path(mutated, path)
        after = before - 1
    elif name == "resumed_from_step_null":
        path = ("configuration", "resumed_from_step")
        before = _get_path(mutated, path)
        after = None
    elif name == "chunks_cleared":
        path = ("benchmark_meta", "chunks")
        before = _get_path(mutated, path)
        after = []
    elif name == "chunks_count_tampered":
        path = ("benchmark_meta", "chunks", 0, "n_series")
        before = _get_path(mutated, path)
        after = 4
    elif name == "result_extra_approval":
        path = ("result", "engineering_approved")
        before = None
        after = True
    elif name == "config_extra_verification":
        path = ("configuration", "wall_model_verified")
        before = None
        after = True
    elif name == "meta_extra_stationarity":
        path = ("benchmark_meta", "stationarity_status")
        before = None
        after = "PASS"
    else:  # pragma: no cover - defensive guard
        raise ValueError(f"unknown mutation: {name}")
    _set_path(mutated, path, after)
    return mutated, path, before, after


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _control_cases(inputs: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    previous = inputs["previous"]
    raw_current = inputs["raw_current"]
    production = inputs["production"]
    canonical = _safe_merge(previous, raw_current)
    one_previous = copy.deepcopy(previous)
    one_previous["ct_time_series"] = copy.deepcopy(previous["ct_time_series"][:1])
    three_current = copy.deepcopy(production)
    three_current["ct_time_series"] = copy.deepcopy(production["ct_time_series"][1:])
    benign_current = copy.deepcopy(raw_current)
    benign_current["benchmark_meta"]["audit_note"] = "legal non-physics metadata"
    return [
        ("canonical_safe_merge", previous, raw_current, canonical),
        (
            "json_roundtrip",
            previous,
            raw_current,
            json.loads(json.dumps(canonical)),
        ),
        (
            "reordered_keys",
            _reverse_mapping_order(previous),
            _reverse_mapping_order(raw_current),
            _reverse_mapping_order(canonical),
        ),
        (
            "runner_carried_prefix",
            previous,
            production,
            _safe_merge(previous, production),
        ),
        (
            "one_then_three_chunks",
            one_previous,
            three_current,
            _safe_merge(one_previous, three_current),
        ),
        (
            "benign_audit_note",
            previous,
            benign_current,
            _safe_merge(previous, benign_current),
        ),
    ]


def _verify_prereg() -> dict[str, Any]:
    prereg = json.loads((ROOT / PREREG).read_text(encoding="utf-8"))
    if prereg.get("lane") != "X235" or prereg.get("kind") != "audit":
        raise ValueError("X235 preregistration lane/kind mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    for relative, expected in prereg.get("target_sha256", {}).items():
        if _sha256(ROOT / relative) != expected:
            raise ValueError(f"preregistered target hash mismatch: {relative}")
    return prereg


def build_evidence(inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    prereg = _verify_prereg()
    if inputs is None:
        inputs = _load_inputs()
    previous = _mapping(inputs.get("previous"), "inputs.previous")
    raw_current = _mapping(inputs.get("raw_current"), "inputs.raw_current")
    base = _safe_merge(previous, raw_current)

    mutations = []
    for name in MUTATION_NAMES:
        mutated, path, before, after = _mutate(base, name)
        x231_errors = x231.validate_merged_artifact(previous, raw_current, mutated)
        x235_errors = strict_validate_merged_artifact(previous, raw_current, mutated)
        mutations.append(
            {
                "name": name,
                "changed_path": ".".join(str(part) for part in path),
                "before": before,
                "after": after,
                "x231_errors": x231_errors,
                "x231_false_accept": not x231_errors,
                "x235_errors": x235_errors,
                "x235_rejected": bool(x235_errors),
            }
        )

    controls = []
    for name, control_previous, control_current, merged in _control_cases(inputs):
        x231_errors = x231.validate_merged_artifact(
            control_previous, control_current, merged
        )
        x235_errors = strict_validate_merged_artifact(
            control_previous, control_current, merged
        )
        controls.append(
            {
                "name": name,
                "x231_errors": x231_errors,
                "x231_accepted": not x231_errors,
                "x235_errors": x235_errors,
                "x235_accepted": not x235_errors,
                "n_samples": len(merged["ct_time_series"]),
            }
        )

    source_hashes = {relative: _sha256(ROOT / relative) for relative in SOURCE_FILES}
    return {
        "schema": SCHEMA,
        "target": {
            "module": "tools.suboff_accuracy.x231_resume_merge_guard",
            "commit": TARGET_COMMIT,
            "source_sha256": source_hashes[
                "tools/suboff_accuracy/x231_resume_merge_guard.py"
            ],
        },
        "prereg_sha256": source_hashes[str(PREREG)],
        "inputs": copy.deepcopy(inputs),
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "x231_false_accepts": sum(row["x231_false_accept"] for row in mutations),
            "x235_mutation_rejections": sum(row["x235_rejected"] for row in mutations),
            "legal_control_total": len(controls),
            "x231_legal_accepts": sum(row["x231_accepted"] for row in controls),
            "x235_legal_accepts": sum(row["x235_accepted"] for row in controls),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "source_sha256": source_hashes,
        "limits": [
            "Static evidence-gate audit only; no flow-solver step or physical C_T accuracy claim.",
            "The four-sample resume artifact is sufficient to test output binding, not physical stationarity.",
            "The production driver is not modified; integration remains a reviewable proposal.",
            "The same executor performed implementation and tests; independent review is pending.",
        ],
    }


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    inputs = _mapping(saved.get("inputs"), "evidence.inputs")
    fresh = build_evidence(inputs)
    return _strict_json_equal(saved, fresh, "evidence")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path)
    parser.add_argument("--check", type=Path, nargs="?", const=ROOT / EVIDENCE)
    args = parser.parse_args()
    if args.check:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        problems = validate_evidence(saved)
        print(json.dumps({"ok": not problems, "problems": problems[:20]}, sort_keys=True))
        return 0 if not problems else 1
    evidence = build_evidence()
    text = json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.build:
        args.build.write_text(text, encoding="utf-8")
        print(json.dumps(evidence["summary"], sort_keys=True))
    else:
        print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
