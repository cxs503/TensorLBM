#!/usr/bin/env python3
"""X246: audit coherent embedded/override metadata in X241 resume merges.

X241 binds an override to the current artifact's embedded object.  This module
covers the residual case where both objects are changed together: non-identity
resume fields must still match the previous artifact, the current force series,
and the production chunk-provenance rule.  No solver code is modified.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x241_x236_override_binding_audit as x241

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x246-coherent-resume-audit/v1"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x241_x236_override_binding_audit.py": "0f487f0bcb9db6ac0a2faf9f81b30d60da60977447ec675c93a97a837bd37c62",
    "tools/suboff_accuracy/x241_test_x236_override_binding_audit.py": "2fc3c5e3871c926c7904ece8921d7d39614603b1264b6c21360ba8ca73f0fedc",
    "docs/suboff_accuracy/X241_override_binding_audit.json": "24b1299eaa4dd51a1c600b3d143af298d68641d5d945dcdef9b6a23bdec47918",
    "docs/suboff_accuracy/X241_override_binding_audit.md": "e492e9ef97c4b4e6f4c9181779bd4418ce1df2bceb2197ce8da53bcb1dd749a0",
}
OUTPUT_FIELDS = (
    "meta_chunks",
    "meta_steps",
    "meta_n_series_samples",
    "config_warmup_steps",
    "config_resumed_from_step",
    "config_steps",
    "meta_extra_keys",
    "config_extra_keys",
)
META_VARIABLE_KEYS = {"chunks", "steps", "n_series_samples"}
CONFIG_VARIABLE_KEYS = {"steps", "resumed_from_step"}


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO / relative_path).read_bytes()).hexdigest()


def verify_target_sources() -> None:
    x241.verify_target_sources()
    for relative_path, expected in TARGET_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _validate_resume_semantics(
    previous: dict[str, Any],
    current: dict[str, Any],
    current_meta: dict[str, Any] | None,
    current_config: dict[str, Any] | None,
) -> str:
    """Validate fields that X241 binds only to each other, not to provenance."""

    previous_meta = _mapping(previous.get("benchmark_meta"), "previous.benchmark_meta")
    previous_config = _mapping(previous.get("configuration"), "previous.configuration")
    embedded_meta = _mapping(current.get("benchmark_meta"), "current.benchmark_meta")
    embedded_config = _mapping(current.get("configuration"), "current.configuration")
    meta = _mapping(current_meta if current_meta is not None else embedded_meta, "current_meta")
    config = _mapping(
        current_config if current_config is not None else embedded_config, "current_config"
    )

    if set(meta) != set(previous_meta):
        raise ValueError(
            "current benchmark_meta keys differ from previous artifact: "
            f"missing={sorted(set(previous_meta) - set(meta))}, "
            f"extra={sorted(set(meta) - set(previous_meta))}"
        )
    if set(config) != set(previous_config):
        raise ValueError(
            "current configuration keys differ from previous artifact: "
            f"missing={sorted(set(previous_config) - set(config))}, "
            f"extra={sorted(set(config) - set(previous_config))}"
        )

    for key in sorted(set(meta) - META_VARIABLE_KEYS):
        if not x241.x236._strict_equal(meta[key], previous_meta[key]):
            raise ValueError(f"current benchmark_meta.{key} conflicts with previous artifact")
    for key in sorted(set(config) - CONFIG_VARIABLE_KEYS):
        if not x241.x236._strict_equal(config[key], previous_config[key]):
            raise ValueError(f"current configuration.{key} conflicts with previous artifact")

    previous_rows = x241.x236.x231.validate_series(previous.get("ct_time_series"), 1)
    raw_current = current.get("ct_time_series")
    if not isinstance(raw_current, list) or not raw_current:
        raise ValueError("current ct_time_series must be a non-empty list")
    first_step = _strict_int(
        _mapping(raw_current[0], "current ct_time_series[0]").get("step"),
        "current first step",
    )
    current_rows = x241.x236.x231.validate_series(raw_current, first_step)
    previous_last = previous_rows[-1]["step"]
    current_last = current_rows[-1]["step"]

    if first_step == 1:
        if len(current_rows) <= len(previous_rows):
            raise ValueError("current series is a fresh rerun, not a continuation")
        if not x241.x236._strict_equal(current_rows[: len(previous_rows)], previous_rows):
            raise ValueError("runner-carried prefix does not match previous artifact")
        mode = "runner_carried_prefix"
    elif first_step == previous_last + 1:
        mode = "append_new_chunk"
    else:
        raise ValueError(
            f"current first step {first_step} must follow previous last step {previous_last}"
        )

    if _strict_int(meta.get("steps"), "current benchmark_meta.steps") != current_last:
        raise ValueError("current benchmark_meta.steps does not match current force series")
    if _strict_int(meta.get("n_series_samples"), "current benchmark_meta.n_series_samples") != len(
        current_rows
    ):
        raise ValueError(
            "current benchmark_meta.n_series_samples does not match current force series"
        )
    if _strict_int(config.get("steps"), "current configuration.steps") != current_last:
        raise ValueError("current configuration.steps does not match current force series")
    if _strict_int(
        config.get("resumed_from_step"), "current configuration.resumed_from_step"
    ) != previous_last:
        raise ValueError(
            "current configuration.resumed_from_step does not match previous last step"
        )

    previous_chunks = previous_meta.get("chunks")
    if not isinstance(previous_chunks, list):
        raise ValueError("previous benchmark_meta.chunks must be a list")
    expected_chunks = copy.deepcopy(previous_chunks)
    expected_chunks.append(
        {
            "resumed_from_step": previous_meta.get("resumed_from_step"),
            "steps": _strict_int(previous_meta.get("steps"), "previous benchmark_meta.steps"),
            "n_series": len(previous_rows),
        }
    )
    if not x241.x236._strict_equal(meta.get("chunks"), expected_chunks):
        raise ValueError(
            "current benchmark_meta.chunks does not match production resume provenance"
        )
    return mode


def strict_merge_resume_artifacts(
    previous: dict[str, Any],
    current: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Bind coherent resume metadata before delegating to the X241 gate."""

    verify_target_sources()
    previous = _mapping(previous, "previous")
    current = _mapping(current, "current")
    mode = _validate_resume_semantics(previous, current, current_meta, current_config)
    merged, delegated_mode = x241.strict_merge_resume_artifacts(
        previous,
        current,
        current_meta=current_meta,
        current_config=current_config,
    )
    if delegated_mode != mode:
        raise ValueError("X241 merge mode disagrees with resume provenance")
    return merged, mode


def _target_inputs() -> dict[str, Any]:
    verify_target_sources()
    payload = json.loads(
        (REPO / "docs/suboff_accuracy/X241_override_binding_audit.json").read_text(
            encoding="utf-8"
        )
    )
    return _mapping(payload.get("inputs"), "target evidence.inputs")


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _mutation_cases(
    previous: dict[str, Any], raw_current: dict[str, Any], production: dict[str, Any]
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, mutate) -> None:
        current = copy.deepcopy(raw_current)
        mutate(current)
        cases.append(
            {
                "name": name,
                "previous": copy.deepcopy(previous),
                "current": current,
                "current_meta": copy.deepcopy(current["benchmark_meta"]),
                "current_config": copy.deepcopy(current["configuration"]),
            }
        )

    add("coherent_warmup_shift", lambda c: c["configuration"].__setitem__("warmup_steps", 1))
    add("coherent_warmup_bool", lambda c: c["configuration"].__setitem__("warmup_steps", False))
    add(
        "coherent_resumed_shift",
        lambda c: c["configuration"].__setitem__("resumed_from_step", 1),
    )
    add(
        "coherent_resumed_null",
        lambda c: c["configuration"].__setitem__("resumed_from_step", None),
    )
    add("coherent_config_steps_shift", lambda c: c["configuration"].__setitem__("steps", 3))
    add("coherent_meta_steps_shift", lambda c: c["benchmark_meta"].__setitem__("steps", 3))
    add(
        "coherent_meta_n_series_shift",
        lambda c: c["benchmark_meta"].__setitem__("n_series_samples", 3),
    )
    add("coherent_chunks_cleared", lambda c: c["benchmark_meta"].__setitem__("chunks", []))
    add(
        "coherent_chunks_n_series",
        lambda c: c["benchmark_meta"]["chunks"][0].__setitem__("n_series", 3),
    )
    add(
        "coherent_chunks_resumed_from_step",
        lambda c: c["benchmark_meta"]["chunks"][0].__setitem__("resumed_from_step", 1),
    )
    add(
        "coherent_chunks_steps",
        lambda c: c["benchmark_meta"]["chunks"][0].__setitem__("steps", 3),
    )
    add(
        "coherent_chunk_extra_approval",
        lambda c: c["benchmark_meta"]["chunks"][0].__setitem__(
            "engineering_acceptance", "PASS"
        ),
    )
    add(
        "coherent_meta_extra_approval",
        lambda c: c["benchmark_meta"].__setitem__("engineering_acceptance", "PASS"),
    )
    add(
        "coherent_config_extra_verification",
        lambda c: c["configuration"].__setitem__("verification", "PASS"),
    )
    add(
        "coherent_meta_extra_stationarity",
        lambda c: c["benchmark_meta"].__setitem__("stationarity", "stationary"),
    )

    one_previous = copy.deepcopy(previous)
    one_previous["ct_time_series"] = copy.deepcopy(previous["ct_time_series"][:1])
    three_current = copy.deepcopy(production)
    three_current["ct_time_series"] = copy.deepcopy(production["ct_time_series"][1:])
    cases.append(
        {
            "name": "inconsistent_one_then_three_legacy_control",
            "previous": one_previous,
            "current": three_current,
            "current_meta": copy.deepcopy(three_current["benchmark_meta"]),
            "current_config": copy.deepcopy(three_current["configuration"]),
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
    three_current["configuration"]["resumed_from_step"] = 1
    three_current["benchmark_meta"]["n_series_samples"] = 3
    three_current["benchmark_meta"]["chunks"] = [
        {"resumed_from_step": None, "steps": 2, "n_series": 1}
    ]
    inherited_note_previous = copy.deepcopy(previous)
    inherited_note_current = copy.deepcopy(raw_current)
    inherited_note_previous["benchmark_meta"]["audit_note"] = "non-physics metadata"
    inherited_note_current["benchmark_meta"]["audit_note"] = "non-physics metadata"
    return [
        {"name": "canonical_safe_merge", "previous": previous, "current": raw_current},
        {
            "name": "json_roundtrip",
            "previous": json.loads(json.dumps(previous)),
            "current": json.loads(json.dumps(raw_current)),
        },
        {
            "name": "reordered_keys",
            "previous": _reverse_mapping_order(previous),
            "current": _reverse_mapping_order(raw_current),
        },
        {"name": "runner_carried_prefix", "previous": previous, "current": production},
        {
            "name": "valid_one_then_three_chunks",
            "previous": one_previous,
            "current": three_current,
            "current_meta": copy.deepcopy(three_current["benchmark_meta"]),
            "current_config": copy.deepcopy(three_current["configuration"]),
        },
        {
            "name": "inherited_benign_note",
            "previous": inherited_note_previous,
            "current": inherited_note_current,
        },
    ]


def _output_projection(merged: dict[str, Any]) -> dict[str, Any]:
    meta = _mapping(merged.get("benchmark_meta"), "merged.benchmark_meta")
    config = _mapping(merged.get("configuration"), "merged.configuration")
    identity_meta = set(x241.x236.x231.META_IDENTITY_KEYS)
    identity_config = set(x241.x236.x231.CONFIG_IDENTITY_KEYS)
    return {
        "meta_chunks": copy.deepcopy(meta.get("chunks")),
        "meta_steps": meta.get("steps"),
        "meta_n_series_samples": meta.get("n_series_samples"),
        "config_warmup_steps": config.get("warmup_steps"),
        "config_resumed_from_step": config.get("resumed_from_step"),
        "config_steps": config.get("steps"),
        "meta_extra_keys": sorted(set(meta) - identity_meta),
        "config_extra_keys": sorted(set(config) - identity_config),
    }


def _evaluate_case(case: dict[str, Any], *, strict: bool) -> dict[str, Any]:
    try:
        function = strict_merge_resume_artifacts if strict else x241.strict_merge_resume_artifacts
        merged, mode = function(
            case["previous"],
            case["current"],
            current_meta=case.get("current_meta"),
            current_config=case.get("current_config"),
        )
    except Exception as exc:
        return {
            "accepted": False,
            "crashed": not isinstance(exc, ValueError),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {
        "accepted": True,
        "crashed": False,
        "error_type": None,
        "error": None,
        "mode": mode,
        "n_samples": len(merged["ct_time_series"]),
        "steps": [row["step"] for row in merged["ct_time_series"]],
        "output": _output_projection(merged),
    }


def build_evidence(inputs: dict[str, Any]) -> dict[str, Any]:
    verify_target_sources()
    inputs = _mapping(inputs, "inputs")
    same = _mapping(inputs.get("same_resume"), "inputs.same_resume")
    previous = _mapping(same.get("previous"), "inputs.same_resume.previous")
    raw_current = _mapping(same.get("raw_current"), "inputs.same_resume.raw_current")
    production = _mapping(same.get("production"), "inputs.same_resume.production")

    canonical, _ = x241.strict_merge_resume_artifacts(previous, raw_current)
    canonical_output = _output_projection(canonical)

    mutations: list[dict[str, Any]] = []
    for case in _mutation_cases(previous, raw_current, production):
        row = {"name": case["name"]}
        row["x241"] = _evaluate_case(case, strict=False)
        row["x246"] = _evaluate_case(case, strict=True)
        if row["x241"]["accepted"]:
            row["x241"]["output_differs_from_canonical"] = any(
                not x241.x236._strict_equal(
                    row["x241"]["output"][key], canonical_output[key]
                )
                for key in OUTPUT_FIELDS
            )
        mutations.append(row)

    controls: list[dict[str, Any]] = []
    for case in _control_cases(previous, raw_current, production):
        row = {"name": case["name"]}
        row["x241"] = _evaluate_case(case, strict=False)
        row["x246"] = _evaluate_case(case, strict=True)
        controls.append(row)

    return {
        "schema": SCHEMA,
        "target": {
            "commit": "15b208042",
            "blob": None,
            "sha256": dict(TARGET_SHA256),
            "all_hashes_ok": True,
        },
        "inputs": copy.deepcopy(inputs),
        "canonical_output": canonical_output,
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "x241_false_accepts": sum(row["x241"]["accepted"] for row in mutations),
            "x241_persisted_output_mutations": sum(
                row["x241"].get("output_differs_from_canonical", False)
                for row in mutations
            ),
            "x246_mutation_rejections": sum(not row["x246"]["accepted"] for row in mutations),
            "legal_control_total": len(controls),
            "x241_legal_control_accepts": sum(row["x241"]["accepted"] for row in controls),
            "x246_legal_control_accepts": sum(row["x246"]["accepted"] for row in controls),
            "x241_crashes": sum(row["x241"]["crashed"] for row in mutations + controls),
            "x246_crashes": sum(row["x246"]["crashed"] for row in mutations + controls),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limits": [
            "Static public-input contract audit of archived X241 evidence; no solver run.",
            "No physical C_T accuracy, stationarity, grid-convergence, or engineering-acceptance claim.",
            "The target production driver, X231, X236, and X241 modules are not modified.",
            "Same executor performed implementation and tests; independent review is pending.",
        ],
    }


def build_from_target() -> dict[str, Any]:
    return build_evidence(_target_inputs())


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    fresh = build_from_target()
    problems: list[str] = []
    if set(saved) != set(fresh):
        problems.append(
            f"top-level keys differ: missing={sorted(set(fresh) - set(saved))}, "
            f"extra={sorted(set(saved) - set(fresh))}"
        )
    for key in sorted(set(saved) & set(fresh)):
        if not x241.x236._strict_equal(saved[key], fresh[key]):
            problems.append(f"{key} differs from fresh recomputation")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        problems = validate_evidence(saved)
        print(json.dumps({"ok": not problems, "problems": problems}, sort_keys=True))
        return 0 if not problems else 1
    evidence = build_from_target()
    if args.build:
        args.build.write_text(
            json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
