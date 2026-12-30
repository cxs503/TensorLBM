"""X241: audit non-identity resume overrides accepted by X236.

The target modules are not modified.  This module binds the target source and
archived evidence, reproduces predeclared false accepts, and provides a
fail-closed wrapper that binds every override field to the embedded artifact.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x236_x231_resume_input_audit as x236

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x241-override-binding-audit/v1"
TARGET_COMMIT = "8b5fd1bc53990d8ff82f6d69b3e32d4d09e28a84"
TARGET_BLOB = "dc0a825e74c1ce1b70e22a9d302c17437bfe9d48"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x236_x231_resume_input_audit.py": "ab8aff61094c166d3a7bcdd6ff17e9e669f69c4525726419f62a4c44ba12d70a",
    "tools/suboff_accuracy/x236_test_x231_resume_input_audit.py": "1d713772811705ba4313ff3033dbcfc909a3878fadd90374f29806c747a114de",
    "docs/suboff_accuracy/X236_resume_input_audit.json": "f1781a5223cc78006c62c2e788f08d30093576b39c1d20c8faaba68b8cb5e91b",
    "docs/suboff_accuracy/X236_resume_input_audit.md": "45f9868b6e29b051729475fc409e80119434579e957282ae18e260d2531f5935",
    "tools/suboff_accuracy/x231_resume_merge_guard.py": "efc8a595c80a2f586f6cd3045076a0d20f9f58648303325333fa9057d465041f",
    "docs/suboff_accuracy/X231_resume_merge_audit.json": "eab5410bf6b6a288afeb596657681ed649ebe0b8b74479a175fe321845cb2b16",
}
TARGET_EVIDENCE_PATH = "docs/suboff_accuracy/X236_resume_input_audit.json"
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


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO / relative_path).read_bytes()).hexdigest()


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _validate_full_override(
    override: dict[str, Any], embedded: dict[str, Any], label: str
) -> None:
    if set(override) != set(embedded):
        missing = sorted(set(embedded) - set(override))
        extra = sorted(set(override) - set(embedded))
        raise ValueError(f"{label} keys differ from embedded artifact: missing={missing}, extra={extra}")
    for key in embedded:
        if not x236._strict_equal(override[key], embedded[key]):
            raise ValueError(f"{label}.{key} override conflicts with embedded artifact")


def strict_merge_resume_artifacts(
    previous: dict[str, Any],
    current: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Bind all override fields before delegating to the X236 strict gate."""

    verify_target_sources()
    previous = _mapping(previous, "previous")
    current = _mapping(current, "current")
    embedded_meta = _mapping(current.get("benchmark_meta"), "current.benchmark_meta")
    embedded_config = _mapping(current.get("configuration"), "current.configuration")
    if current_meta is not None:
        _validate_full_override(_mapping(current_meta, "current_meta"), embedded_meta, "current_meta")
    if current_config is not None:
        _validate_full_override(
            _mapping(current_config, "current_config"), embedded_config, "current_config"
        )
    return x236.strict_merge_resume_artifacts(
        previous,
        current,
        current_meta=current_meta,
        current_config=current_config,
    )


def _target_inputs() -> dict[str, Any]:
    verify_target_sources()
    payload = json.loads((REPO / TARGET_EVIDENCE_PATH).read_text(encoding="utf-8"))
    return _mapping(payload.get("inputs"), "target evidence.inputs")


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _mutation_cases(
    previous: dict[str, Any], raw_current: dict[str, Any]
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, kind: str, mutate) -> None:
        meta = copy.deepcopy(raw_current["benchmark_meta"]) if kind == "meta" else None
        config = copy.deepcopy(raw_current["configuration"]) if kind == "config" else None
        mutate(meta, config)
        cases.append(
            {
                "name": name,
                "previous": copy.deepcopy(previous),
                "current": copy.deepcopy(raw_current),
                "current_meta": meta,
                "current_config": config,
            }
        )

    add("meta_chunks_cleared", "meta", lambda m, c: m.__setitem__("chunks", []))
    add(
        "meta_chunks_count_tampered",
        "meta",
        lambda m, c: m["chunks"][0].__setitem__("n_series", 3),
    )
    add("meta_steps_shifted", "meta", lambda m, c: m.__setitem__("steps", 3))
    add(
        "meta_n_series_samples_shifted",
        "meta",
        lambda m, c: m.__setitem__("n_series_samples", 3),
    )
    add(
        "config_warmup_steps_shifted",
        "config",
        lambda m, c: c.__setitem__("warmup_steps", 1),
    )
    add(
        "config_warmup_steps_bool",
        "config",
        lambda m, c: c.__setitem__("warmup_steps", False),
    )
    add(
        "config_resumed_from_step_shifted",
        "config",
        lambda m, c: c.__setitem__("resumed_from_step", 1),
    )
    add(
        "config_resumed_from_step_null",
        "config",
        lambda m, c: c.__setitem__("resumed_from_step", None),
    )
    add("config_steps_shifted", "config", lambda m, c: c.__setitem__("steps", 3))
    add(
        "meta_extra_approval",
        "meta",
        lambda m, c: m.__setitem__("engineering_acceptance", "PASS"),
    )
    add(
        "config_extra_verification",
        "config",
        lambda m, c: c.__setitem__("verification", "PASS"),
    )
    add(
        "meta_extra_stationarity_claim",
        "meta",
        lambda m, c: m.__setitem__("stationarity", "stationary"),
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
        {"name": "one_then_three_chunks", "previous": one_previous, "current": three_current},
        {"name": "benign_audit_note", "previous": previous, "current": extra},
    ]


def _output_projection(merged: dict[str, Any]) -> dict[str, Any]:
    meta = _mapping(merged.get("benchmark_meta"), "merged.benchmark_meta")
    config = _mapping(merged.get("configuration"), "merged.configuration")
    identity_meta = set(x236.x231.META_IDENTITY_KEYS)
    identity_config = set(x236.x231.CONFIG_IDENTITY_KEYS)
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
        if strict:
            merged, mode = strict_merge_resume_artifacts(
                case["previous"],
                case["current"],
                current_meta=case.get("current_meta"),
                current_config=case.get("current_config"),
            )
        else:
            merged, mode = x236.strict_merge_resume_artifacts(
                case["previous"],
                case["current"],
                current_meta=case.get("current_meta"),
                current_config=case.get("current_config"),
            )
    except Exception as exc:  # audit harness must record, not hide, unexpected failures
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

    canonical, _ = x236.strict_merge_resume_artifacts(previous, raw_current)
    canonical_output = _output_projection(canonical)

    mutations: list[dict[str, Any]] = []
    for case in _mutation_cases(previous, raw_current):
        row = {"name": case["name"]}
        row["x236"] = _evaluate_case(case, strict=False)
        row["x241"] = _evaluate_case(case, strict=True)
        if row["x236"]["accepted"]:
            row["x236"]["output_differs_from_canonical"] = any(
                not x236._strict_equal(row["x236"]["output"][key], canonical_output[key])
                for key in OUTPUT_FIELDS
            )
        mutations.append(row)

    controls: list[dict[str, Any]] = []
    for case in _control_cases(previous, raw_current, production):
        row = {"name": case["name"]}
        row["x236"] = _evaluate_case(case, strict=False)
        row["x241"] = _evaluate_case(case, strict=True)
        controls.append(row)

    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "blob": TARGET_BLOB,
            "sha256": dict(TARGET_SHA256),
            "all_hashes_ok": True,
        },
        "inputs": copy.deepcopy(inputs),
        "canonical_output": canonical_output,
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "x236_false_accepts": sum(row["x236"]["accepted"] for row in mutations),
            "x236_persisted_output_mutations": sum(
                row["x236"].get("output_differs_from_canonical", False) for row in mutations
            ),
            "x241_mutation_rejections": sum(not row["x241"]["accepted"] for row in mutations),
            "legal_control_total": len(controls),
            "x236_legal_control_accepts": sum(row["x236"]["accepted"] for row in controls),
            "x241_legal_control_accepts": sum(row["x241"]["accepted"] for row in controls),
            "x236_crashes": sum(row["x236"]["crashed"] for row in mutations + controls),
            "x241_crashes": sum(row["x241"]["crashed"] for row in mutations + controls),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limits": [
            "Static public-input contract audit of archived X236 evidence; no solver run.",
            "No physical C_T accuracy, stationarity, grid-convergence, or engineering-acceptance claim.",
            "The target production driver, X231 module, and X236 module are not modified.",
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
        if not x236._strict_equal(saved[key], fresh[key]):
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
