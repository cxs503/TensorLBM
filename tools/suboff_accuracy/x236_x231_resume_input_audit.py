"""X236: audit the public resume-input contract of the X231 merge gate.

The target module is not modified.  This module binds the target source and
archived evidence, reproduces predeclared false accepts, and provides a
fail-closed wrapper for the public ``merge_resume_artifacts`` entry point.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x231_resume_merge_guard as x231

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "tensorlbm.suboff_accuracy.x236-resume-input-audit/v1"
TARGET_COMMIT = "b827dec925cc23a922a25af88eb24608c01a4a82"
TARGET_BLOB = "0846863799db10796fa79ad63863c92f9744e0c4"
TARGET_SHA256 = {
    "tools/suboff_accuracy/x231_resume_merge_guard.py": "efc8a595c80a2f586f6cd3045076a0d20f9f58648303325333fa9057d465041f",
    "tools/suboff_accuracy/x231_test_resume_merge_guard.py": "cfee061aea2739169c4b29fb02b11f76bd56198f17d78adab303bacab89abd14",
    "docs/suboff_accuracy/X231_resume_merge_audit.json": "eab5410bf6b6a288afeb596657681ed649ebe0b8b74479a175fe321845cb2b16",
    "docs/suboff_accuracy/X231_resume_merge_audit.md": "704829c0a752ffd691157b79fa0827a6c22b28a9dd2c9df64a20cb7fb79caedf",
}
TARGET_EVIDENCE_PATH = "docs/suboff_accuracy/X231_resume_merge_audit.json"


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


def _strict_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return (
            math.isfinite(left)
            and math.isfinite(right)
            and struct.pack(">d", left) == struct.pack(">d", right)
        )
    if isinstance(left, dict):
        return set(left) == set(right) and all(
            _strict_equal(left[key], right[key]) for key in left
        )
    return left == right


def _positive_finite_real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validate_override_identity(
    override: dict[str, Any],
    embedded: dict[str, Any],
    keys: tuple[str, ...],
    label: str,
) -> None:
    for key in keys:
        if key not in override or key not in embedded:
            raise ValueError(f"{label}.{key} is missing from override or embedded artifact")
        if not _strict_equal(override[key], embedded[key]):
            raise ValueError(f"{label}.{key} override conflicts with embedded artifact")


def strict_merge_resume_artifacts(
    previous: dict[str, Any],
    current: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Fail closed on X231 public-input residuals before delegating the merge."""

    verify_target_sources()
    previous = _mapping(previous, "previous")
    current = _mapping(current, "current")
    previous_meta = _mapping(previous.get("benchmark_meta"), "previous.benchmark_meta")
    previous_config = _mapping(previous.get("configuration"), "previous.configuration")
    previous_result = _mapping(previous.get("result"), "previous.result")
    embedded_meta = _mapping(current.get("benchmark_meta"), "current.benchmark_meta")
    embedded_config = _mapping(current.get("configuration"), "current.configuration")
    current_result = _mapping(current.get("result"), "current.result")

    if current_meta is not None:
        override = _mapping(current_meta, "current_meta")
        _validate_override_identity(
            override, embedded_meta, x231.META_IDENTITY_KEYS, "current_meta"
        )
    if current_config is not None:
        override = _mapping(current_config, "current_config")
        _validate_override_identity(
            override, embedded_config, x231.CONFIG_IDENTITY_KEYS, "current_config"
        )

    for key in ("schema", "wall_traction_source_scheme"):
        if key not in current or current[key] is None:
            raise ValueError(f"current {key} is missing")
        if key not in previous or previous[key] is None:
            raise ValueError(f"previous {key} is missing")
        if not _strict_equal(current[key], previous[key]):
            raise ValueError(f"current {key} does not match previous run")

    for label, result in (("previous", previous_result), ("current", current_result)):
        if "finite" not in result or result["finite"] is not True:
            raise ValueError(f"{label} result.finite must be present and true")
        if "diverged_at_step" not in result or result["diverged_at_step"] is not None:
            raise ValueError(f"{label} result.diverged_at_step must be present and null")

    previous_area = _positive_finite_real(
        "previous result.reference_area", previous_result.get("reference_area")
    )
    current_area = _positive_finite_real(
        "current result.reference_area", current_result.get("reference_area")
    )
    if previous_area != current_area:
        raise ValueError("result.reference_area does not match previous run")

    # Keep the references explicit: identity keys are defined by the bound target.
    _ = previous_meta, previous_config
    return x231.merge_resume_artifacts(
        previous, current, current_meta=current_meta, current_config=current_config
    )


def _target_evidence() -> dict[str, Any]:
    verify_target_sources()
    return _mapping(
        json.loads((REPO / TARGET_EVIDENCE_PATH).read_text(encoding="utf-8")),
        "target evidence",
    )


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

    def add(
        name: str,
        mutate,
        *,
        use_meta_override: bool = False,
        use_config_override: bool = False,
    ) -> None:
        p = copy.deepcopy(previous)
        c = copy.deepcopy(raw_current)
        mutate(p, c)
        cases.append(
            {
                "name": name,
                "previous": p,
                "current": c,
                "current_meta": copy.deepcopy(p["benchmark_meta"])
                if use_meta_override
                else None,
                "current_config": copy.deepcopy(p["configuration"])
                if use_config_override
                else None,
            }
        )

    add(
        "embedded_run_id_conflicts_with_meta_override",
        lambda p, c: c["benchmark_meta"].__setitem__("run_id", "S0-A9"),
        use_meta_override=True,
    )
    add(
        "embedded_anchor_conflicts_with_meta_override",
        lambda p, c: c["benchmark_meta"].__setitem__("anchor", "A5"),
        use_meta_override=True,
    )
    add(
        "embedded_grid_conflicts_with_meta_override",
        lambda p, c: c["benchmark_meta"].__setitem__("grid", "G9"),
        use_meta_override=True,
    )
    add(
        "embedded_reference_source_conflicts_with_meta_override",
        lambda p, c: c["benchmark_meta"].__setitem__("ct_reference_source", "unbound source"),
        use_meta_override=True,
    )
    add(
        "embedded_shape_conflicts_with_config_override",
        lambda p, c: c["configuration"].__setitem__("shape_zyx", [1, 1, 1]),
        use_config_override=True,
    )
    add(
        "embedded_lattice_speed_conflicts_with_config_override",
        lambda p, c: c["configuration"].__setitem__("lattice_speed", 0.12),
        use_config_override=True,
    )
    add(
        "current_schema_missing",
        lambda p, c: c.pop("schema"),
    )
    add(
        "current_wall_scheme_missing",
        lambda p, c: c.pop("wall_traction_source_scheme"),
    )
    add(
        "previous_diverged_at_step_nonnull",
        lambda p, c: p["result"].__setitem__("diverged_at_step", 2),
    )
    add(
        "previous_finite_false",
        lambda p, c: p["result"].__setitem__("finite", False),
    )
    add(
        "current_finite_false",
        lambda p, c: c["result"].__setitem__("finite", False),
    )

    def bool_reference_area(p: dict[str, Any], c: dict[str, Any]) -> None:
        p["result"]["reference_area"] = True
        c["result"]["reference_area"] = True

    add("previous_and_current_reference_area_bool", bool_reference_area)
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


def _evaluate_case(case: dict[str, Any], *, strict: bool) -> dict[str, Any]:
    previous = case["previous"]
    current = case["current"]
    current_meta = case.get("current_meta")
    current_config = case.get("current_config")
    try:
        if strict:
            merged, mode = strict_merge_resume_artifacts(
                previous, current, current_meta=current_meta, current_config=current_config
            )
        else:
            merged, mode = x231.merge_resume_artifacts(
                previous, current, current_meta=current_meta, current_config=current_config
            )
    except ValueError as exc:
        return {"accepted": False, "error": str(exc)}
    return {
        "accepted": True,
        "error": None,
        "mode": mode,
        "n_samples": len(merged["ct_time_series"]),
        "steps": [row["step"] for row in merged["ct_time_series"]],
        "merged_run_id": merged["benchmark_meta"].get("run_id"),
        "merged_anchor": merged["benchmark_meta"].get("anchor"),
        "merged_schema_present": "schema" in merged,
        "merged_wall_scheme_present": "wall_traction_source_scheme" in merged,
        "merged_finite": merged["result"].get("finite"),
        "merged_reference_area": merged["result"].get("reference_area"),
    }


def build_evidence(inputs: dict[str, Any]) -> dict[str, Any]:
    verify_target_sources()
    inputs = _mapping(inputs, "inputs")
    same = _mapping(inputs.get("same_resume"), "inputs.same_resume")
    previous = _mapping(same.get("previous"), "inputs.same_resume.previous")
    raw_current = _mapping(same.get("raw_current"), "inputs.same_resume.raw_current")
    production = _mapping(same.get("production"), "inputs.same_resume.production")

    mutations: list[dict[str, Any]] = []
    for case in _mutation_cases(previous, raw_current):
        row = {"name": case["name"]}
        row["x231"] = _evaluate_case(case, strict=False)
        row["x236"] = _evaluate_case(case, strict=True)
        mutations.append(row)

    controls: list[dict[str, Any]] = []
    for case in _control_cases(previous, raw_current, production):
        row = {"name": case["name"]}
        row["x231"] = _evaluate_case(case, strict=False)
        row["x236"] = _evaluate_case(case, strict=True)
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
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutation_total": len(mutations),
            "x231_false_accepts": sum(row["x231"]["accepted"] for row in mutations),
            "x236_mutation_rejections": sum(not row["x236"]["accepted"] for row in mutations),
            "legal_control_total": len(controls),
            "x231_legal_control_accepts": sum(row["x231"]["accepted"] for row in controls),
            "x236_legal_control_accepts": sum(row["x236"]["accepted"] for row in controls),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limits": [
            "Static public-input contract audit of archived X231 evidence; no solver run.",
            "No physical C_T accuracy, stationarity, grid-convergence, or engineering-acceptance claim.",
            "The target production driver and X231 module are not modified.",
            "Same executor performed implementation and tests; independent review is pending.",
        ],
    }


def build_from_target() -> dict[str, Any]:
    return build_evidence(_target_evidence()["inputs"])


def validate_evidence(saved: dict[str, Any]) -> list[str]:
    saved = _mapping(saved, "evidence")
    if saved.get("schema") != SCHEMA:
        return ["evidence schema mismatch"]
    saved_inputs = _mapping(saved.get("inputs"), "evidence.inputs")
    target_inputs = _target_evidence()["inputs"]
    problems: list[str] = []
    if not _strict_equal(saved_inputs, target_inputs):
        problems.append("evidence.inputs differs from the bound X231 target evidence")
    fresh = build_evidence(target_inputs)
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
    parser.add_argument("--build", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        problems = validate_evidence(saved)
        print(json.dumps({"ok": not problems, "problems": problems}, sort_keys=True))
        return 0 if not problems else 1
    evidence = build_from_target()
    text = json.dumps(evidence, sort_keys=True, indent=2) + "\n"
    if args.build:
        args.build.write_text(text, encoding="utf-8")
        print(json.dumps(evidence["summary"], sort_keys=True))
    else:
        print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
