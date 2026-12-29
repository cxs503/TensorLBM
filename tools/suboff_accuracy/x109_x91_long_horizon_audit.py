#!/usr/bin/env python3
"""Independent adversarial audit of the unmerged X91 long-horizon evidence.

The audit replays every derivable scalar from the archived X91 JSON, checks the
preregistration and prose claims, probes the initial-field speed norm and seed
semantics, and provides a fail-closed evidence validator.  It does not rerun the
200-step solver and makes no SUBOFF force or experimental-accuracy claim.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "docs/suboff_accuracy/X109_x91_source_snapshot.json"
EVIDENCE = ROOT / "docs/suboff_accuracy/X109_x91_long_horizon_audit.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X109_x91_long_horizon_audit.md"

SCHEMA = "suboff-acc/x109-x91-long-horizon-audit/v1"
SNAPSHOT_SCHEMA = "suboff-acc/x109-x91-source-snapshot/v1"
LANE = "X109"
SOURCE_COMMITS = {"artifact": "094608ed778eb", "tool": "7a83fe02b67d"}
SOURCE_SHA256 = {
    "artifact": "622d49039f7a3cf90fb3ae11456a1794cdf91b98ac684f6fe11951453f824973",
    "markdown": "40c4c91048b982cb129d1b98faf971bb065d92a71864e1950ac657d10e226f9b",
    "tool": "684e51352a94bc247fdc868435d8f7a81afded637ded62278886ec8ef0c1625b",
    "tests": "98b8e32251d1ba8e9db05066fc7023b7b51118227f136d8aedadcd2fb584baa4",
    "prereg": "15a2e72910d258c5df6d7093ce6444871340663e63b56f7d306841885d2a3730",
}
CASE_ORDER = [
    (1, "float64"),
    (1, "float32"),
    (2, "float64"),
    (2, "float32"),
    (3, "float64"),
    (3, "float32"),
    (4, "float64"),
    (4, "float32"),
]
EXPECTED_GLOBAL_MOMENTUM_MAX = [
    6.480030192769227e-15,
    9.472962743291774e-09,
    6.664487559569887e-15,
    3.907934487830908e-08,
    6.872109339875746e-15,
    2.7035277907065943e-08,
    7.054850824194539e-15,
    1.8004926528418e-08,
]
CASE_KEYS = {
    "levels",
    "dtype",
    "root_shape",
    "allocated_shapes",
    "steps",
    "seed",
    "tau_by_level",
    "gates",
    "initial_moments",
    "final_moments",
    "max_mass_drift_rel",
    "final_mass_drift_rel",
    "max_momentum_residual_abs",
    "max_momentum_resid_rel",
    "minimum_population",
    "finite",
    "positive",
    "max_speed_seen",
    "mass_ok",
    "momentum_ok",
    "finite_ok",
    "positive_ok",
    "speed_ok",
    "pass",
    "first_failure",
    "wall_s",
    "s_per_step",
    "drift_history",
    "speed_history",
}
MOMENT_KEYS = {"mass", "px", "py", "pz"}
GATES = {
    "mass_drift_rel_limit": 1.0e-7,
    "momentum_resid_rel_limit": 1.0e-8,
    "max_speed_limit": 0.2,
}

SOURCE_MUTATION_KINDS = (
    "root_size", "steps", "case_order", "drift_value", "drift_length", "speed_value",
    "speed_nonfinite", "initial_mass", "final_momentum", "gate_threshold", "pass_flag",
    "n_pass", "all_pass", "first_failure_mass", "s_per_step", "momentum_abs", "finite_flag",
    "min_population", "dtype", "missing_case_key", "extra_case_key", "negative_control",
    "prereg_updates", "prereg_root_shape", "tool_source", "tests_source", "markdown_claim",
    "source_hash", "source_commit",
)
EVIDENCE_MUTATION_KINDS = (
    "summary", "case_replay", "finding_severity", "disposition", "snapshot_hash",
    "timestamp", "schema", "extra_key", "missing_key", "source_hash",
)

SNAPSHOT_KEYS = {
    "schema",
    "lane",
    "source_commits",
    "source_sha256",
    "artifact",
    "prereg",
    "tool_source",
    "tests_source",
    "markdown_excerpt",
    "created_at",
}
AUDIT_KEYS = {
    "schema",
    "lane",
    "source_commits",
    "source_sha256",
    "source_snapshot_canonical_sha256",
    "scope",
    "independence_limitations",
    "preregistration_fidelity",
    "case_replay",
    "summary",
    "initial_field_probe",
    "existing_tests_review",
    "findings",
    "checks_not_run",
    "disposition",
    "generated_at",
}


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(actual: Any, expected: Any, *, rel_tol: float = 1.0e-12, abs_tol: float = 0.0) -> bool:
    return _is_number(actual) and _is_number(expected) and math.isclose(
        float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol
    )


def _relative_difference(actual: float, expected: float) -> float | None:
    difference = abs(actual - expected)
    if expected == 0.0:
        return 0.0 if difference == 0.0 else None
    return difference / abs(expected)


def _validate_history(value: Any, steps: int, name: str) -> None:
    _require(isinstance(value, list), f"{name} must be a list")
    _require(len(value) == steps, f"{name} must contain {steps} records")
    _require(all(_is_number(item) and item >= 0.0 for item in value), f"{name} must be finite and nonnegative")


def recompute_case(case: dict[str, Any]) -> dict[str, Any]:
    """Recompute all derivable X91 case metrics from stored raw fields."""

    steps = int(case["steps"])
    initial = case["initial_moments"]
    final = case["final_moments"]
    initial_mass = abs(float(initial["mass"]))
    drift = [float(value) for value in case["drift_history"]]
    speed = [float(value) for value in case["speed_history"]]
    mass_max = max(drift)
    mass_final = abs(float(final["mass"]) - float(initial["mass"])) / initial_mass
    momentum_global = {
        key: abs(float(final[key]) - float(initial[key])) / initial_mass
        for key in ("px", "py", "pz")
    }
    momentum_global_max = max(momentum_global.values())
    momentum_resid_rel = float(case["max_momentum_residual_abs"]) / initial_mass
    speed_max = max(speed)
    decreases = [
        {"step": index + 1, "before": drift[index - 1], "after": drift[index]}
        for index in range(1, len(drift))
        if drift[index] < drift[index - 1]
    ]
    quarter = len(drift) // 4
    quarter_means = [math.fsum(drift[index * quarter : (index + 1) * quarter]) / quarter for index in range(4)]
    mass_limit = float(case["gates"]["mass_drift_rel_limit"])
    momentum_limit = float(case["gates"]["momentum_resid_rel_limit"])
    speed_limit = float(case["gates"]["max_speed_limit"])
    mass_ok = mass_max <= mass_limit
    momentum_ok = momentum_resid_rel <= momentum_limit
    finite_ok = case["finite"] is True
    positive_ok = float(case["minimum_population"]) > 0.0 and case["positive"] is True
    speed_ok = speed_max <= speed_limit
    first_mass_failure = next((index + 1 for index, value in enumerate(drift) if value > mass_limit), None)
    return {
        "levels": case["levels"],
        "dtype": case["dtype"],
        "max_mass_drift_rel": mass_max,
        "final_mass_drift_rel": mass_final,
        "global_momentum_drift_rel": momentum_global,
        "global_momentum_drift_max": momentum_global_max,
        "momentum_resid_rel": momentum_resid_rel,
        "max_speed_seen": speed_max,
        "s_per_step": float(case["wall_s"]) / steps,
        "mass_ok": mass_ok,
        "momentum_ok": momentum_ok,
        "finite_ok": finite_ok,
        "positive_ok": positive_ok,
        "speed_ok": speed_ok,
        "pass": bool(mass_ok and momentum_ok and finite_ok and positive_ok and speed_ok),
        "first_mass_failure_step": first_mass_failure,
        "drift_decrease_count": len(decreases),
        "drift_monotone_nondecreasing": len(decreases) == 0,
        "drift_max_drop": max((item["before"] - item["after"] for item in decreases), default=0.0),
        "drift_quarter_means": quarter_means,
        "drift_q4_over_q1": quarter_means[-1] / quarter_means[0] if quarter_means[0] else None,
        "momentum_gate_global_false_accept": bool(
            momentum_ok and momentum_global_max > momentum_limit
        ),
        "relative_differences": {
            "max_mass_drift_rel": _relative_difference(mass_max, float(case["max_mass_drift_rel"])),
            "final_mass_drift_rel": _relative_difference(mass_final, float(case["final_mass_drift_rel"])),
            "momentum_resid_rel": _relative_difference(momentum_resid_rel, float(case["max_momentum_resid_rel"])),
            "max_speed_seen": _relative_difference(speed_max, float(case["max_speed_seen"])),
            "s_per_step": _relative_difference(float(case["wall_s"]) / steps, float(case["s_per_step"])),
        },
    }


def _validate_case(case: Any, index: int) -> dict[str, Any]:
    path = f"artifact.cases[{index}]"
    _require(isinstance(case, dict), f"{path} must be an object")
    _require(set(case) == CASE_KEYS, f"{path} keys differ from the X91 v1 contract")
    expected_levels, expected_dtype = CASE_ORDER[index]
    _require(case["levels"] == expected_levels, f"{path}.levels is out of order")
    _require(case["dtype"] == expected_dtype, f"{path}.dtype is out of order")
    _require(case["root_shape"] == [8, 8, 8], f"{path}.root_shape must be [8,8,8]")
    _require(case["steps"] == 200, f"{path}.steps must be 200")
    _require(case["seed"] == 23, f"{path}.seed must be 23")
    _require(case["gates"] == GATES, f"{path}.gates differ from the frozen thresholds")
    _validate_history(case["drift_history"], 200, f"{path}.drift_history")
    _validate_history(case["speed_history"], 200, f"{path}.speed_history")
    for key in ("initial_moments", "final_moments"):
        _require(isinstance(case[key], dict) and set(case[key]) == MOMENT_KEYS, f"{path}.{key} keys are invalid")
        _require(all(_is_number(value) for value in case[key].values()), f"{path}.{key} must be finite")
    _require(float(case["initial_moments"]["mass"]) > 0.0, f"{path}.initial mass must be positive")
    _require(_is_number(case["minimum_population"]) and case["minimum_population"] > 0.0, f"{path}.minimum_population must be positive")
    _require(_is_number(case["max_momentum_residual_abs"]) and case["max_momentum_residual_abs"] >= 0.0, f"{path}.max_momentum_residual_abs is invalid")
    _require(_is_number(case["wall_s"]) and case["wall_s"] > 0.0, f"{path}.wall_s must be positive")
    for key in ("finite", "positive", "mass_ok", "momentum_ok", "finite_ok", "positive_ok", "speed_ok", "pass"):
        _require(isinstance(case[key], bool), f"{path}.{key} must be boolean")

    replay = recompute_case(case)
    comparisons = {
        "max_mass_drift_rel": case["max_mass_drift_rel"],
        "final_mass_drift_rel": case["final_mass_drift_rel"],
        "momentum_resid_rel": case["max_momentum_resid_rel"],
        "max_speed_seen": case["max_speed_seen"],
        "s_per_step": case["s_per_step"],
    }
    for key, recorded in comparisons.items():
        _require(_close(replay[key], recorded), f"{path}.{key} is inconsistent with raw fields")
    _require(
        _close(replay["global_momentum_drift_max"], EXPECTED_GLOBAL_MOMENTUM_MAX[index]),
        f"{path}.global momentum drift differs from the pinned source replay",
    )
    expected_flags = {
        "mass_ok": replay["mass_ok"],
        "momentum_ok": replay["momentum_ok"],
        "finite_ok": replay["finite_ok"],
        "positive_ok": replay["positive_ok"],
        "speed_ok": replay["speed_ok"],
        "pass": replay["pass"],
    }
    for key, expected in expected_flags.items():
        _require(case[key] is expected, f"{path}.{key} is inconsistent with the gate")
    _require(case["finite"] is replay["finite_ok"], f"{path}.finite is inconsistent")
    _require(case["positive"] is replay["positive_ok"], f"{path}.positive is inconsistent")

    failure = case["first_failure"]
    if failure is not None:
        _require(isinstance(failure, dict), f"{path}.first_failure must be an object or null")
        _require(set(failure) == {"step", "mass_drift_rel", "momentum_resid_rel", "finite", "minimum_population", "max_speed_seen"}, f"{path}.first_failure keys are invalid")
        step = failure["step"]
        _require(isinstance(step, int) and not isinstance(step, bool) and 1 <= step <= 200, f"{path}.first_failure.step is invalid")
        _require(_close(failure["mass_drift_rel"], case["drift_history"][step - 1]), f"{path}.first_failure mass is inconsistent")
        first_mass = replay["first_mass_failure_step"]
        _require(first_mass is None or first_mass >= step, f"{path}.first_failure occurs after an earlier mass failure")

    expected_last_shape = {1: [8, 8, 8], 2: [10, 10, 10], 3: [14, 14, 14], 4: [22, 22, 22]}[expected_levels]
    _require(isinstance(case["allocated_shapes"], list) and len(case["allocated_shapes"]) == expected_levels + 1, f"{path}.allocated_shapes length is invalid")
    _require(case["allocated_shapes"][-1] == expected_last_shape, f"{path}.allocated_shapes final shape is invalid")
    return replay


def _function_source(source: str, tree: ast.Module, name: str) -> str:
    node = next((item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name), None)
    _require(node is not None, f"tool source is missing function {name}")
    return ast.get_source_segment(source, node) or ""


def _validate_tool_source(source: str) -> dict[str, Any]:
    _require(hashlib.sha256(source.encode("utf-8")).hexdigest() == SOURCE_SHA256["tool"], "tool source hash mismatch")
    tree = ast.parse(source)
    speed_source = _function_source(source, tree, "_max_speed")
    initial_source = _function_source(source, tree, "_initial_field")
    _require("speed = (momentum / rho.unsqueeze(0)).abs()" in speed_source, "tool speed metric is not the expected component maximum")
    _require("return float(speed.max().item())" in speed_source, "tool speed metric return is not the expected component maximum")
    _require("torch.manual_seed(seed)" in initial_source, "tool initial field no longer records the seed call")
    random_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.startswith("torch.rand") or name.startswith("torch.randint"):
                random_calls.append(name)
    _require(not random_calls, "tool initial field unexpectedly draws random values")
    return {
        "speed_metric": "maximum absolute Cartesian component, not Euclidean |u|",
        "seed_affects_field": False,
        "random_draw_calls": random_calls,
    }


def validate_snapshot(snapshot: Any) -> dict[str, Any]:
    _require(isinstance(snapshot, dict), "snapshot must be an object")
    _require(set(snapshot) == SNAPSHOT_KEYS, "snapshot keys differ from the X109 contract")
    _require(snapshot["schema"] == SNAPSHOT_SCHEMA, "snapshot schema mismatch")
    _require(snapshot["lane"] == LANE, "snapshot lane mismatch")
    _require(snapshot["source_commits"] == SOURCE_COMMITS, "snapshot source commits mismatch")
    _require(snapshot["source_sha256"] == SOURCE_SHA256, "snapshot source hashes mismatch")
    artifact = snapshot["artifact"]
    _require(isinstance(artifact, dict), "snapshot artifact must be an object")
    _require(set(artifact) == {"schema", "created_at", "steps", "root_size", "seed", "gates", "cases", "all_pass", "n_pass", "n_cases", "negative_control"}, "artifact top-level keys are invalid")
    _require(artifact["schema"] == "x91.nested_amr_long_horizon_stability.v1", "artifact schema mismatch")
    _require(artifact["steps"] == 200 and artifact["root_size"] == 8 and artifact["seed"] == 23, "artifact global parameters mismatch")
    _require(artifact["gates"] == GATES, "artifact global gates mismatch")
    _require(isinstance(artifact["cases"], list) and len(artifact["cases"]) == 8, "artifact must contain eight cases")
    replays = [_validate_case(case, index) for index, case in enumerate(artifact["cases"])]
    n_pass = sum(1 for case in artifact["cases"] if case["pass"])
    _require(artifact["n_cases"] == 8 and artifact["n_pass"] == n_pass, "artifact summary counts are inconsistent")
    _require(artifact["all_pass"] is (n_pass == 8), "artifact all_pass is inconsistent")
    control = artifact["negative_control"]
    _require(isinstance(control, dict) and set(control) == {"mass", "momentum", "mass_only_pass", "momentum_aware_pass", "expected", "pass"}, "negative control keys are invalid")
    _require(_close(control["mass"], 0.0, abs_tol=1.0e-15), "negative control mass is not zero")
    _require(isinstance(control["momentum"], list) and len(control["momentum"]) == 3, "negative control momentum shape is invalid")
    _require(_close(control["momentum"][0], 1.0, abs_tol=1.0e-15), "negative control x momentum is not unit")
    _require(all(_close(value, 0.0, abs_tol=1.0e-15) for value in control["momentum"][1:]), "negative control transverse momentum is not zero")
    _require(control["mass_only_pass"] is True and control["momentum_aware_pass"] is False and control["pass"] is True, "negative control flags are invalid")

    prereg = snapshot["prereg"]
    _require(isinstance(prereg, dict), "preregistration must be an object")
    _require("updates" not in prereg, "preregistration unexpectedly contains updates")
    _require("12x12x14" in prereg.get("hypothesis", ""), "preregistration root-shape hypothesis is missing")
    _require("12x12x14" in prereg.get("distinguishing_experiment", ""), "preregistration experiment root shape is missing")
    _require(any("0 remote jobs" in run for run in prereg.get("planned_runs", [])), "preregistration remote-job plan is missing")
    _require(isinstance(snapshot["markdown_excerpt"], list) and all(isinstance(line, str) for line in snapshot["markdown_excerpt"]), "markdown excerpt is invalid")
    excerpt = "\n".join(snapshot["markdown_excerpt"])
    for claim in ("单调增长", "系统性偏差", "FAIL(质量)", "max |u|"):
        _require(claim in excerpt, f"markdown excerpt is missing claim: {claim}")
    _require(isinstance(snapshot["tests_source"], str), "tests source is missing")
    _require(hashlib.sha256(snapshot["tests_source"].encode("utf-8")).hexdigest() == SOURCE_SHA256["tests"], "tests source hash mismatch")
    tool_review = _validate_tool_source(snapshot["tool_source"])
    return {"case_replays": replays, "tool_review": tool_review}


def _initial_field_probe(tool_source: str, artifact: dict[str, Any]) -> dict[str, Any]:
    import torch

    namespace: dict[str, Any] = {"__name__": "x109_snapshot_tool"}
    exec(compile(tool_source, "<x91-tool-snapshot>", "exec"), namespace)
    field23 = namespace["_initial_field"](8, torch.float64, 23)
    field24 = namespace["_initial_field"](8, torch.float64, 24)
    component = namespace["_max_speed"](field23)
    values = field23.to(dtype=torch.float64)
    directions = namespace["C"].to(dtype=torch.float64)
    rho = values.sum(dim=0)
    momentum = (values.unsqueeze(1) * directions[:, :, None, None, None]).sum(dim=0)
    velocity = momentum / rho.unsqueeze(0)
    euclidean = float(torch.sqrt(velocity.square().sum(dim=0)).max().item())
    return {
        "component_max_initial": component,
        "euclidean_max_initial": euclidean,
        "euclidean_over_component_minus_one": euclidean / component - 1.0,
        "seed_23_equals_seed_24": bool(torch.equal(field23, field24)),
        "artifact_max_component_over_200_steps": max(
            max(case["speed_history"]) for case in artifact["cases"]
        ),
        "euclidean_200_step": "not_run; archived speed history stores only the component metric",
    }


def _existing_tests_review(tests_source: str) -> dict[str, Any]:
    tree = ast.parse(tests_source)
    tests = [node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
    injected = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "test_gate_flags_injected_mass_drift")
    injected_source = ast.get_source_segment(tests_source, injected) or ""
    short = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "test_short_real_run_passes_all_gates")
    short_source = ast.get_source_segment(tests_source, short) or ""
    return {
        "test_count": len(tests),
        "test_names": tests,
        "injected_mass_test_recomputes_flags_manually": all(
            token in injected_source for token in ('case["mass_ok"] =', 'case["pass"] =')
        ),
        "short_real_run_is_L1_float64_20_steps": all(
            token in short_source for token in ("run_case(1, torch.float64, steps=20", "root_size=8", "seed=23")
        ),
        "covered_invariants": [
            "strict nesting and reflux configuration",
            "initial field finite/positive",
            "moment readout",
            "negative control",
            "one short L1 float64 run",
        ],
        "missing_checks": [
            "float32 long-horizon gate",
            "multi-level long-horizon gate",
            "global momentum drift gate",
            "Euclidean speed norm",
            "seed semantics",
            "preregistration fidelity",
            "artifact provenance and semantic mutation rejection",
        ],
    }


def audit_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    validated = validate_snapshot(snapshot)
    replays = validated["case_replays"]
    artifact = snapshot["artifact"]
    float32 = [row for row in replays if row["dtype"] == "float32"]
    summary = {
        "n_cases": len(replays),
        "n_pass": sum(1 for row in replays if row["pass"]),
        "all_pass": all(row["pass"] for row in replays),
        "max_relative_replay_difference": max(
            value
            for row in replays
            for value in row["relative_differences"].values()
            if value is not None
        ),
        "float32_mass_failures": sum(1 for row in float32 if not row["mass_ok"]),
        "float32_ledger_momentum_failures": sum(1 for row in float32 if not row["momentum_ok"]),
        "float32_global_momentum_failures": sum(1 for row in float32 if row["global_momentum_drift_max"] > GATES["momentum_resid_rel_limit"]),
        "momentum_gate_global_false_accepts": sum(1 for row in float32 if row["momentum_gate_global_false_accept"]),
        "float32_nonmonotone_histories": sum(1 for row in float32 if not row["drift_monotone_nondecreasing"]),
        "float32_drift_decrease_counts": [row["drift_decrease_count"] for row in float32],
        "float32_global_momentum_max": [row["global_momentum_drift_max"] for row in float32],
        "max_mass_drift_float64": max(row["max_mass_drift_rel"] for row in replays if row["dtype"] == "float64"),
        "max_mass_drift_float32": max(row["max_mass_drift_rel"] for row in replays if row["dtype"] == "float32"),
        "source_mutations_declared": len(SOURCE_MUTATION_KINDS),
        "evidence_mutations_declared": len(EVIDENCE_MUTATION_KINDS),
        "total_mutations_declared": len(SOURCE_MUTATION_KINDS) + len(EVIDENCE_MUTATION_KINDS),
    }
    prereg = snapshot["prereg"]
    fidelity = {
        "preregistered_root_shape": [12, 12, 14],
        "artifact_root_shape": artifact["cases"][0]["root_shape"],
        "root_shape_matches": False,
        "updates_present": "updates" in prereg,
        "preregistered_remote_jobs": 0,
        "artifact_job_metadata_present": any("job" in key.lower() for key in artifact),
        "classification": "exploratory; preregistered validation claim is not supported",
    }
    probe = _initial_field_probe(snapshot["tool_source"], artifact)
    findings = [
        {
            "id": "F1",
            "severity": "high",
            "title": "Preregistration fidelity is broken",
            "evidence": fidelity,
            "affected_scope": "All eight X91 long-horizon cases",
            "reproduction": "Compare prereg hypothesis/distinguishing_experiment root shape 12x12x14 with artifact root_shape [8,8,8]; prereg has no updates array.",
            "remediation": "Append a dated prereg update describing the root-shape change and rerun, or relabel the existing run exploratory.",
        },
        {
            "id": "F2",
            "severity": "high",
            "title": "The monotonic float32 drift claim is false",
            "evidence": {
                "nonmonotone_cases": summary["float32_nonmonotone_histories"],
                "decrease_counts": summary["float32_drift_decrease_counts"],
                "cases": [
                    {"levels": row["levels"], "decreases": row["drift_decrease_count"], "max_drop": row["drift_max_drop"]}
                    for row in float32
                ],
            },
            "affected_scope": "X91 markdown, findings, and commit conclusion",
            "reproduction": "Count drift_history[i] < drift_history[i-1] for each float32 case.",
            "remediation": "Replace 'monotonically grows' with 'maximum occurs at step 200 but histories contain 22-25 decreases'; remove the unsupported random-rounding exclusion.",
        },
        {
            "id": "F3",
            "severity": "high",
            "title": "The momentum gate accepts a globally nonconservative case",
            "evidence": {
                "global_momentum_failures": summary["float32_global_momentum_failures"],
                "ledger_momentum_failures": summary["float32_ledger_momentum_failures"],
                "false_accept_cases": [
                    {"levels": row["levels"], "ledger_resid_rel": row["momentum_resid_rel"], "global_momentum_max": row["global_momentum_drift_max"]}
                    for row in float32
                    if row["momentum_gate_global_false_accept"]
                ],
            },
            "affected_scope": "Momentum-conservation gate semantics",
            "reproduction": "Compute abs(final_p - initial_p)/abs(initial_mass) from stored moments and compare with the 1e-8 gate.",
            "remediation": "Gate and report global momentum drift in addition to reflux-ledger residual; retain both metrics with distinct names.",
        },
        {
            "id": "F4",
            "severity": "medium",
            "title": "The result table omits two momentum failures",
            "evidence": {
                "float32_ledger_momentum_failures": summary["float32_ledger_momentum_failures"],
                "failed_levels": [row["levels"] for row in float32 if not row["momentum_ok"]],
                "prose_labels_all_float32_FAIL_mass_only": True,
            },
            "affected_scope": "X91 human-readable result table and summary",
            "reproduction": "Read momentum_ok for levels 3 and 4 float32 and compare with the FAIL(质量) labels.",
            "remediation": "Label levels 3 and 4 as mass+momentum failures and state 2/4 ledger momentum failures explicitly.",
        },
        {
            "id": "F5",
            "severity": "medium",
            "title": "The speed bound is a component maximum, not |u|",
            "evidence": probe,
            "affected_scope": "Stability metric wording and any reuse of the 0.2 bound",
            "reproduction": "Evaluate the archived _max_speed on the initial field and independently compute max sqrt(ux^2+uy^2+uz^2).",
            "remediation": "Rename the metric max|u_i| or change the implementation to Euclidean |u| and regenerate evidence.",
        },
        {
            "id": "F6",
            "severity": "medium",
            "title": "The artifact cannot independently reproduce momentum or per-level stability aggregates",
            "evidence": {
                "stored_per_step_ledger_residuals": False,
                "stored_per_level_finite_positive_speed": False,
                "stored_source_hashes": False,
                "stored_command_or_runtime_identity": False,
            },
            "affected_scope": "Evidence provenance and independent review",
            "reproduction": "Inspect artifact and case keys; only aggregate momentum residual and aggregate finite/positive/min-population are present.",
            "remediation": "Store per-step ledger moments, per-level stability records, source hashes, command, and runtime identity in the next evidence version.",
        },
        {
            "id": "F7",
            "severity": "low",
            "title": "The recorded seed does not affect the initial field",
            "evidence": probe,
            "affected_scope": "Reproducibility wording",
            "reproduction": "Call the archived _initial_field with seeds 23 and 24 and compare tensors; inspect AST for random draw calls.",
            "remediation": "State that the field is deterministic and seed-independent, or introduce an actual seeded perturbation.",
        },
        {
            "id": "F8",
            "severity": "medium",
            "title": "The injected-mass test is tautological and long-horizon gates are untested",
            "evidence": _existing_tests_review(snapshot["tests_source"]),
            "affected_scope": "X91 test suite",
            "reproduction": "Inspect test_gate_flags_injected_mass_drift: it mutates the output dictionary and recomputes the same flags manually; the only real run is L1 float64 for 20 steps.",
            "remediation": "Factor the gate into a pure function, test it directly, and add float32/multi-level long-horizon and evidence-contract tests.",
        },
    ]
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "source_commits": SOURCE_COMMITS,
        "source_sha256": SOURCE_SHA256,
        "source_snapshot_canonical_sha256": canonical_sha256(snapshot),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "suboff_ct_claim": False,
            "stationarity_claim": False,
            "description": "Static and initial-field adversarial audit of unmerged X91 long-horizon nested-AMR evidence",
        },
        "independence_limitations": [
            "Same executor/model family; no second model or external reviewer has repeated this audit.",
            "The X91 artifact, preregistration, tool source, tests source, and claim excerpt are embedded in a hash-bound snapshot because the source files are absent from main.",
            "No 200-step solver rerun, per-step ledger replay, or experimental comparison was performed.",
        ],
        "preregistration_fidelity": fidelity,
        "case_replay": replays,
        "summary": summary,
        "initial_field_probe": probe,
        "existing_tests_review": _existing_tests_review(snapshot["tests_source"]),
        "findings": findings,
        "checks_not_run": [
            "200-root-step solver rerun",
            "per-step reflux-ledger residual reproduction",
            "per-level finite/positive/speed history reproduction",
            "Euclidean speed over the 200-step horizon",
            "SUBOFF C_T or experimental accuracy assessment",
        ],
        "disposition": "request changes before merging X91 long-horizon evidence",
    }


def scientific_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key != "generated_at"}


def validate_audit_evidence(
    evidence: Any,
    snapshot: dict[str, Any],
    expected: dict[str, Any] | None = None,
) -> None:
    _require(isinstance(evidence, dict), "audit evidence must be an object")
    _require(set(evidence) == AUDIT_KEYS, "audit evidence keys differ from the X109 contract")
    _require(evidence["schema"] == SCHEMA and evidence["lane"] == LANE, "audit identity mismatch")
    _require(evidence["source_commits"] == SOURCE_COMMITS, "audit source commits mismatch")
    _require(evidence["source_sha256"] == SOURCE_SHA256, "audit source hashes mismatch")
    _require(evidence["source_snapshot_canonical_sha256"] == canonical_sha256(snapshot), "audit snapshot hash mismatch")
    _require(isinstance(evidence["generated_at"], str) and evidence["generated_at"], "audit timestamp is missing")
    recomputed = expected if expected is not None else audit_snapshot(snapshot)
    _require(canonical_bytes(scientific_payload(evidence)) == canonical_bytes(recomputed), "audit evidence differs from independent recomputation")


def build_audit(snapshot: dict[str, Any]) -> dict[str, Any]:
    audit = audit_snapshot(snapshot)
    audit["generated_at"] = datetime.now(timezone.utc).isoformat()
    return audit


def _fmt(value: float) -> str:
    return f"{value:.6e}"


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X109 — independent adversarial audit of X91 long-horizon nested-AMR evidence",
        "",
        "## Scope and method",
        "",
        "The audit reconstructs every derivable scalar from the embedded X91 artifact, checks preregistration and prose consistency, probes the archived initial-field speed norm and seed semantics, and reviews the existing tests. It performs **0 solver steps**, **0 remote jobs**, and makes no `C_T`, stationarity, or experimental-accuracy claim.",
        "",
        "Reviewed source commits: artifact `094608ed778eb`, tool `7a83fe02b67d`. Full file SHA-256 values and the hash-bound source snapshot are recorded in the JSON evidence.",
        "",
        "## Independent replay",
        "",
        "| levels | dtype | max mass drift | final mass drift | ledger momentum resid | global momentum max | max component speed | pass | drift decreases |",
        "|---:|---|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for row in audit["case_replay"]:
        lines.append(
            f"| {row['levels']} | {row['dtype']} | {_fmt(row['max_mass_drift_rel'])} | {_fmt(row['final_mass_drift_rel'])} | {_fmt(row['momentum_resid_rel'])} | {_fmt(row['global_momentum_drift_max'])} | {_fmt(row['max_speed_seen'])} | {row['pass']} | {row['drift_decrease_count']} |"
        )
    lines.extend(
        [
            "",
            f"- Maximum relative replay difference: **{summary['max_relative_replay_difference']:.3e}**.",
            f"- Cases passing the stored gate: **{summary['n_pass']}/{summary['n_cases']}**.",
            f"- Float32 mass failures: **{summary['float32_mass_failures']}/4**.",
            f"- Float32 ledger-momentum failures: **{summary['float32_ledger_momentum_failures']}/4**.",
            f"- Float32 global-momentum failures: **{summary['float32_global_momentum_failures']}/4**.",
            f"- Momentum-gate global false accepts: **{summary['momentum_gate_global_false_accepts']}**.",
            f"- Nonmonotone float32 histories: **{summary['float32_nonmonotone_histories']}/4**; decrease counts **{summary['float32_drift_decrease_counts']}**.",
            f"- Declared mutation gate: **{summary['total_mutations_declared']}** cases ({summary['source_mutations_declared']} source + {summary['evidence_mutations_declared']} evidence).",
            "",
            "## Preregistration fidelity",
            "",
            f"- Preregistered root shape: **{audit['preregistration_fidelity']['preregistered_root_shape']}**.",
            f"- Artifact root shape: **{audit['preregistration_fidelity']['artifact_root_shape']}**.",
            f"- Updates present: **{audit['preregistration_fidelity']['updates_present']}**.",
            f"- Classification: **{audit['preregistration_fidelity']['classification']}**.",
            "",
            "## Initial-field probe",
            "",
            f"- Archived metric, maximum absolute component: **{audit['initial_field_probe']['component_max_initial']:.12g}**.",
            f"- Independent Euclidean maximum: **{audit['initial_field_probe']['euclidean_max_initial']:.12g}**.",
            f"- Euclidean increase over component metric: **{100.0 * audit['initial_field_probe']['euclidean_over_component_minus_one']:.6f}%**.",
            f"- Seed 23 equals seed 24: **{audit['initial_field_probe']['seed_23_equals_seed_24']}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                f"- Evidence: `{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`",
                f"- Affected scope: {finding['affected_scope']}.",
                f"- Reproduction: {finding['reproduction']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## Checks not run", ""])
    lines.extend(f"- {item}." for item in audit["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}**.",
            "",
            "The stored mass summaries replay exactly, but the preregistration, monotonicity claim, momentum-gate semantics, speed wording, and evidence provenance require correction before merge. The stability conclusion may still hold, but the archived component metric is not the claimed Euclidean `|u|`.",
            "",
            "Status: **待独立复核**.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x109_x91_long_horizon_audit.py --check",
            "PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x109_test_x91_long_horizon_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(snapshot: dict[str, Any]) -> dict[str, Any]:
    audit = build_audit(snapshot)
    EVIDENCE.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    MARKDOWN.write_text(render_markdown(audit), encoding="utf-8")
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and validate committed evidence")
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    parser.add_argument("--md", type=Path, default=MARKDOWN)
    args = parser.parse_args(argv)
    snapshot = load_json(SNAPSHOT)
    if args.check:
        evidence = load_json(EVIDENCE)
        validate_audit_evidence(evidence, snapshot)
        print(json.dumps({"passed": True, "n_cases": evidence["summary"]["n_cases"], "n_findings": len(evidence["findings"]), "disposition": evidence["disposition"]}, ensure_ascii=False))
        return 0
    audit = build_audit(snapshot)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"passed": True, "n_cases": audit["summary"]["n_cases"], "n_findings": len(audit["findings"]), "disposition": audit["disposition"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
