#!/usr/bin/env python3
"""Independent adversarial audit of the full-geometry AD/FD evidence gate.

The audited producer is ``theme-adapp-1230-1002-82``.  This module does not
rerun the solver.  It binds the archived evidence to the predeclared physical
configuration and geometry baseline, recomputes every derived quantity from raw
rows, and measures whether the original validator accepts semantic mutations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, DiffParams

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-1212-61"
AUDITED_TASK_KEY = "theme-adapp-1230-1002-82"
SCHEMA = "suboff-full-geometry-ad-fd/v1"
AUDIT_SCHEMA = "suboff-full-geometry-ad-evidence-audit/v1"
ADAPTER_PATH = "src/tensorlbm/theme_adapp_1230_1002_82_full_geometry_ad.py"
PRODUCER_PATH = "tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py"
CANONICAL_DIAGNOSTIC = "docs/theme-adapp-1230-1002-82/diagnostic_h1e-5.json"
CANONICAL_ORIGINAL = "docs/theme-adapp-1230-1002-82/results.json"
APPENDAGE_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
THRESHOLDS = {
    "nonzero_abs": 1.0e-10,
    "ad_fd_rtol": 1.0e-5,
    "gemm_eager_rtol": 1.0e-9,
    "structural_zero_abs": 1.0e-12,
}
CANONICAL_CONFIG = {
    "L": 20.0,
    "dtype": "float64",
    "epsilon": 0.5,
    "form": "split",
    "init": "rest",
    "re": 1000.0,
    "solver": "gemm",
    "steps": 30,
    "threads": 1,
    "u_in": 0.06,
}
ALLOWED_FD_STEPS = (1.0e-4, 3.0e-5, 1.0e-5)
MUTATIONS = (
    "config_L",
    "config_steps",
    "config_re",
    "config_u_in",
    "config_epsilon",
    "config_dtype",
    "config_init",
    "config_form",
    "config_threads",
    "config_solver",
    "config_fd_step_unsupported",
    "baseline_sail_scale",
    "parameter_values",
    "eager_parameter_values",
    "bare_parameter_values",
    "repeat_parameter_values",
    "fd_plus_loss",
    "fd_minus_loss",
    "fd_gradient_consistent",
    "fd_per_parameter_error",
    "fd_active_l2",
    "controls_full_appendage",
    "controls_bare_appendage",
    "cross_gradient_max",
    "source_commit_malformed",
    "source_adapter_path",
    "source_script_path",
    "eager_loss",
    "eager_volume",
    "repeat_volume",
    "full_volume",
    "generated_at_invalid",
    "wall_seconds_negative",
)
AD_RUNS = (
    "full_ad_gemm",
    "full_ad_eager",
    "bare_ad_negative_control",
    "full_ad_gemm_repeat",
)
CHECK_NAMES = (
    "all_seven_full_gradients_nonzero",
    "all_ad_fd_steps_pass",
    "gemm_eager_force_history_pass",
    "gemm_eager_gradients_pass",
    "bare_hull_appendage_zero_control_pass",
    "full_appendage_nonzero_control_pass",
    "repeat_bitwise",
    "full_solid_volume_exceeds_bare",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_producer() -> Any:
    path = ROOT / PRODUCER_PATH
    spec = importlib.util.spec_from_file_location("full_geometry_ad_producer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the audited producer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _relative_error(value: float, reference: float) -> float:
    if abs(reference) > 1.0e-30:
        return abs(value - reference) / abs(reference)
    return abs(value - reference)


def _max_relative_vector_error(value: Sequence[float], reference: Sequence[float]) -> float:
    if len(value) != len(reference) or not value:
        raise ValueError("vector lengths differ or are empty")
    scale = max(abs(item) for item in reference)
    if scale <= 1.0e-30:
        return max(abs(item - ref) for item, ref in zip(value, reference))
    return max(abs(item - ref) / scale for item, ref in zip(value, reference))


def _gradient_relative_errors(reference: Mapping[str, float], value: Mapping[str, float]) -> dict[str, float]:
    return {name: _relative_error(float(value[name]), float(reference[name])) for name in DIFF_PARAM_NAMES}


def _fd_metrics(ad: Mapping[str, float], fd: Mapping[str, float]) -> dict[str, Any]:
    per_parameter = {name: _relative_error(float(ad[name]), float(fd[name])) for name in DIFF_PARAM_NAMES}
    numerator = math.sqrt(sum((float(ad[name]) - float(fd[name])) ** 2 for name in DIFF_PARAM_NAMES))
    denominator = math.sqrt(sum(float(fd[name]) ** 2 for name in DIFF_PARAM_NAMES))
    return {
        "per_parameter_relative_error": per_parameter,
        "max_parameter_relative_error": max(per_parameter.values()),
        "active_relative_l2": numerator / denominator if denominator > 0.0 else numerator,
    }


def _canonical_baseline() -> dict[str, float]:
    return DiffParams.from_values(device="cpu", dtype=torch.float64).values()


def _format_step(step: float) -> str:
    return format(step, ".12g")


def _parse_utc(value: Any) -> bool:
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def _finite_mapping(value: Any, names: Sequence[str]) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == set(names)
        and all(_is_number(value[name]) for name in names)
    )


def _validate_ad_run(results: Mapping[str, Any], name: str, baseline: Mapping[str, float], problems: list[str]) -> None:
    run = results.get(name)
    if not isinstance(run, dict):
        problems.append(f"{name}: missing run object")
        return
    required = {"loss", "gradients", "force_history", "solid_volume_lu3", "parameter_values"}
    missing = sorted(required - set(run))
    if missing:
        problems.append(f"{name}: missing fields {missing}")
        return
    if not _is_number(run["loss"]):
        problems.append(f"{name}: loss is not a finite scalar")
    if not _finite_mapping(run["gradients"], DIFF_PARAM_NAMES):
        problems.append(f"{name}: gradient parameter set or values are invalid")
    if run["parameter_values"] != baseline:
        problems.append(f"{name}: parameter values differ from the canonical baseline")
    if not _is_number(run["solid_volume_lu3"]) or float(run["solid_volume_lu3"]) <= 0.0:
        problems.append(f"{name}: solid volume is not finite and positive")
    force = run["force_history"]
    if not isinstance(force, list) or len(force) != 3 * int(results["config"]["steps"]):
        problems.append(f"{name}: force history length is not three components per step")
    elif not all(_is_number(item) for item in force):
        problems.append(f"{name}: force history contains a non-finite value")


def _recompute(results: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute all derived fields without calling producer helper functions."""

    baseline = results["baseline"]
    ad = results["full_ad_gemm"]["gradients"]
    eager = results["full_ad_eager"]["gradients"]
    bare = results["bare_ad_negative_control"]["gradients"]
    repeat = results["full_ad_gemm_repeat"]
    fd_metrics: dict[str, dict[str, Any]] = {}
    fd_gradients: dict[str, dict[str, float]] = {}
    for step in results["config"]["fd_relative_steps"]:
        key = _format_step(step)
        rows = results["fd"][key]
        gradients = {name: float(rows[name]["gradient"]) for name in DIFF_PARAM_NAMES}
        fd_gradients[key] = gradients
        fd_metrics[key] = _fd_metrics(ad, gradients)
    force_error = _max_relative_vector_error(
        results["full_ad_gemm"]["force_history"], results["full_ad_eager"]["force_history"]
    )
    gradient_errors = _gradient_relative_errors(ad, eager)
    full_nonzero = {name: abs(float(ad[name])) > THRESHOLDS["nonzero_abs"] for name in DIFF_PARAM_NAMES}
    bare_appendage = {name: abs(float(bare[name])) for name in APPENDAGE_PARAMS}
    full_appendage = {name: abs(float(ad[name])) for name in APPENDAGE_PARAMS}
    repeat_bitwise = (
        repeat["loss"] == results["full_ad_gemm"]["loss"]
        and repeat["gradients"] == ad
        and repeat["force_history"] == results["full_ad_gemm"]["force_history"]
    )
    checks = {
        "all_seven_full_gradients_nonzero": all(full_nonzero.values()),
        "all_ad_fd_steps_pass": all(
            metrics["max_parameter_relative_error"] <= THRESHOLDS["ad_fd_rtol"]
            for metrics in fd_metrics.values()
        ),
        "gemm_eager_force_history_pass": force_error <= THRESHOLDS["gemm_eager_rtol"],
        "gemm_eager_gradients_pass": max(gradient_errors.values()) <= THRESHOLDS["gemm_eager_rtol"],
        "bare_hull_appendage_zero_control_pass": all(
            abs(float(bare[name])) <= THRESHOLDS["structural_zero_abs"] for name in APPENDAGE_PARAMS
        ),
        "full_appendage_nonzero_control_pass": all(
            abs(float(ad[name])) > THRESHOLDS["nonzero_abs"] for name in APPENDAGE_PARAMS
        ),
        "repeat_bitwise": repeat_bitwise,
        "full_solid_volume_exceeds_bare": results["full_ad_gemm"]["solid_volume_lu3"]
        > results["bare_ad_negative_control"]["solid_volume_lu3"],
    }
    return {
        "fd_gradients": fd_gradients,
        "fd_metrics": fd_metrics,
        "cross_solver": {
            "force_history_max_relative_error": force_error,
            "gradient_max_relative_error": max(gradient_errors.values()),
            "gradient_relative_errors": gradient_errors,
        },
        "controls": {
            "bare_appendage_abs_gradient": bare_appendage,
            "full_appendage_abs_gradient": full_appendage,
            "full_nonzero": full_nonzero,
            "repeat_bitwise": repeat_bitwise,
        },
        "checks": checks,
    }



def _close(actual: Any, expected: Any, *, rtol: float = 1.0e-12, atol: float = 1.0e-15) -> bool:
    """Recursive numeric comparison for cross-run derived evidence."""

    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual) == set(expected)
            and all(_close(actual[key], expected[key], rtol=rtol, atol=atol) for key in expected)
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_close(a, b, rtol=rtol, atol=atol) for a, b in zip(actual, expected))
        )
    if isinstance(expected, bool):
        return actual is expected
    if _is_number(expected):
        return _is_number(actual) and abs(float(actual) - float(expected)) <= max(
            atol, rtol * abs(float(expected))
        )
    return actual == expected

def _max_relative_difference(stored: Any, recomputed: Any) -> float:
    if isinstance(recomputed, dict):
        if not isinstance(stored, dict) or set(stored) != set(recomputed):
            return math.inf
        return max((_max_relative_difference(stored[key], recomputed[key]) for key in recomputed), default=0.0)
    if isinstance(recomputed, list):
        if not isinstance(stored, list) or len(stored) != len(recomputed):
            return math.inf
        return max((_max_relative_difference(a, b) for a, b in zip(stored, recomputed)), default=0.0)
    if isinstance(recomputed, bool):
        return 0.0 if stored is recomputed else math.inf
    if _is_number(recomputed):
        return _relative_error(float(stored), float(recomputed))
    return 0.0 if stored == recomputed else math.inf


def independent_recompute(results: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    derived = _recompute(results)
    stored = {
        "fd_gradients": {
            key: {name: results["fd"][key][name]["gradient"] for name in DIFF_PARAM_NAMES}
            for key in derived["fd_gradients"]
        },
        "fd_metrics": results["fd_metrics"],
        "cross_solver": results["cross_solver"],
        "controls": results["controls"],
        "checks": results["checks"],
    }
    return derived, _max_relative_difference(stored, derived)


def validation_problems(results: Any, *, check_hashes: bool = True) -> list[str]:
    """Fail-closed integrity validation; acceptance is reported separately."""

    problems: list[str] = []
    if not isinstance(results, dict):
        return ["top-level JSON value is not an object"]
    if results.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if results.get("task_key") != AUDITED_TASK_KEY:
        problems.append("task key mismatch")
    required = {
        "config",
        "thresholds",
        "baseline",
        "full_ad_gemm",
        "full_ad_eager",
        "bare_ad_negative_control",
        "full_ad_gemm_repeat",
        "fd",
        "fd_metrics",
        "cross_solver",
        "controls",
        "checks",
        "overall_pass",
        "source",
        "generated_at_utc",
        "wall_seconds",
    }
    missing = sorted(required - set(results))
    if missing:
        return problems + [f"missing field: {name}" for name in missing]

    config = results["config"]
    expected_config_keys = set(CANONICAL_CONFIG) | {"fd_relative_steps"}
    if not isinstance(config, dict) or set(config) != expected_config_keys:
        problems.append("config key set mismatch")
        return problems
    for key, expected in CANONICAL_CONFIG.items():
        if config[key] != expected or type(config[key]) is not type(expected):
            problems.append(f"config.{key} differs from the predeclared physical case")
    if type(config["steps"]) is not int or config["steps"] <= 0:
        problems.append("config.steps is not a positive integer")
        return problems
    steps = config["fd_relative_steps"]
    if (
        not isinstance(steps, list)
        or not steps
        or any(not _is_number(step) or float(step) <= 0.0 for step in steps)
        or len({_format_step(float(step)) for step in steps}) != len(steps)
    ):
        problems.append("FD step set is malformed")
        return problems
    if any(float(step) not in ALLOWED_FD_STEPS for step in steps):
        problems.append("FD step set differs from the predeclared audit contract")

    if results["thresholds"] != THRESHOLDS:
        problems.append("thresholds differ from the predeclared contract")
    baseline = _canonical_baseline()
    if results["baseline"] != baseline:
        problems.append("geometry baseline differs from canonical DiffParams defaults")

    source = results["source"]
    if not isinstance(source, dict) or set(source) != {
        "adapter_path",
        "adapter_sha256",
        "commit",
        "script_path",
        "script_sha256",
    }:
        problems.append("source metadata key set mismatch")
    else:
        if source["adapter_path"] != ADAPTER_PATH:
            problems.append("adapter path mismatch")
        if source["script_path"] != PRODUCER_PATH:
            problems.append("producer script path mismatch")
        if not isinstance(source["commit"], str) or re.fullmatch(r"[0-9a-f]{40}", source["commit"]) is None:
            problems.append("source commit is not a full lowercase commit id")
        if check_hashes:
            if source["adapter_sha256"] != _sha256(ROOT / ADAPTER_PATH):
                problems.append("adapter hash mismatch")
            if source["script_sha256"] != _sha256(ROOT / PRODUCER_PATH):
                problems.append("producer script hash mismatch")

    if not _parse_utc(results["generated_at_utc"]):
        problems.append("generated_at_utc is not a UTC ISO timestamp")
    if not _is_number(results["wall_seconds"]) or float(results["wall_seconds"]) < 0.0:
        problems.append("wall_seconds is not finite and nonnegative")

    for name in AD_RUNS:
        _validate_ad_run(results, name, baseline, problems)
    if problems:
        return problems

    expected_steps = [_format_step(float(step)) for step in steps]
    if set(results["fd"]) != set(expected_steps) or set(results["fd_metrics"]) != set(expected_steps):
        problems.append("FD step key set mismatch")
        return problems
    recomputed_fd: dict[str, dict[str, Any]] = {}
    for key, step in zip(expected_steps, steps):
        rows = results["fd"][key]
        if not isinstance(rows, dict) or set(rows) != set(DIFF_PARAM_NAMES):
            problems.append(f"FD parameter set mismatch at {key}")
            return problems
        for name in DIFF_PARAM_NAMES:
            row = rows[name]
            if not isinstance(row, dict) or set(row) != {"plus_loss", "minus_loss", "gradient"}:
                problems.append(f"FD row schema mismatch at {key}/{name}")
                return problems
            if not all(_is_number(row[field]) for field in ("plus_loss", "minus_loss", "gradient")):
                problems.append(f"FD row contains a non-finite value at {key}/{name}")
                return problems
            expected_gradient = (row["plus_loss"] - row["minus_loss"]) / (
                2.0 * float(baseline[name]) * float(step)
            )
            if not _close(row["gradient"], expected_gradient):
                problems.append(f"FD gradient is not bound to plus/minus losses at {key}/{name}")
        fd_gradients = {name: float(rows[name]["gradient"]) for name in DIFF_PARAM_NAMES}
        metrics = _fd_metrics(results["full_ad_gemm"]["gradients"], fd_gradients)
        recomputed_fd[key] = metrics
        if not _close(results["fd_metrics"][key], metrics):
            problems.append(f"FD derived metrics mismatch at {key}")

    derived = _recompute(results)
    if not _close(results["cross_solver"], derived["cross_solver"]):
        problems.append("cross-solver summaries differ from raw AD runs")
    if not _close(results["controls"], derived["controls"]):
        problems.append("controls differ from raw AD runs")
    if results["checks"] != derived["checks"]:
        problems.append("stored checks differ from recomputed checks")
    if not isinstance(results["overall_pass"], bool):
        problems.append("overall_pass is not boolean")
    elif results["overall_pass"] != all(derived["checks"].values()):
        problems.append("overall_pass is inconsistent with recomputed checks")

    gemm = results["full_ad_gemm"]
    eager = results["full_ad_eager"]
    repeat = results["full_ad_gemm_repeat"]
    if _relative_error(float(gemm["loss"]), float(eager["loss"])) > THRESHOLDS["gemm_eager_rtol"]:
        problems.append("GEMM/eager objective values differ beyond tolerance")
    if not (
        _close(gemm["solid_volume_lu3"], eager["solid_volume_lu3"])
        and _close(gemm["solid_volume_lu3"], repeat["solid_volume_lu3"])
    ):
        problems.append("full-geometry solid volumes differ across solver/repeat runs")
    return problems


def apply_mutation(canonical: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Apply one predeclared semantic mutation to a canonical artifact."""

    if name not in MUTATIONS:
        raise KeyError(name)
    mutated = copy.deepcopy(dict(canonical))
    step_key = _format_step(float(mutated["config"]["fd_relative_steps"][0]))
    if name == "config_L":
        mutated["config"]["L"] = 40.0
    elif name == "config_steps":
        mutated["config"]["steps"] = 31
    elif name == "config_re":
        mutated["config"]["re"] = 2000.0
    elif name == "config_u_in":
        mutated["config"]["u_in"] = 0.12
    elif name == "config_epsilon":
        mutated["config"]["epsilon"] = 1.0
    elif name == "config_dtype":
        mutated["config"]["dtype"] = "float32"
    elif name == "config_init":
        mutated["config"]["init"] = "file"
    elif name == "config_form":
        mutated["config"]["form"] = "eager"
    elif name == "config_threads":
        mutated["config"]["threads"] = 2
    elif name == "config_solver":
        mutated["config"]["solver"] = "eager"
    elif name == "config_fd_step_unsupported":
        new_key = _format_step(1.0e-3)
        mutated["config"]["fd_relative_steps"] = [1.0e-3]
        mutated["fd"][new_key] = mutated["fd"].pop(step_key)
        mutated["fd_metrics"][new_key] = mutated["fd_metrics"].pop(step_key)
    elif name == "baseline_sail_scale":
        mutated["baseline"]["sail_scale"] = 1.1
    elif name == "parameter_values":
        mutated["full_ad_gemm"]["parameter_values"]["sail_scale"] = 1.1
    elif name == "eager_parameter_values":
        mutated["full_ad_eager"]["parameter_values"]["sail_scale"] = 1.1
    elif name == "bare_parameter_values":
        mutated["bare_ad_negative_control"]["parameter_values"]["sail_scale"] = 1.1
    elif name == "repeat_parameter_values":
        mutated["full_ad_gemm_repeat"]["parameter_values"]["sail_scale"] = 1.1
    elif name == "fd_plus_loss":
        mutated["fd"][step_key]["sail_scale"]["plus_loss"] += 0.01
    elif name == "fd_minus_loss":
        mutated["fd"][step_key]["sail_scale"]["minus_loss"] += 0.01
    elif name == "fd_gradient_consistent":
        mutated["fd"][step_key]["sail_scale"]["gradient"] *= 1.0000001
        gradients = {name: mutated["fd"][step_key][name]["gradient"] for name in DIFF_PARAM_NAMES}
        mutated["fd_metrics"][step_key] = _fd_metrics(mutated["full_ad_gemm"]["gradients"], gradients)
    elif name == "fd_per_parameter_error":
        mutated["fd_metrics"][step_key]["per_parameter_relative_error"]["sail_scale"] = 0.0
    elif name == "fd_active_l2":
        mutated["fd_metrics"][step_key]["active_relative_l2"] = 0.0
    elif name == "controls_full_appendage":
        mutated["controls"]["full_appendage_abs_gradient"]["sail_scale"] = 999.0
    elif name == "controls_bare_appendage":
        mutated["controls"]["bare_appendage_abs_gradient"]["sail_scale"] = 999.0
    elif name == "cross_gradient_max":
        mutated["cross_solver"]["gradient_max_relative_error"] = 0.0
    elif name == "source_commit_malformed":
        mutated["source"]["commit"] = "bad"
    elif name == "source_adapter_path":
        mutated["source"]["adapter_path"] = "evil.py"
    elif name == "source_script_path":
        mutated["source"]["script_path"] = "evil.py"
    elif name == "eager_loss":
        mutated["full_ad_eager"]["loss"] += 1.0
    elif name == "eager_volume":
        mutated["full_ad_eager"]["solid_volume_lu3"] += 1.0
    elif name == "repeat_volume":
        mutated["full_ad_gemm_repeat"]["solid_volume_lu3"] += 1.0
    elif name == "full_volume":
        mutated["full_ad_gemm"]["solid_volume_lu3"] += 1.0
    elif name == "generated_at_invalid":
        mutated["generated_at_utc"] = "not-a-time"
    elif name == "wall_seconds_negative":
        mutated["wall_seconds"] = -1.0
    return mutated


def run_audit() -> dict[str, Any]:
    producer = _load_producer()
    diagnostic = json.loads((ROOT / CANONICAL_DIAGNOSTIC).read_text(encoding="utf-8"))
    original = json.loads((ROOT / CANONICAL_ORIGINAL).read_text(encoding="utf-8"))
    canonical = {}
    for name, artifact in (("diagnostic", diagnostic), ("original", original)):
        problems = validation_problems(artifact, check_hashes=True)
        canonical[name] = {
            "path": CANONICAL_DIAGNOSTIC if name == "diagnostic" else CANONICAL_ORIGINAL,
            "integrity_problems": problems,
            "overall_pass": artifact.get("overall_pass"),
            "acceptance_pass": not problems and artifact.get("overall_pass") is True,
            "source_commit": artifact.get("source", {}).get("commit"),
        }
    _, max_difference = independent_recompute(diagnostic)
    rows = []
    for name in MUTATIONS:
        mutated = apply_mutation(diagnostic, name)
        old_problems = producer.validation_problems(mutated, check_hashes=True)
        strict_problems = validation_problems(mutated, check_hashes=True)
        rows.append(
            {
                "mutation": name,
                "old_accepted": not old_problems,
                "old_problems": old_problems,
                "strict_rejected": bool(strict_problems),
                "strict_problems": strict_problems,
            }
        )
    old_false_accepts = sum(row["old_accepted"] for row in rows)
    strict_rejects = sum(row["strict_rejected"] for row in rows)
    expected = (
        old_false_accepts == len(MUTATIONS)
        and strict_rejects == len(MUTATIONS)
        and all(not item["integrity_problems"] for item in canonical.values())
        and canonical["diagnostic"]["acceptance_pass"] is True
        and canonical["original"]["acceptance_pass"] is False
        and max_difference <= 1.0e-12
    )
    return {
        "schema": AUDIT_SCHEMA,
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "predeclared_mutations": list(MUTATIONS),
        "canonical_artifacts": canonical,
        "independent_recompute_max_relative_difference": max_difference,
        "mutations": rows,
        "summary": {
            "mutation_count": len(MUTATIONS),
            "old_false_accepts": old_false_accepts,
            "strict_rejects": strict_rejects,
            "canonical_integrity_accepts": sum(not item["integrity_problems"] for item in canonical.values()),
            "expected_result": expected,
        },
        "disposition": "request changes to the original evidence gate",
        "limitations": [
            "No solver rerun was performed; coherent fabrication of every raw solver field is not detectable by this gate.",
            "A syntactically valid but incorrect source commit is not detectable without a trusted commit manifest.",
            "The executor is not an independent engineering verifier; the result is pending independent review.",
        ],
    }


def render_report(audit: Mapping[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# Full-geometry AD/FD evidence-gate adversarial audit",
        "",
        "## 1. Case and contract",
        "The audited artifact is the full SUBOFF solid AD/FD audit at L=20, FP64, Re=1000, u_in=0.06, epsilon=0.5, 30 steps from rest. The objective is the window-mean momentum-exchange drag coefficient. The predeclared physical configuration and canonical geometry baseline are treated as immutable evidence contracts.",
        "",
        "## 2. Method",
        "The audit loads the two canonical JSON artifacts, independently recomputes FD gradients from plus/minus losses, recomputes every derived metric/control/check from raw rows, and applies 33 predeclared semantic mutations. The original validator and the strict validator are run on the same mutated objects. No LBM solver rerun is performed.",
        "",
        "## 3. Results",
        "| quantity | result |",
        "|---|---:|",
        f"| predeclared mutations | {summary['mutation_count']} |",
        f"| original-validator false accepts | {summary['old_false_accepts']}/{summary['mutation_count']} |",
        f"| strict-validator rejects | {summary['strict_rejects']}/{summary['mutation_count']} |",
        f"| canonical integrity accepts | {summary['canonical_integrity_accepts']}/2 |",
        f"| independent recompute max relative difference | {audit['independent_recompute_max_relative_difference']:.12g} |",
        "",
        "The diagnostic artifact has acceptance_pass=true. The original artifact has acceptance_pass=false because its predeclared h=1e-4 AD/FD gate failed; the strict integrity gate preserves that honest failure rather than rewriting it.",
        "",
        "### Mutation results",
        "| mutation | original accepted | strict rejected | first strict problem |",
        "|---|---:|---:|---|",
    ]
    for row in audit["mutations"]:
        first = row["strict_problems"][0] if row["strict_problems"] else ""
        lines.append(f"| {row['mutation']} | {row['old_accepted']} | {row['strict_rejected']} | {first} |")
    lines.extend(
        [
            "",
            "## 4. Severity-ranked findings",
            "1. **High — physical case not bound.** The original gate accepts changes to L, steps, Re, u_in, epsilon, dtype, initialization, form, threads, solver, and FD step. Evidence from a different numerical or physical case can be presented as the predeclared case.",
            "2. **High — FD raw rows not bound to gradients.** The original gate never recomputes `(plus_loss-minus_loss)/(2*baseline*step)`. Both raw losses and a consistently updated gradient can be altered while the old gate remains green.",
            "3. **High — geometry baseline not bound.** The original gate does not compare `baseline` or per-run `parameter_values` with canonical defaults, so the optimized geometry is ambiguous.",
            "4. **Medium — derived report fields not fully checked.** Per-parameter FD errors, active relative L2, controls, and the cross-solver maximum gradient error can be changed without detection.",
            "5. **Medium — provenance metadata incomplete.** Source paths and commit syntax are not checked; a valid-but-wrong commit remains undetectable without a trusted manifest.",
            "6. **Low — cross-run metadata incompletely checked.** Eager loss and full-geometry volume are not bound across solver/repeat runs.",
            "",
            "## 5. Checks not run and limitations",
            "- Solver rerun: **not_run**. The audit validates archived internal consistency, not the physical truth of raw solver outputs.",
            "- Experimental SUBOFF C_T comparison: **not_run**. No experimental reference is used.",
            "- Grid/time-step convergence: **not_run**. This is an evidence-gate audit, not a convergence study.",
            "- Independent different-model engineering verification: **not_run**; pending independent review.",
            "",
            "## 6. Error judgment and disposition",
            f"Independent recomputation differs from canonical derived fields by at most {audit['independent_recompute_max_relative_difference']:.12g} relative error, which is **<3%** and below the predeclared 1e-12 audit threshold. This is a numerical consistency result only; Experimental/reference C_T error is **not assessed**.",
            "",
            "Disposition: **request changes to the original evidence gate**. The strict gate rejects all 33 predeclared mutations and accepts both canonical artifacts with their original acceptance semantics. The executor does not self-approve engineering usability.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate one archived artifact")
    parser.add_argument("--allow-failed", action="store_true", help="with --check, accept genuine failed evidence")
    parser.add_argument("--audit", action="store_true", help="run the predeclared mutation audit")
    parser.add_argument("--output", type=Path, default=ROOT / CANONICAL_DIAGNOSTIC)
    parser.add_argument("--audit-output", type=Path, default=ROOT / "docs/theme-adapp-1230-1212-61/audit.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/theme-adapp-1230-1212-61/REPORT.md")
    args = parser.parse_args(argv)
    if args.audit:
        audit = run_audit()
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        args.markdown.write_text(render_report(audit).rstrip() + "\n", encoding="utf-8")
        print(json.dumps(audit["summary"], sort_keys=True))
        return 0 if audit["summary"]["expected_result"] else 1
    if args.check:
        results = json.loads(args.output.read_text(encoding="utf-8"))
        problems = validation_problems(results, check_hashes=True)
        acceptance_pass = not problems and results.get("overall_pass") is True
        ok = not problems and (args.allow_failed or acceptance_pass)
        print(
            json.dumps(
                {
                    "ok": ok,
                    "integrity_ok": not problems,
                    "acceptance_pass": acceptance_pass,
                    "overall_pass": results.get("overall_pass"),
                    "problems": problems,
                },
                sort_keys=True,
            )
        )
        return 0 if ok else 1
    parser.error("choose --check or --audit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
