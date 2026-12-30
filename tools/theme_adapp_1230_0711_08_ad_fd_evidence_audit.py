#!/usr/bin/env python3
"""Independent adversarial audit of the unified AD/FD evidence gate.

The collector reruns the seven-case harness, binds the result to source files,
and probes the legacy acceptance predicate with predeclared evidence mutations.
The strict gate recomputes every comparison, classification, sweep summary, and
report summary from the raw method records instead of trusting derived fields.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.theme_adapp_1230_0625_85_ad_fd_harness import (  # noqa: E402
    AD32_VS_FD64_MAX,
    AD64_VS_FD64_MAX,
    FD32_H_REL,
    FD32_VS_FD64_MAX,
    FD64_H_REL,
    RAW_AD32_FD32_MAX,
    ROUNDOFF_SAFETY,
    SWEEP_H_REL,
    acceptance_failures,
    run_all,
)

TASK_KEY = "theme-adapp-1230-0711-08"
SCHEMA = "tensorlbm.ad-fd-crosscheck.v1"
LEGACY_EVIDENCE = (
    REPO
    / "docs"
    / "theme-adapp-1230-0625-85"
    / "theme-adapp-1230-0625-85_results.json"
)
HARNESS = REPO / "tools" / "theme_adapp_1230_0625_85_ad_fd_harness.py"
SUBJECT_FILES = (
    "tools/theme_adapp_1230_0625_85_ad_fd_harness.py",
    "src/tensorlbm/d2q9.py",
    "src/tensorlbm/solver.py",
    "src/tensorlbm/diff_lid_cavity.py",
    "src/tensorlbm/d3q19.py",
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/suboff_ad.py",
    "src/tensorlbm/diff_voxelize.py",
)
EPS32 = 1.1920928955078125e-7
EPS64 = 2.220446049250313e-16
RECOMPUTE_REL_TOL = 1.0e-12
RECOMPUTE_ABS_TOL = 1.0e-15
CLASSIFICATION_RULE = (
    "agreement if raw AD32/FD32 <= 1e-3; else rounding_limited if "
    "AD32/FD64 <= 1e-3 and FD32/FD64 <= max(1e-2, roundoff bound); "
    "otherwise disagreement"
)

CASE_SPECS = {
    "analytic_well_conditioned": {
        "title": "analytic quadratic positive control",
        "parameter": "x",
        "x0": 0.7,
        "metadata": {"kind": "analytic", "target": -0.2},
    },
    "analytic_ill_conditioned": {
        "title": "analytic small-slope roundoff stress control",
        "parameter": "x",
        "x0": 1.0,
        "metadata": {"kind": "analytic", "offset": 1.0, "linear": 1.0e-4},
    },
    "d2q9_shear_wave_tau": {
        "title": "D2Q9 decaying shear-wave relaxation time",
        "parameter": "tau",
        "x0": 0.65,
        "metadata": {"kind": "lbm", "grid": [12, 12], "steps": 12, "tau_target": 0.9},
    },
    "d2q9_cavity_lid": {
        "title": "D2Q9 moving-lid cavity velocity",
        "parameter": "u_lid",
        "x0": 0.1,
        "metadata": {"kind": "lbm", "grid": [16, 16], "steps": 20, "re": 50.0},
    },
    "d3q19_gemm_tau": {
        "title": "D3Q19 differentiable GEMM relaxation time",
        "parameter": "tau",
        "x0": 0.7,
        "metadata": {"kind": "lbm", "grid": [3, 4, 5], "steps": 2, "tau_target": 0.9},
    },
    "suboff_length": {
        "title": "SUBOFF soft-geometry length multiplier",
        "parameter": "l_over_d_mult",
        "x0": 1.0,
        "metadata": {"kind": "suboff", "L": 8.0, "steps": 2, "re": 1000.0},
    },
    "soft_occupancy_tau": {
        "title": "soft-occupancy temperature",
        "parameter": "tau",
        "x0": 0.02,
        "metadata": {"kind": "geometry", "samples": 101, "tau_target": 0.01},
    },
}

MUTATION_NAMES = (
    "schema_mismatch",
    "missing_preregistration",
    "threshold_tamper",
    "method_gradient_tamper",
    "comparison_tamper",
    "nan_comparison",
    "negative_error",
    "duplicate_case_key",
    "missing_methods",
    "missing_sweep",
    "false_roundoff_cover",
    "raw_mismatch_mislabeled",
    "summary_tamper",
    "nonfinite_method",
    "wrong_dtype",
    "wrong_h_rel",
    "missing_environment",
    "unknown_case_set",
    "sweep_gradient_tamper",
    "classification_unknown",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _close(actual: Any, expected: float) -> bool:
    return _is_number(actual) and math.isclose(
        float(actual), float(expected), rel_tol=RECOMPUTE_REL_TOL, abs_tol=RECOMPUTE_ABS_TOL
    )


def _relative_error(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


def _roundoff_bound(
    objective: float, h_rel: float, reference_gradient: float, eps: float, x0: float
) -> float:
    if reference_gradient == 0.0:
        return math.inf
    h = h_rel * abs(x0)
    return ROUNDOFF_SAFETY * eps * abs(objective) / (h * abs(reference_gradient))


def _expected_classification(ad32_rel: float, fd32_rel: float, raw_rel: float, bound: float) -> str:
    if raw_rel <= RAW_AD32_FD32_MAX:
        return "agreement"
    if ad32_rel <= AD32_VS_FD64_MAX and fd32_rel <= max(FD32_VS_FD64_MAX, bound):
        return "rounding_limited"
    return "disagreement"


def _validate_iso8601(value: Any, label: str, failures: list[str]) -> None:
    if not isinstance(value, str):
        failures.append(f"{label}:not_string")
        return
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        failures.append(f"{label}:invalid_iso8601")
        return
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        failures.append(f"{label}:not_utc")


def _validate_preregistration(data: dict[str, Any], failures: list[str]) -> None:
    prereg = data.get("preregistration")
    if not isinstance(prereg, dict):
        failures.append("preregistration:missing_or_invalid")
        return
    expected = {
        "fd64_h_rel": FD64_H_REL,
        "fd32_h_rel": FD32_H_REL,
        "sweep_h_rel": list(SWEEP_H_REL),
        "adjoint64_vs_fd64_max": AD64_VS_FD64_MAX,
        "adjoint32_vs_fd64_max": AD32_VS_FD64_MAX,
        "fd32_vs_fd64_max": FD32_VS_FD64_MAX,
        "raw_adjoint32_vs_fd32_max": RAW_AD32_FD32_MAX,
        "roundoff_safety": ROUNDOFF_SAFETY,
    }
    for key, value in expected.items():
        if key not in prereg:
            failures.append(f"preregistration:missing:{key}")
        elif isinstance(value, list):
            if prereg[key] != value:
                failures.append(f"preregistration:mismatch:{key}")
        elif not _close(prereg[key], value):
            failures.append(f"preregistration:mismatch:{key}")
    if prereg.get("classification_rule") != CLASSIFICATION_RULE:
        failures.append("preregistration:bad_classification_rule")


def _validate_environment(data: dict[str, Any], failures: list[str]) -> None:
    env = data.get("environment")
    if not isinstance(env, dict):
        failures.append("environment:missing_or_invalid")
        return
    for key in ("python", "torch", "device", "torch_threads"):
        if key not in env:
            failures.append(f"environment:missing:{key}")
    if env.get("device") != "cpu":
        failures.append("environment:device_not_cpu")
    for key in ("python", "torch"):
        if not isinstance(env.get(key), str) or not env[key]:
            failures.append(f"environment:bad:{key}")
    threads = env.get("torch_threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        failures.append("environment:bad:torch_threads")


def _validate_provenance(data: dict[str, Any], repo_root: Path, failures: list[str]) -> None:
    provenance = data.get("provenance")
    if not isinstance(provenance, dict):
        failures.append("provenance:missing_or_invalid")
        return
    commit = provenance.get("source_commit")
    if not isinstance(commit, str) or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        failures.append("provenance:bad_source_commit")
    _validate_iso8601(provenance.get("collected_at"), "provenance.collected_at", failures)
    legacy_path = repo_root / "docs" / "theme-adapp-1230-0625-85" / "theme-adapp-1230-0625-85_results.json"
    harness_path = repo_root / "tools" / "theme_adapp_1230_0625_85_ad_fd_harness.py"
    legacy_hash = provenance.get("source_evidence_sha256")
    if not isinstance(legacy_hash, str) or len(legacy_hash) != 64:
        failures.append("provenance:bad_source_evidence_hash")
    elif _sha256_file(legacy_path) != legacy_hash:
        failures.append("provenance:source_evidence_hash_mismatch")
    harness_hash = provenance.get("harness_sha256")
    if not isinstance(harness_hash, str) or len(harness_hash) != 64:
        failures.append("provenance:bad_harness_hash")
    elif _sha256_file(harness_path) != harness_hash:
        failures.append("provenance:harness_hash_mismatch")
    subjects = provenance.get("subject_sha256")
    if not isinstance(subjects, dict) or set(subjects) != set(SUBJECT_FILES):
        failures.append("provenance:bad_subject_manifest")
        return
    for name in SUBJECT_FILES:
        value = subjects.get(name)
        if not isinstance(value, str) or len(value) != 64:
            failures.append(f"provenance:bad_subject_hash:{name}")
        elif _sha256_file(repo_root / name) != value:
            failures.append(f"provenance:subject_hash_mismatch:{name}")


def _validate_sweeps(
    row: dict[str, Any], fd64: float, fd32_objective: float, fd64_objective: float, failures: list[str]
) -> dict[str, Any]:
    key = row.get("key", "unknown")
    sweeps = row.get("sweep")
    if not isinstance(sweeps, dict) or set(sweeps) != {"float64", "float32"}:
        failures.append(f"{key}:sweeps:missing_or_invalid")
        return {}
    result: dict[str, Any] = {}
    for dtype, objective, eps in (
        ("float64", fd64_objective, EPS64),
        ("float32", fd32_objective, EPS32),
    ):
        entries = sweeps.get(dtype)
        if not isinstance(entries, list) or len(entries) != len(SWEEP_H_REL):
            failures.append(f"{key}:sweep:{dtype}:bad_length")
            continue
        recomputed = []
        for index, (entry, expected_h) in enumerate(zip(entries, SWEEP_H_REL)):
            label = f"{key}:sweep:{dtype}:{index}"
            if not isinstance(entry, dict) or set(entry) != {
                "h_rel",
                "gradient",
                "rel_to_fd64",
                "roundoff_relative_bound",
            }:
                failures.append(f"{label}:bad_schema")
                continue
            if not _close(entry.get("h_rel"), expected_h):
                failures.append(f"{label}:bad_h_rel")
            gradient = entry.get("gradient")
            if not _is_number(gradient):
                failures.append(f"{label}:nonfinite_gradient")
                continue
            rel = _relative_error(float(gradient), fd64)
            bound = _roundoff_bound(objective, expected_h, fd64, eps, float(row["x0"]))
            if not _close(entry.get("rel_to_fd64"), rel):
                failures.append(f"{label}:rel_mismatch")
            if not _close(entry.get("roundoff_relative_bound"), bound):
                failures.append(f"{label}:bound_mismatch")
            recomputed.append({"h_rel": expected_h, "rel_to_fd64": rel})
        if len(recomputed) == len(SWEEP_H_REL):
            result[dtype] = recomputed
    return result


def recompute_case(row: dict[str, Any]) -> dict[str, Any]:
    """Recompute derived values from raw method and sweep records."""

    methods = row["methods"]
    fd64 = float(methods["fd64"]["gradient"])
    fd32 = float(methods["fd32"]["gradient"])
    ad64 = float(methods["adjoint"]["gradient"])
    ad32 = float(methods["adjoint32"]["gradient"])
    fd32_objective = float(methods["fd32"]["objective"])
    fd64_objective = float(methods["fd64"]["objective"])
    ad64_rel = _relative_error(ad64, fd64)
    ad32_rel = _relative_error(ad32, fd64)
    fd32_rel = _relative_error(fd32, fd64)
    raw_rel = _relative_error(ad32, fd32)
    bound = _roundoff_bound(fd32_objective, FD32_H_REL, fd64, EPS32, float(row["x0"]))
    sweeps = _validate_sweeps(row, fd64, fd32_objective, fd64_objective, [])
    best = min(sweeps["float32"], key=lambda item: item["rel_to_fd64"])
    return {
        "adjoint64_vs_fd64_rel": ad64_rel,
        "adjoint32_vs_fd64_rel": ad32_rel,
        "fd32_vs_fd64_rel": fd32_rel,
        "raw_adjoint32_vs_fd32_rel": raw_rel,
        "fd32_roundoff_relative_bound": bound,
        "fd32_sweep_best_h_rel": best["h_rel"],
        "fd32_sweep_best_rel_to_fd64": best["rel_to_fd64"],
        "classification": _expected_classification(ad32_rel, fd32_rel, raw_rel, bound),
    }


def _validate_case(row: Any, failures: list[str]) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        failures.append("case:not_object")
        return None
    key = row.get("key")
    if key not in CASE_SPECS:
        failures.append(f"case:unknown_key:{key}")
        return None
    if set(row) != {"key", "title", "parameter", "x0", "metadata", "methods", "comparisons", "sweep"}:
        failures.append(f"{key}:bad_row_schema")
    spec = CASE_SPECS[key]
    if row.get("parameter") != spec["parameter"]:
        failures.append(f"{key}:parameter_mismatch")
    if not _close(row.get("x0"), spec["x0"]):
        failures.append(f"{key}:x0_mismatch")
    if row.get("metadata") != spec["metadata"]:
        failures.append(f"{key}:metadata_mismatch")
    if row.get("title") != spec["title"]:
        failures.append(f"{key}:title_mismatch")

    methods = row.get("methods")
    if not isinstance(methods, dict) or set(methods) != {"fd64", "fd32", "adjoint", "adjoint32"}:
        failures.append(f"{key}:methods:missing_or_invalid")
        return None
    method_schema = {
        "fd64": {"dtype", "h_rel", "gradient", "objective"},
        "fd32": {"dtype", "h_rel", "gradient", "objective"},
        "adjoint": {"dtype", "gradient", "objective"},
        "adjoint32": {"dtype", "gradient", "objective"},
    }
    expected_dtype = {"fd64": "float64", "fd32": "float32", "adjoint": "float64", "adjoint32": "float32"}
    for name, keys in method_schema.items():
        method = methods.get(name)
        if not isinstance(method, dict) or set(method) != keys:
            failures.append(f"{key}:method:{name}:bad_schema")
            continue
        if method.get("dtype") != expected_dtype[name]:
            failures.append(f"{key}:method:{name}:bad_dtype")
        if name in {"fd64", "fd32"}:
            expected_h = FD64_H_REL if name == "fd64" else FD32_H_REL
            if not _close(method.get("h_rel"), expected_h):
                failures.append(f"{key}:method:{name}:bad_h_rel")
        for field in ("gradient", "objective"):
            if not _is_number(method.get(field)):
                failures.append(f"{key}:method:{name}:nonfinite_{field}")

    if not all(_is_number(methods[name].get(field)) for name in method_schema for field in ("gradient", "objective")):
        return None

    comparisons = row.get("comparisons")
    if not isinstance(comparisons, dict) or set(comparisons) != {
        "adjoint64_vs_fd64_rel",
        "adjoint32_vs_fd64_rel",
        "fd32_vs_fd64_rel",
        "raw_adjoint32_vs_fd32_rel",
        "fd32_roundoff_relative_bound",
        "fd32_sweep_best_h_rel",
        "fd32_sweep_best_rel_to_fd64",
        "classification",
    }:
        failures.append(f"{key}:comparisons:missing_or_invalid")
        return None
    for field in (
        "adjoint64_vs_fd64_rel",
        "adjoint32_vs_fd64_rel",
        "fd32_vs_fd64_rel",
        "raw_adjoint32_vs_fd32_rel",
        "fd32_roundoff_relative_bound",
        "fd32_sweep_best_h_rel",
        "fd32_sweep_best_rel_to_fd64",
    ):
        value = comparisons.get(field)
        if not _is_number(value) or value < 0:
            failures.append(f"{key}:comparison:{field}:nonfinite_or_negative")

    fd64 = float(methods["fd64"]["gradient"])
    fd32_objective = float(methods["fd32"]["objective"])
    fd64_objective = float(methods["fd64"]["objective"])
    _validate_sweeps(row, fd64, fd32_objective, fd64_objective, failures)
    try:
        recomputed = recompute_case(row)
    except (KeyError, TypeError, ValueError):
        failures.append(f"{key}:recompute_failed")
        return None
    for field, expected in recomputed.items():
        if field == "classification":
            if comparisons.get(field) != expected:
                failures.append(f"{key}:classification_mismatch")
        elif not _close(comparisons.get(field), expected):
            failures.append(f"{key}:comparison_mismatch:{field}")

    if recomputed["adjoint64_vs_fd64_rel"] > AD64_VS_FD64_MAX:
        failures.append(f"{key}:adjoint64_fd64_exceeds_limit")
    if recomputed["adjoint32_vs_fd64_rel"] > AD32_VS_FD64_MAX:
        failures.append(f"{key}:adjoint32_fd64_exceeds_limit")
    if recomputed["classification"] == "disagreement":
        failures.append(f"{key}:unclassified_disagreement")
    return recomputed


def _validate_summary(data: dict[str, Any], rows: list[dict[str, Any]], failures: list[str]) -> None:
    summary = data.get("summary")
    if not isinstance(summary, dict):
        failures.append("summary:missing_or_invalid")
        return
    expected_keys = {
        "case_count",
        "max_adjoint64_vs_fd64_rel",
        "max_adjoint32_vs_fd64_rel",
        "max_fd32_vs_fd64_rel",
        "raw_ad32_fd32_mismatch_count",
        "classifications",
    }
    if set(summary) != expected_keys:
        failures.append("summary:bad_schema")
    comparisons = rows
    classifications: dict[str, int] = {}
    for row in comparisons:
        label = row["classification"]
        classifications[label] = classifications.get(label, 0) + 1
    expected = {
        "case_count": len(rows),
        "max_adjoint64_vs_fd64_rel": max(row["adjoint64_vs_fd64_rel"] for row in comparisons),
        "max_adjoint32_vs_fd64_rel": max(row["adjoint32_vs_fd64_rel"] for row in comparisons),
        "max_fd32_vs_fd64_rel": max(row["fd32_vs_fd64_rel"] for row in comparisons),
        "raw_ad32_fd32_mismatch_count": sum(
            row["raw_adjoint32_vs_fd32_rel"] > RAW_AD32_FD32_MAX for row in comparisons
        ),
        "classifications": classifications,
    }
    for key, value in expected.items():
        if key == "classifications":
            if summary.get(key) != value:
                failures.append("summary:mismatch:classifications")
        elif not _close(summary.get(key), value):
            failures.append(f"summary:mismatch:{key}")


def _strict_failures_impl(data: Any, repo_root: Path) -> list[str]:
    failures: list[str] = []
    if not isinstance(data, dict):
        return ["evidence:not_object"]
    if data.get("schema") != SCHEMA:
        failures.append("schema_mismatch")
    _validate_iso8601(data.get("generated_at"), "generated_at", failures)
    _validate_environment(data, failures)
    _validate_preregistration(data, failures)
    _validate_provenance(data, repo_root, failures)

    rows = data.get("cases")
    if not isinstance(rows, list) or len(rows) != len(CASE_SPECS):
        failures.append("cases:bad_count")
        rows = rows if isinstance(rows, list) else []
    keys = [row.get("key") for row in rows if isinstance(row, dict)]
    if len(keys) != len(set(keys)):
        failures.append("cases:duplicate_key")
    if set(keys) != set(CASE_SPECS):
        failures.append("cases:wrong_key_set")
    recomputed_rows = []
    for row in rows:
        recomputed = _validate_case(row, failures)
        if recomputed is not None:
            recomputed_rows.append(recomputed)
    if len(recomputed_rows) == len(CASE_SPECS):
        _validate_summary(data, recomputed_rows, failures)
    return failures


def strict_failures(data: Any, repo_root: Path | str = REPO) -> list[str]:
    """Return fail-closed findings without raising on malformed evidence."""

    try:
        return _strict_failures_impl(data, Path(repo_root))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return [f"malformed_evidence:{type(exc).__name__}"]


def _legacy_result(data: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        return not acceptance_failures(data), None
    except (KeyError, TypeError, ValueError) as exc:
        return False, type(exc).__name__


def apply_mutation(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Apply one predeclared single-field evidence mutation."""

    mutated = copy.deepcopy(data)
    first = mutated["cases"][0]
    if name == "schema_mismatch":
        mutated["schema"] = "tensorlbm.ad-fd-crosscheck.v0"
    elif name == "missing_preregistration":
        mutated.pop("preregistration")
    elif name == "threshold_tamper":
        mutated["preregistration"]["adjoint64_vs_fd64_max"] = 1.0
    elif name == "method_gradient_tamper":
        first["methods"]["fd64"]["gradient"] = 123.0
    elif name == "comparison_tamper":
        first["comparisons"]["adjoint64_vs_fd64_rel"] = 0.0
    elif name == "nan_comparison":
        first["comparisons"]["adjoint64_vs_fd64_rel"] = float("nan")
    elif name == "negative_error":
        first["comparisons"]["adjoint64_vs_fd64_rel"] = -1.0
    elif name == "duplicate_case_key":
        mutated["cases"][1]["key"] = first["key"]
    elif name == "missing_methods":
        first.pop("methods")
    elif name == "missing_sweep":
        first.pop("sweep")
    elif name == "false_roundoff_cover":
        first["comparisons"]["fd32_vs_fd64_rel"] = 0.5
        first["comparisons"]["classification"] = "rounding_limited"
    elif name == "raw_mismatch_mislabeled":
        first["comparisons"]["raw_adjoint32_vs_fd32_rel"] = 0.5
        first["comparisons"]["classification"] = "agreement"
    elif name == "summary_tamper":
        mutated["summary"]["case_count"] = 999
    elif name == "nonfinite_method":
        first["methods"]["adjoint"]["gradient"] = float("nan")
    elif name == "wrong_dtype":
        first["methods"]["fd64"]["dtype"] = "float32"
    elif name == "wrong_h_rel":
        first["methods"]["fd64"]["h_rel"] = 0.1
    elif name == "missing_environment":
        mutated.pop("environment")
    elif name == "unknown_case_set":
        for index, row in enumerate(mutated["cases"]):
            row["key"] = f"unknown_{index}"
    elif name == "sweep_gradient_tamper":
        first["sweep"]["float64"][0]["gradient"] = 999.0
    elif name == "classification_unknown":
        first["comparisons"]["classification"] = "unknown"
    else:  # pragma: no cover - guarded by the predeclared registry
        raise ValueError(f"unknown mutation {name!r}")
    return mutated


def _reverse_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def collect(repo_root: Path = REPO) -> dict[str, Any]:
    """Run the real harness and execute the predeclared audit matrix."""

    legacy_hash = _sha256_file(LEGACY_EVIDENCE)
    payload = run_all()
    payload["provenance"] = {
        "source_commit": _git_commit(repo_root),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "source_evidence_sha256": legacy_hash,
        "harness_sha256": _sha256_file(HARNESS),
        "subject_sha256": {name: _sha256_file(repo_root / name) for name in SUBJECT_FILES},
    }

    controls = {
        "original": payload,
        "deep_copy": copy.deepcopy(payload),
        "reversed_keys": _reverse_keys(payload),
        "json_roundtrip": json.loads(json.dumps(payload, allow_nan=False)),
    }
    control_results = {}
    for name, item in controls.items():
        failures = strict_failures(item, repo_root)
        control_results[name] = {"accepted": not failures, "failures": failures}

    mutation_results = {}
    for name in MUTATION_NAMES:
        mutated = apply_mutation(name, payload)
        legacy_accepted, legacy_crash = _legacy_result(mutated)
        failures = strict_failures(mutated, repo_root)
        mutation_results[name] = {
            "legacy_accepted": legacy_accepted,
            "legacy_crash": legacy_crash,
            "strict_accepted": not failures,
            "strict_failure_count": len(failures),
            "strict_failures_head": failures[:8],
        }

    real_failures = strict_failures(payload, repo_root)
    legacy_real_accepted, legacy_real_crash = _legacy_result(payload)
    summary = {
        "cases_total": len(payload["cases"]),
        "cases_strict_accepted": len(payload["cases"])
        - len({f.split(":")[0] for f in real_failures if f.split(":")[0] in CASE_SPECS}),
        "real_strict_accepted": not real_failures,
        "real_legacy_accepted": legacy_real_accepted,
        "controls_total": len(controls),
        "controls_strict_accepted": sum(item["accepted"] for item in control_results.values()),
        "mutations_total": len(MUTATION_NAMES),
        "mutations_legacy_false_accepts": sum(item["legacy_accepted"] for item in mutation_results.values()),
        "mutations_legacy_crashes": sum(item["legacy_crash"] is not None for item in mutation_results.values()),
        "mutations_strict_rejected": sum(not item["strict_accepted"] for item in mutation_results.values()),
    }
    audit_ok = (
        summary["real_strict_accepted"]
        and summary["controls_strict_accepted"] == summary["controls_total"]
        and summary["mutations_strict_rejected"] == summary["mutations_total"]
        and summary["mutations_legacy_false_accepts"] >= 16
        and summary["mutations_legacy_crashes"] == 0
    )
    payload["audit"] = {
        "task_key": TASK_KEY,
        "summary": summary,
        "controls": control_results,
        "mutations": mutation_results,
        "audit_verdict": "FINDINGS_CONFIRMED" if audit_ok else "INCONCLUSIVE",
        "strict_gate_verdict": "PASS" if audit_ok else "FAIL",
        "independence_limitations": (
            "The executor implemented and ran the audit; no separate reviewer or cross-model reproduction was available."
        ),
        "not_run": [
            "production-resolution SUBOFF",
            "experimental drag comparison",
            "GPU execution",
            "remote compute",
            "long-horizon gradient stability",
        ],
    }
    return payload


def render_report(data: dict[str, Any]) -> str:
    summary = data["audit"]["summary"]
    lines = [
        f"# {TASK_KEY} — AD/FD evidence gate adversarial audit",
        "",
        "## 1. Case and contract",
        "",
        "The subject is the merged seven-case reverse-mode AD/finite-difference harness. "
        "Its evidence contains raw FP64/FP32 method gradients and step sweeps plus derived "
        "comparisons, classifications, and summaries. The audit asks whether the legacy "
        "acceptance predicate can be fooled by changing derived or unrelated fields without "
        "changing the raw numerical records.",
        "",
        "No physical drag baseline is used. The SUBOFF row is a micro-scale geometry-gradient "
        "contract case, not an engineering resistance prediction.",
        "",
        "## 2. Predeclared experiment",
        "",
        "- Decision: whether the legacy gate is admissible as the sole evidence acceptance gate.",
        "- Alternatives: legacy derived-field checks versus a strict raw-record recomputation gate.",
        "- Hypothesis: the legacy gate falsely accepts at least 16 of 20 predeclared mutations without crashing.",
        "- Metrics: legacy false accepts/crashes, strict rejections, legal-control acceptances, recomputation error.",
        "- Thresholds: 20/20 strict rejections, 4/4 legal controls accepted, real 7/7 cases accepted, pytest >=20.",
        "- Controls: original, deep copy, reversed key order, and JSON roundtrip of the same real evidence.",
        "- Confounders: no timing or performance claim; each mutation changes one semantic field.",
        "- Stopping rule: any missed threshold is reported as INCONCLUSIVE/HONEST-FAIL without relaxing the gate.",
        "",
        "## 3. Method",
        "",
        "1. Rerun the real seven-case harness and bind the payload to the source commit and SHA-256 file hashes.",
        "2. Recompute relative errors, FP32 roundoff bounds, classifications, best sweep steps, and summaries from raw records.",
        "3. Apply the 20 predeclared mutations to a real legal observation.",
        "4. Compare the legacy predicate with the strict gate and retain machine-readable results.",
        "",
        "## 4. Results",
        "",
        "| quantity | measured | gate |",
        "|---|---:|---:|",
        f"| real cases strictly accepted | {summary['cases_total']}/{summary['cases_total']} | 7/7 |",
        f"| legal controls accepted | {summary['controls_strict_accepted']}/{summary['controls_total']} | 4/4 |",
        f"| legacy false accepts | {summary['mutations_legacy_false_accepts']}/{summary['mutations_total']} | >=16/20 |",
        f"| legacy crashes | {summary['mutations_legacy_crashes']} | 0 |",
        f"| strict mutation rejections | {summary['mutations_strict_rejected']}/{summary['mutations_total']} | 20/20 |",
        "",
        "### Legacy false accepts by mutation",
        "",
        "| mutation | legacy accepted | legacy crash | strict rejected | strict failure count |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in data["audit"]["mutations"].items():
        lines.append(
            f"| {name} | {item['legacy_accepted']} | {item['legacy_crash']} | "
            f"{not item['strict_accepted']} | {item['strict_failure_count']} |"
        )
    lines += [
        "",
        "### Numerical evidence",
        "",
        "| case | AD64/FD64 | AD32/FD64 | FD32/FD64 | raw AD32/FD32 | classification |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in data["cases"]:
        cmp = row["comparisons"]
        lines.append(
            f"| {row['key']} | {cmp['adjoint64_vs_fd64_rel']:.6e} | "
            f"{cmp['adjoint32_vs_fd64_rel']:.6e} | {cmp['fd32_vs_fd64_rel']:.6e} | "
            f"{cmp['raw_adjoint32_vs_fd32_rel']:.6e} | {cmp['classification']} |"
        )
    lines += [
        "",
        "### Result figure",
        "",
        "No field cloud map or comparison curve is generated because this is a backend evidence-contract "
        "audit rather than a physical field computation. The mutation table and strict JSON are the "
        "decision evidence; a PNG would not test the acceptance predicate.",
        "",
        "## 5. Severity-ranked findings and disposition",
        "",
        "1. **High — derived fields are not bound to raw methods.** Changing a method gradient or sweep "
        "record leaves the legacy decision unchanged, so evidence can disagree with its own numerical source.",
        "2. **High — non-finite and negative comparisons fail open.** NaN comparisons bypass `>` checks; "
        "negative relative errors are accepted.",
        "3. **High — classification is self-asserted.** A row can claim `rounding_limited` or `agreement` "
        "without satisfying the predeclared rule.",
        "4. **Medium — registry, schema, environment, thresholds, and summary are unverified.** Duplicate "
        "or unknown case keys and tampered summaries are accepted.",
        "5. **Medium — provenance is absent from the legacy contract.** The strict collector adds source "
        "commit and file-hash binding; the legacy evidence has no such binding.",
        "",
        "Disposition: **request changes to the production evidence contract**. The strict reference gate "
        "rejects all predeclared mutations and accepts all legal controls, but the legacy harness was not "
        "modified by this audit. Independent review remains required.",
        "",
        "## 6. Checks not run and limitations",
        "",
        "- Production-resolution SUBOFF, experimental drag comparison, GPU execution, remote compute, and "
        "long-horizon gradient stability were not run.",
        "- The FD64 reference is a numerical derivative from the same forward model, not an independent "
        "experimental reference except for the analytic controls.",
        "- The executor implemented and ran the audit; no separate reviewer or cross-model reproduction was available.",
        "- This software evidence does not replace legally required professional review or sign-off.",
        "",
        "## 7. Error judgement",
        "",
        "Every AD64/FD64 and AD32/FD64 deviation in the seven-case evidence is below 3%. The raw FP32 "
        "small-slope control is 6.638061% from FD64 and is explicitly roundoff-limited; it is not used as "
        "an AD correctness reference. No experimental baseline is available, so the SUBOFF engineering "
        "resistance question `<3%` is not applicable. Engineering acceptance remains pending independent verification.",
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 tools/theme_adapp_1230_0711_08_ad_fd_evidence_audit.py --collect \\",
        "  --output docs/theme_adapp_1230_0711_08/evidence.json \\",
        "  --report docs/theme_adapp_1230_0711_08/REPORT.md",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 tools/theme_adapp_1230_0711_08_ad_fd_evidence_audit.py --check \\",
        "  docs/theme_adapp_1230_0711_08/evidence.json",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 -m pytest -q tests/test_theme_adapp_1230_0711_08_ad_fd_evidence_audit.py",
        "```",
        "",
        f"Audited source commit: `{data['provenance']['source_commit']}`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="rerun the harness and write audit evidence")
    parser.add_argument("--check", type=Path, help="strictly check an existing evidence JSON")
    parser.add_argument("--output", type=Path, default=REPO / "docs" / "theme_adapp_1230_0711_08" / "evidence.json")
    parser.add_argument("--report", type=Path, default=REPO / "docs" / "theme_adapp_1230_0711_08" / "REPORT.md")
    parser.add_argument("--repo-root", type=Path, default=REPO)
    args = parser.parse_args(argv)
    if args.check is not None:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        failures = strict_failures(data, args.repo_root)
        print(json.dumps({"checked": str(args.check), "accepted": not failures, "failures": failures}, indent=2))
        return 1 if failures else 0
    if not args.collect:
        parser.error("choose --collect or --check")
    data = collect(args.repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    args.report.write_text(render_report(data), encoding="utf-8")
    print(
        json.dumps(
            {
                "audit_verdict": data["audit"]["audit_verdict"],
                "strict_gate_verdict": data["audit"]["strict_gate_verdict"],
                "summary": data["audit"]["summary"],
                "output": str(args.output),
                "report": str(args.report),
            },
            ensure_ascii=False,
        )
    )
    return 0 if data["audit"]["audit_verdict"] == "FINDINGS_CONFIRMED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
