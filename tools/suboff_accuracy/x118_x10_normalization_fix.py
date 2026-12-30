#!/usr/bin/env python3
"""X118 — isolated repair proposal for the X10 dynamic-pressure normalization.

The X10 coefficient helpers divide a raw lattice force by an area ratio only.
The frozen coefficient is ``C_T = fx / (0.5 * rho0 * u_in**2 * S_lu2)``.  This
module keeps the reviewed files unchanged, provides a strict drop-in API, and
binds a reproducible evidence bundle to the reviewed source hashes.

Usage::

    PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --run
    PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --check
    PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --selftest
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import numbers
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
DEFAULT_OUT = DOC_DIR / "X118_normalization_fix.json"
DEFAULT_MD = DOC_DIR / "X118_normalization_fix.md"
PREREG_SNAPSHOT = DOC_DIR / "X118_prereg.json"

sys.path.insert(0, str(REPO_ROOT / "src"))
from tensorlbm import suboff_fast_cpu as production  # noqa: E402

ANALYTICAL_AREA_RATIO = 0.315764851302
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15
SCHEMA = "suboff-accuracy-x118-x10-normalization-fix/v1"
CT_NORMALIZATION = (
    "C_T = fx / (0.5 * rho0 * u_in^2 * S_lu2); "
    "S_lu2 is the selected wetted area in lattice units squared"
)

SOURCE_PATHS = {
    "fix": "tools/suboff_accuracy/x118_x10_normalization_fix.py",
    "x10": "tools/suboff_accuracy/x10_reynolds_staircase.py",
    "production": "src/tensorlbm/suboff_fast_cpu.py",
    "stationarity": "tools/suboff_accuracy/x86_stationarity_contract.py",
    "prereg": "docs/suboff_accuracy/X118_prereg.json",
}

MICRO_SPECS = (
    (40.0, 1000.0, "L40_Re1e3"),
    (60.0, 1000.0, "L60_Re1e3"),
)
MICRO_STEPS = 30
MICRO_WARM_STEPS = 5
MICRO_LOG_EVERY = 1
MICRO_U_IN = 0.06
MICRO_RHO0 = 1.0
MICRO_THREADS = 4


def _load_tool(name: str, relative: str) -> Any:
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {relative}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


X10 = _load_tool("_x118_x10_target", SOURCE_PATHS["x10"])
STATIONARITY = _load_tool("_x118_stationarity_reference", SOURCE_PATHS["stationarity"])


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: _sha256_file(REPO_ROOT / relative) for name, relative in SOURCE_PATHS.items()}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=reject_constant,
    )


def _finite_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def dynamic_pressure(u_in: Any, rho0: Any = 1.0) -> float:
    """Return ``q = 0.5 * rho0 * u_in**2`` after strict validation."""
    speed = _finite_real(u_in, "u_in", positive=True)
    density = _finite_real(rho0, "rho0", positive=True)
    return _positive_finite(0.5 * density * speed * speed, "dynamic_pressure")


def compute_ct_analytical(
    fx: Any,
    L: Any,
    u_in: Any,
    rho0: Any = 1.0,
    area_ratio: Any = ANALYTICAL_AREA_RATIO,
) -> float:
    """Normalize raw lattice force by dynamic pressure and analytic wetted area."""
    force = _finite_real(fx, "fx")
    length = _finite_real(L, "L", positive=True)
    ratio = _finite_real(area_ratio, "area_ratio", positive=True)
    q = dynamic_pressure(u_in, rho0)
    area_lu2 = _positive_finite(ratio * length * length, "analytic area")
    return _finite_real(force / (q * area_lu2), "C_T_analytical")


def compute_ct_pidl(
    fx: Any,
    r_over_l: Any,
    L: Any,
    u_in: Any,
    rho0: Any = 1.0,
) -> float:
    """Normalize raw lattice force by dynamic pressure and ``pi*D*L`` area."""
    force = _finite_real(fx, "fx")
    radius_ratio = _finite_real(r_over_l, "r_over_l", positive=True)
    length = _finite_real(L, "L", positive=True)
    q = dynamic_pressure(u_in, rho0)
    area_lu2 = _positive_finite(
        math.pi * 2.0 * radius_ratio * length * length, "piDL area"
    )
    return _finite_real(force / (q * area_lu2), "C_T_pidl")


def compute_ct_pair(
    fx: Any,
    r_over_l: Any,
    L: Any,
    u_in: Any,
    rho0: Any = 1.0,
    area_ratio: Any = ANALYTICAL_AREA_RATIO,
) -> dict[str, Any]:
    """Return both repaired coefficients and their explicit normalization metadata."""
    length = _finite_real(L, "L", positive=True)
    radius_ratio = _finite_real(r_over_l, "r_over_l", positive=True)
    ratio = _finite_real(area_ratio, "area_ratio", positive=True)
    q = dynamic_pressure(u_in, rho0)
    analytic_area = _positive_finite(ratio * length * length, "analytic area")
    pidl_area = _positive_finite(
        math.pi * 2.0 * radius_ratio * length * length, "piDL area"
    )
    return {
        "dynamic_pressure": q,
        "area_analytic_lu2": analytic_area,
        "area_pidl_lu2": pidl_area,
        "C_T_analytical": compute_ct_analytical(
            fx, length, u_in, rho0, ratio
        ),
        "C_T_pidl": compute_ct_pidl(fx, radius_ratio, length, u_in, rho0),
        "ct_normalization": CT_NORMALIZATION,
    }


def _relative_error(actual: float, expected: float) -> float:
    scale = max(abs(actual), abs(expected))
    if scale == 0.0:
        return 0.0
    return abs(actual - expected) / scale


def _close(actual: Any, expected: Any, *, rel: float = REL_TOL, abs_: float = ABS_TOL) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return actual == expected
    if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_)


def audit_one(
    fx: float,
    *,
    r_over_l: float,
    L: float,
    u_in: float,
    rho0: float = 1.0,
    area_ratio: float = ANALYTICAL_AREA_RATIO,
) -> dict[str, Any]:
    """Compare old X10, repaired X118, independent algebra, and production piDL."""
    force = _finite_real(fx, "fx")
    if force == 0.0:
        raise ValueError("fx must be nonzero for a ratio audit")
    repaired = compute_ct_pair(
        force,
        r_over_l=r_over_l,
        L=L,
        u_in=u_in,
        rho0=rho0,
        area_ratio=area_ratio,
    )
    q = repaired["dynamic_pressure"]
    expected_ratio = q * L * L
    old_analytic = float(X10.compute_ct_analytical(fx))
    old_pidl = float(X10.compute_ct_pidl(fx, r_over_l, L))
    correct_analytic = repaired["C_T_analytical"]
    correct_pidl = repaired["C_T_pidl"]
    production_pidl = float(
        production.drag_coefficient(fx, r_over_l, L, u_in, rho0)
    )
    independent_analytic = fx / (0.5 * rho0 * u_in * u_in * area_ratio * L * L)
    independent_pidl = fx / (
        0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L
    )
    old_analytic_ratio = old_analytic / correct_analytic
    old_pidl_ratio = old_pidl / correct_pidl
    result = {
        "fx": fx,
        "r_over_l": r_over_l,
        "L": L,
        "u_in": u_in,
        "rho0": rho0,
        "area_ratio": area_ratio,
        "expected_old_over_correct": expected_ratio,
        "old_C_T_analytical": old_analytic,
        "old_C_T_pidl": old_pidl,
        "correct_C_T_analytical": correct_analytic,
        "correct_C_T_pidl": correct_pidl,
        "production_C_T_pidl": production_pidl,
        "independent_C_T_analytical": independent_analytic,
        "independent_C_T_pidl": independent_pidl,
        "old_over_correct_analytical": old_analytic_ratio,
        "old_over_correct_pidl": old_pidl_ratio,
        "analytic_identity_rel_error": _relative_error(
            old_analytic_ratio, expected_ratio
        ),
        "pidl_identity_rel_error": _relative_error(old_pidl_ratio, expected_ratio),
        "repair_vs_independent_analytic_rel_error": _relative_error(
            correct_analytic, independent_analytic
        ),
        "repair_vs_independent_pidl_rel_error": _relative_error(
            correct_pidl, independent_pidl
        ),
        "repair_vs_production_pidl_rel_error": _relative_error(
            correct_pidl, production_pidl
        ),
        "repaired": repaired,
    }
    result["passed"] = all(
        value <= REL_TOL
        for value in (
            result["analytic_identity_rel_error"],
            result["pidl_identity_rel_error"],
            result["repair_vs_independent_analytic_rel_error"],
            result["repair_vs_independent_pidl_rel_error"],
            result["repair_vs_production_pidl_rel_error"],
        )
    )
    return result


def api_matrix() -> list[dict[str, Any]]:
    """Return the predeclared 24-case legal-parameter matrix."""
    rows: list[dict[str, Any]] = []
    index = 0
    for length in (12.0, 20.0, 40.0, 60.0):
        for speed, density in ((0.03, 1.0), (0.06, 1.0), (0.06, 2.0)):
            for radius_ratio in (1.0 / 17.14, 1.0 / 16.0):
                index += 1
                rows.append(
                    audit_one(
                        0.1 + 0.001 * index,
                        r_over_l=radius_ratio,
                        L=length,
                        u_in=speed,
                        rho0=density,
                    )
                )
    return rows


INVALID_CASES: tuple[tuple[str, str, Any], ...] = (
    ("fx_bool", "fx", True),
    ("fx_string", "fx", "0.1"),
    ("fx_nan", "fx", float("nan")),
    ("fx_inf", "fx", float("inf")),
    ("L_zero", "L", 0.0),
    ("L_negative", "L", -1.0),
    ("L_bool", "L", True),
    ("L_nan", "L", float("nan")),
    ("u_zero", "u_in", 0.0),
    ("u_negative", "u_in", -0.06),
    ("u_bool", "u_in", False),
    ("u_inf", "u_in", float("inf")),
    ("rho_zero", "rho0", 0.0),
    ("rho_negative", "rho0", -1.0),
    ("rho_bool", "rho0", True),
    ("r_zero", "r_over_l", 0.0),
    ("r_negative", "r_over_l", -1.0 / 17.14),
    ("area_zero", "area_ratio", 0.0),
)


def evaluate_invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, field, value in INVALID_CASES:
        kwargs: dict[str, Any] = {
            "fx": 0.1,
            "r_over_l": 1.0 / 17.14,
            "L": 40.0,
            "u_in": 0.06,
            "rho0": 1.0,
            "area_ratio": ANALYTICAL_AREA_RATIO,
        }
        kwargs[field] = value
        try:
            compute_ct_pair(**kwargs)
        except (TypeError, ValueError) as exc:
            rows.append(
                {
                    "name": name,
                    "field": field,
                    "rejected": True,
                    "error_type": type(exc).__name__,
                }
            )
        else:
            rows.append(
                {
                    "name": name,
                    "field": field,
                    "rejected": False,
                    "error_type": None,
                }
            )
    return rows


def parse_fx_file(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"{path.name}:{line_number}: expected four columns")
        step = int(fields[0])
        fx, fy, fz = (float(item) for item in fields[1:])
        if not all(math.isfinite(item) for item in (fx, fy, fz)):
            raise ValueError(f"{path.name}:{line_number}: non-finite force")
        rows.append({"step": step, "fx": fx, "fy": fy, "fz": fz})
    return rows


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@contextlib.contextmanager
def _silence_child_output():
    """Silence spawned workers at both the Python and file-descriptor levels."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)


def run_micro_case(
    length: float,
    re: float,
    run_id: str,
    work_dir: Path,
) -> dict[str, Any]:
    """Run one real production-path micro-case and replay all normalizations."""
    fx_path = work_dir / f"{run_id}.fx"
    cfg = production.SuboffFastConfig(
        L=length,
        steps=MICRO_STEPS,
        re=re,
        u_in=MICRO_U_IN,
        rho0=MICRO_RHO0,
        P=1,
        threads=MICRO_THREADS,
        pin="none",
        warm=MICRO_WARM_STEPS,
        log_every=MICRO_LOG_EVERY,
        init="rest",
        tag=run_id,
        fx_file=str(fx_path),
    )
    with _silence_child_output():
        record = production.run_suboff_fast(cfg)
    if "error" in record:
        raise RuntimeError(f"{run_id}: {record['error']}")
    rows = parse_fx_file(fx_path)
    if len(rows) != MICRO_STEPS:
        raise RuntimeError(f"{run_id}: expected {MICRO_STEPS} force rows, got {len(rows)}")
    if record.get("finite") is not True:
        raise RuntimeError(f"{run_id}: non-finite final state")

    radius_ratio = float(record["r_over_l"])
    fx_values = [float(row["fx"]) for row in rows]
    ct_analytic = [
        compute_ct_analytical(fx, length, MICRO_U_IN, MICRO_RHO0)
        for fx in fx_values
    ]
    ct_pidl = [
        compute_ct_pidl(fx, radius_ratio, length, MICRO_U_IN, MICRO_RHO0)
        for fx in fx_values
    ]
    fx_summary_tail = float(record["fx_mean_tail"])
    tail_count = max(1, len(fx_values) // 10)
    file_tail_mean = math.fsum(fx_values[-tail_count:]) / tail_count
    normalization = audit_one(
        file_tail_mean,
        r_over_l=radius_ratio,
        L=length,
        u_in=MICRO_U_IN,
        rho0=MICRO_RHO0,
    )
    flow_through_steps = float(cfg.shape[2]) / MICRO_U_IN
    stationarity = STATIONARITY.assess_stationarity_strict(
        ct_analytic,
        total_steps=MICRO_STEPS,
        warmup_steps=MICRO_WARM_STEPS,
        flow_through_steps=flow_through_steps,
    )
    return _json_safe(
        {
            "run_id": run_id,
            "config": {
                "L": length,
                "Re": re,
                "steps": MICRO_STEPS,
                "warm_steps": MICRO_WARM_STEPS,
                "log_every": MICRO_LOG_EVERY,
                "u_in": MICRO_U_IN,
                "rho0": MICRO_RHO0,
                "threads": MICRO_THREADS,
                "init": "rest",
                "shape": list(cfg.shape),
                "n_cells": int(record["n_cells"]),
                "tau": float(record["tau"]),
                "r_over_l": radius_ratio,
                "flow_through_steps": flow_through_steps,
                "ct_normalization": CT_NORMALIZATION,
            },
            "solver": {
                "finite": bool(record["finite"]),
                "wall_s": float(record["wall_s"]),
                "ms_per_step": float(record["ms_per_step"]),
                "fx_last": float(record["fx_last"]),
                "fx_mean_tail": fx_summary_tail,
                "n_logged_samples": len(rows),
                "tail_samples": tail_count,
                "file_tail_mean": file_tail_mean,
                "normalization_force_source": "file_tail_mean",
                "summary_tail_rel_error": _relative_error(
                    fx_summary_tail, file_tail_mean
                ),
            },
            "normalization": normalization,
            "stationarity": stationarity,
            "force_history": rows,
            "ct_series_analytical": ct_analytic,
            "ct_series_pidl": ct_pidl,
            "valid_ct_claim": False,
            "note": (
                "Real local micro-run; coefficient values are transient diagnostics, "
                "not validated C_T"
            ),
        }
    )


def build_evidence() -> dict[str, Any]:
    matrix = api_matrix()
    invalid = evaluate_invalid_cases()
    with tempfile.TemporaryDirectory(prefix="x118_") as tmp:
        micro_runs = [
            run_micro_case(length, re, run_id, Path(tmp))
            for length, re, run_id in MICRO_SPECS
        ]
    prereg = load_json_strict(PREREG_SNAPSHOT)
    max_api_error = max(
        max(
            row["analytic_identity_rel_error"],
            row["pidl_identity_rel_error"],
            row["repair_vs_independent_analytic_rel_error"],
            row["repair_vs_independent_pidl_rel_error"],
            row["repair_vs_production_pidl_rel_error"],
        )
        for row in matrix
    )
    return {
        "schema": SCHEMA,
        "generated_at": _utc(),
        "sources": source_hashes(),
        "prereg": {
            "object": prereg,
            "canonical_sha256": _canonical_sha256(prereg),
        },
        "scope": {
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "valid_ct_claim": False,
            "only_total_force": True,
            "independence": "same-executor repair proposal; independent review pending",
        },
        "api_matrix": matrix,
        "invalid_inputs": invalid,
        "micro_runs": micro_runs,
        "summary": {
            "n_api_cases": len(matrix),
            "n_api_passed": sum(row["passed"] for row in matrix),
            "max_api_rel_error": max_api_error,
            "n_invalid_cases": len(invalid),
            "n_invalid_rejected": sum(row["rejected"] for row in invalid),
            "n_micro_runs": len(micro_runs),
            "n_stationary": sum(
                row["stationarity"]["stationary"] for row in micro_runs
            ),
            "n_not_stationary": sum(
                not row["stationarity"]["stationary"] for row in micro_runs
            ),
            "all_valid_ct_claims_false": all(
                row["valid_ct_claim"] is False for row in micro_runs
            ),
        },
    }


def _nonfinite_paths(value: Any, where: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{where}: non-finite float")
    elif isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_nonfinite_paths(item, f"{where}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_nonfinite_paths(item, f"{where}[{index}]"))
    return errors


def validate_evidence(evidence: Any) -> list[str]:
    """Replay all quantitative claims without running the solver."""
    errors: list[str] = []
    if not isinstance(evidence, dict):
        return ["evidence must be a JSON object"]
    if evidence.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    errors.extend(_nonfinite_paths(evidence))

    try:
        if evidence.get("sources") != source_hashes():
            errors.append("source hash mismatch")
    except OSError as exc:
        errors.append(f"source hash failure: {type(exc).__name__}")

    try:
        prereg = load_json_strict(PREREG_SNAPSHOT)
        binding = evidence.get("prereg", {})
        if binding.get("object") != prereg:
            errors.append("prereg object mismatch")
        if binding.get("canonical_sha256") != _canonical_sha256(prereg):
            errors.append("prereg hash mismatch")
    except (OSError, ValueError) as exc:
        errors.append(f"prereg load failure: {type(exc).__name__}")

    matrix = evidence.get("api_matrix")
    if not isinstance(matrix, list) or len(matrix) != 24:
        errors.append("api_matrix must contain 24 rows")
    else:
        for index, row in enumerate(matrix):
            try:
                recomputed = audit_one(
                    float(row["fx"]),
                    r_over_l=float(row["r_over_l"]),
                    L=float(row["L"]),
                    u_in=float(row["u_in"]),
                    rho0=float(row["rho0"]),
                    area_ratio=float(row["area_ratio"]),
                )
                if recomputed["passed"] is not True:
                    errors.append(f"api_matrix[{index}] failed recomputation")
                for key in (
                    "expected_old_over_correct",
                    "old_over_correct_analytical",
                    "old_over_correct_pidl",
                    "repair_vs_production_pidl_rel_error",
                ):
                    if not _close(row.get(key), recomputed[key]):
                        errors.append(f"api_matrix[{index}].{key} mismatch")
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"api_matrix[{index}] invalid: {type(exc).__name__}")

    invalid = evidence.get("invalid_inputs")
    if not isinstance(invalid, list) or len(invalid) != 18:
        errors.append("invalid_inputs must contain 18 rows")
    else:
        recomputed_invalid = evaluate_invalid_cases()
        for index, (stored, fresh) in enumerate(zip(invalid, recomputed_invalid)):
            if stored.get("name") != fresh["name"]:
                errors.append(f"invalid_inputs[{index}] name mismatch")
            if stored.get("rejected") is not True or fresh["rejected"] is not True:
                errors.append(f"invalid_inputs[{index}] was not rejected")

    micro_runs = evidence.get("micro_runs")
    if not isinstance(micro_runs, list) or len(micro_runs) != 2:
        errors.append("micro_runs must contain 2 rows")
    else:
        for index, run in enumerate(micro_runs):
            try:
                config = run["config"]
                length = float(config["L"])
                speed = float(config["u_in"])
                density = float(config["rho0"])
                radius_ratio = float(config["r_over_l"])
                history = run["force_history"]
                if len(history) != int(config["steps"]):
                    errors.append(f"micro_runs[{index}] force history length mismatch")
                fx_values = [float(row["fx"]) for row in history]
                recomputed_ct = [
                    compute_ct_analytical(fx, length, speed, density)
                    for fx in fx_values
                ]
                if len(run["ct_series_analytical"]) != len(recomputed_ct) or any(
                    not _close(a, b)
                    for a, b in zip(run["ct_series_analytical"], recomputed_ct)
                ):
                    errors.append(f"micro_runs[{index}] C_T series mismatch")
                normalization = audit_one(
                    float(run["solver"]["file_tail_mean"]),
                    r_over_l=radius_ratio,
                    L=length,
                    u_in=speed,
                    rho0=density,
                )
                for key in (
                    "old_over_correct_analytical",
                    "old_over_correct_pidl",
                    "repair_vs_production_pidl_rel_error",
                ):
                    if not _close(
                        run["normalization"].get(key), normalization[key]
                    ):
                        errors.append(f"micro_runs[{index}].{key} mismatch")
                stationarity = STATIONARITY.assess_stationarity_strict(
                    recomputed_ct,
                    total_steps=int(config["steps"]),
                    warmup_steps=int(config["warm_steps"]),
                    flow_through_steps=float(config["flow_through_steps"]),
                )
                stored_stationarity = run["stationarity"]
                for key in (
                    "stationary",
                    "warmup_ftt",
                    "window_fraction",
                    "n_complete_ftt_blocks",
                    "ci95_pct_ftt_blocks",
                ):
                    if not _close(
                        stored_stationarity.get(key), stationarity.get(key)
                    ):
                        errors.append(f"micro_runs[{index}].stationarity.{key} mismatch")
                if stationarity["stationary"] is not False:
                    errors.append(f"micro_runs[{index}] unexpectedly stationary")
                if run.get("valid_ct_claim") is not False:
                    errors.append(f"micro_runs[{index}] asserts a valid C_T")
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"micro_runs[{index}] invalid: {type(exc).__name__}")

    summary = evidence.get("summary", {})
    expected_summary = {
        "n_api_cases": 24,
        "n_api_passed": 24,
        "n_invalid_cases": 18,
        "n_invalid_rejected": 18,
        "n_micro_runs": 2,
        "n_stationary": 0,
        "n_not_stationary": 2,
        "all_valid_ct_claims_false": True,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            errors.append(f"summary.{key} mismatch")
    return errors


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    matrix = evidence["api_matrix"]
    l40 = next(row for row in matrix if row["L"] == 40.0 and row["u_in"] == 0.06 and row["rho0"] == 1.0)
    l60 = next(row for row in matrix if row["L"] == 60.0 and row["u_in"] == 0.06 and row["rho0"] == 1.0)
    lines = [
        "# X118 — X10 dynamic-pressure normalization repair proposal",
        "",
        "## 1. Case and frozen criterion",
        "",
        "The reviewed X10 staircase converts raw lattice force to a coefficient with area-only denominators. "
        "The frozen definition is `C_T = fx / (0.5*rho0*u_in^2*S_lu2)`. "
        "The repair is isolated in a new module; X10 and its tests are unchanged.",
        "",
        "## 2. Method",
        "",
        "- Recompute 24 legal parameter combinations through old X10, repaired X118, independent algebra, and the production piDL helper.",
        "- Probe 18 predeclared invalid inputs and require fail-closed behavior.",
        "- Run two real local production-path micro-cases at L=40/60, Re=1000, 30 steps after 5 warmup steps, logging every step.",
        "- Replay the frozen strict stationarity gate on each repaired C_T series.",
        "",
        "## 3. Results",
        "",
        f"- Legal API matrix: **{summary['n_api_passed']}/{summary['n_api_cases']} passed**; maximum relative error **{summary['max_api_rel_error']:.3e}**.",
        f"- Invalid inputs: **{summary['n_invalid_rejected']}/{summary['n_invalid_cases']} rejected**.",
        f"- Old X10 / correct ratio: **{l40['old_over_correct_analytical']:.6g} at L=40** and **{l60['old_over_correct_analytical']:.6g} at L=60** for u_in=0.06 and rho0=1.",
        "- The ratio matches `q*L^2`; it is not a universal constant.",
        "",
        "| run | tail samples | old/correct analytic | old/correct piDL | repair/production rel. error | warmup FTT | complete FTT blocks | CI95 % | stationary |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run in evidence["micro_runs"]:
        stationarity = run["stationarity"]
        ci = stationarity.get("ci95_pct_ftt_blocks")
        lines.append(
            "| {run_id} | {tail} | {oa:.9g} | {op:.9g} | {err:.3e} | {warm:.6g} | {blocks} | {ci} | {status} |".format(
                run_id=run["run_id"],
                tail=run["solver"]["tail_samples"],
                oa=run["normalization"]["old_over_correct_analytical"],
                op=run["normalization"]["old_over_correct_pidl"],
                err=run["normalization"]["repair_vs_production_pidl_rel_error"],
                warm=stationarity["warmup_ftt"],
                blocks=stationarity["n_complete_ftt_blocks"],
                ci="null" if ci is None else f"{ci:.6g}",
                status=stationarity["stationarity_verdict"],
            )
        )
    lines.extend(
        [
            "",
            f"Stationarity: **{summary['n_not_stationary']}/{summary['n_micro_runs']} not stationary**; "
            f"valid-C_T claims asserted: **{0 if summary['all_valid_ct_claims_false'] else 'invalid'}**.",
            "",
            "## 4. Error judgment",
            "",
            "The normalization identity and repaired/reference comparisons satisfy the predeclared `1e-12` relative gate. "
            "No micro-run is stationary, so physical error against the experimental anchor is **not evaluated**. "
            "The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.",
            "",
            "## 5. Limitations and remediation",
            "",
            "- This is a repair proposal and evidence bundle, not a modification of X10.",
            "- The two micro-runs are transient diagnostics; they cannot validate resistance accuracy.",
            "- Integration should replace both X10 denominators, record the area basis, and attach a machine-readable stationarity result before exposing a valid C_T.",
            "- Only total force is used; no pressure/friction decomposition is claimed.",
            "- Independent review is pending; the executor does not self-approve.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --run",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x118_x10_normalization_fix.py --check",
            "PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x118_test_x10_normalization_fix.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(evidence: dict[str, Any], output: Path = DEFAULT_OUT, markdown: Path = DEFAULT_MD) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown.write_text(render_markdown(evidence), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run micro-cases and write evidence")
    mode.add_argument("--check", action="store_true", help="validate committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run deterministic API probes only")
    args = parser.parse_args(argv)

    if args.selftest:
        matrix = api_matrix()
        invalid = evaluate_invalid_cases()
        ok = all(row["passed"] for row in matrix) and all(
            row["rejected"] for row in invalid
        )
        print(
            json.dumps(
                {
                    "ok": ok,
                    "api_passed": sum(row["passed"] for row in matrix),
                    "api_total": len(matrix),
                    "invalid_rejected": sum(row["rejected"] for row in invalid),
                    "invalid_total": len(invalid),
                },
                sort_keys=True,
            )
        )
        return 0 if ok else 1

    if args.run:
        evidence = build_evidence()
        errors = validate_evidence(evidence)
        if errors:
            print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False))
            return 1
        write_evidence(evidence)
        print(
            json.dumps(
                {
                    "ok": True,
                    "output": str(DEFAULT_OUT.relative_to(REPO_ROOT)),
                    "markdown": str(DEFAULT_MD.relative_to(REPO_ROOT)),
                    "summary": evidence["summary"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    evidence = load_json_strict(DEFAULT_OUT)
    errors = validate_evidence(evidence)
    print(
        json.dumps(
            {"ok": not errors, "errors": errors, "summary": evidence.get("summary")},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
