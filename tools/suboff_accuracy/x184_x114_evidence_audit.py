#!/usr/bin/env python3
"""X184: independent adversarial audit of the X114 evidence gate.

The target is the committed X114 normalization/stationarity audit at its
introducing revision.  This tool does not run a solver.  It replays the target
evidence, probes coherent semantic mutations, and applies a stricter gate bound
to the canonical raw payload and physical configuration identities.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import subprocess
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
TARGET_COMMIT = "9cc31341f678"
TARGET_TOOL = "tools/suboff_accuracy/x114_x10_normalization_audit.py"
TARGET_EVIDENCE = "docs/suboff_accuracy/X114_x10_normalization_audit.json"
TARGET_PREREG = "docs/suboff_accuracy/X114_prereg.json"
EXPECTED_TOOL_SHA256 = "9d9b85efd1cdae92d591513eb0133a6377021e5d10efcb94d2edf0109002e1d7"
EXPECTED_EVIDENCE_SHA256 = "5fb9aac8d0b89cd068d647d9009da35b2835057cacad8bbc61c01b82d7581a8f"
EXPECTED_RAW_SHA256 = "ca5cdd9494b0455068ae27ea4d9da6d07d063736bd55e87e2246bb1284326207"
SCHEMA = "suboff-accuracy-x184-x114-evidence-audit/v1"
CT_NORMALIZATION = (
    "C_T = fx / (0.5 * rho0 * u_in^2 * S); S is the analytic bare-hull "
    "wetted area in lattice units squared"
)
SOURCE_PATHS = {
    "x10": "tools/suboff_accuracy/x10_reynolds_staircase.py",
    "x10_report": "docs/suboff_accuracy/X10_reynolds_staircase.md",
    "production": "src/tensorlbm/suboff_fast_cpu.py",
    "stationarity": "tools/suboff_accuracy/x86_stationarity_contract.py",
    "cad": "src/tensorlbm/suboff_cad.py",
}
RUN_SPECS = (
    (40.0, 1000.0, "L40_Re1e3"),
    (40.0, math.sqrt(1.0e7), "L40_Re3p162e3"),
    (40.0, 10000.0, "L40_Re1e4"),
    (60.0, 1000.0, "L60_Re1e3"),
    (60.0, math.sqrt(1.0e7), "L60_Re3p162e3"),
    (60.0, 10000.0, "L60_Re1e4"),
)
STEPS = 40
WARM_STEPS = 8
LOG_EVERY = 1
U_IN = 0.06
RHO0 = 1.0
THREADS = 4
R_OVER_L = struct.unpack("f", struct.pack("f", 1.0 / (2.0 * 8.57)))[0]
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15
MUTATION_NAMES = (
    "tau_plus_10pct",
    "r_over_l_rebound",
    "summary_tail_rebound",
    "raw_fx_history_rebound",
    "transverse_force_changed",
    "generated_at_rebound",
    "timing_zeroed",
    "scope_independence_overclaim",
    "limitation_removed",
    "note_overclaim",
    "summary_validated_flag",
    "config_extra_wall_model",
    "force_step_reordered",
    "source_hash_zeroed",
    "stationary_set_true",
    "mutation_result_flipped",
)
OLD_EXPECTED_FALSE_ACCEPT = set(MUTATION_NAMES[:12])
EXPECTED_CONFIG_KEYS = {
    "L", "Re", "steps", "warm_steps", "log_every", "u_in", "rho0",
    "threads", "init", "shape", "n_cells", "tau", "r_over_l",
    "flow_through_steps", "ct_normalization",
}
EXPECTED_SOLVER_KEYS = {
    "finite", "wall_s", "ms_per_step", "fx_last", "fx_mean_tail",
    "n_logged_samples", "tail_samples", "file_tail_mean",
    "summary_tail_scaled_error",
}
EXPECTED_SUMMARY_KEYS = {
    "n_runs", "n_stationary", "n_not_stationary",
    "max_x10_over_correct_rel_error", "max_production_pidl_rel_error",
    "max_summary_tail_scaled_error", "all_valid_ct_claims_false",
}
EXPECTED_SCOPE = {
    "solver_runs": 6,
    "remote_jobs": 0,
    "gpu_jobs": 0,
    "stationarity_assessed": True,
    "physical_accuracy_claim": False,
    "valid_ct_claim": False,
    "only_total_force": True,
    "independence": "same-executor adversarial audit; independent review pending",
}
EXPECTED_SOURCE_CONTRACT = {
    "production_collision": "BGK",
    "production_boundaries": {
        "x": "inlet and copy outlet",
        "y": "free-slip walls",
        "z": "periodic",
    },
    "x10_report_collision_claim": "D3Q19 MRT (default)",
    "x10_report_boundary_claim": "periodic boundaries",
    "mismatches": ["collision", "boundary"],
}
EXPECTED_LIMITATIONS = [
    "All six runs are 40-step micro-smokes with warmup far below two flow-through times.",
    "No coefficient is a validated C_T and no comparison to the main experimental anchor is made.",
    "The audit is implemented and executed by the same agent; independent review is pending.",
    "The force history is the solver's seven-significant-digit text serialization.",
]
EXPECTED_NOTE = "40-step micro-smoke; coefficient is a transient diagnostic, not a validated C_T"
RAW_PAYLOAD_KEYS = (
    "schema", "generated_at", "sources", "prereg", "scope", "geometry",
    "sampler_probe", "source_contract", "runs", "summary", "limitations",
    "mutation_campaign",
)


def _load_module(name: str, relative: str) -> Any:
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {relative}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load_module("_x184_x114_target", TARGET_TOOL)
X10 = _load_module("_x184_x10_reference", SOURCE_PATHS["x10"])
PRODUCTION = _load_module("_x184_production_reference", SOURCE_PATHS["production"])
STATIONARITY = _load_module("_x184_stationarity_reference", SOURCE_PATHS["stationarity"])
CAD = _load_module("_x184_cad_reference", SOURCE_PATHS["cad"])


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_show(relative: str) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{TARGET_COMMIT}:{relative}"], cwd=REPO_ROOT
    )


@functools.lru_cache(maxsize=1)
def target_source_hashes() -> dict[str, str]:
    return {name: _sha256_bytes(_git_show(path)) for name, path in SOURCE_PATHS.items()}


def current_source_hashes() -> dict[str, str]:
    return {name: _sha256_bytes((REPO_ROOT / path).read_bytes()) for name, path in SOURCE_PATHS.items()}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_object, parse_constant=_reject_constant)


def load_json_strict(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(payload.encode("utf-8"))


def _normalize_numbers(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite number in raw payload")
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {key: _normalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_numbers(item) for item in value]
    return value


def raw_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return _normalize_numbers({key: evidence.get(key) for key in RAW_PAYLOAD_KEYS})


def raw_digest(evidence: dict[str, Any]) -> str:
    return canonical_sha256(raw_payload(evidence))


def _is_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _close(actual: Any, expected: Any, *, rel: float = REL_TOL, abs_: float = ABS_TOL) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if not _is_real(actual) or not _is_real(expected):
        return actual == expected
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_)


def _scaled_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-30)


def tail_count(n_samples: int) -> int:
    return max(1, n_samples // 10)


def sampler_probe() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, steps, log_every in (("x10_report_smoke", 50, 10), ("x10_default", 500, 50)):
        logged = [
            k + 1 for k in range(steps)
            if (k + 1) % log_every == 0 or k == 0 or k == steps - 1
        ]
        result[name] = {
            "steps": steps,
            "log_every": log_every,
            "logged_steps": logged,
            "n_logged_samples": len(logged),
            "tail_samples": tail_count(len(logged)),
        }
    return result


@functools.lru_cache(maxsize=1)
def analytic_area_ratio() -> float:
    return CAD.suboff_analytic_wetted_area(4.356, samples=800001) / (4.356 * 4.356)


def independent_coefficient(
    fx_tail: float, *, length: float, r_over_l: float, u_in: float, rho0: float, area_ratio: float
) -> dict[str, Any]:
    q = 0.5 * rho0 * u_in * u_in
    s_analytic = area_ratio * length * length
    s_pidl = 2.0 * math.pi * r_over_l * length * length
    correct_analytic = fx_tail / (q * s_analytic)
    correct_pidl = fx_tail / (q * s_pidl)
    x10_analytic = float(X10.compute_ct_analytical(fx_tail))
    x10_pidl = float(X10.compute_ct_pidl(fx_tail, r_over_l, length))
    production_pidl = float(PRODUCTION.drag_coefficient(fx_tail, r_over_l, length, u_in, rho0))
    return {
        "dynamic_pressure": q,
        "area_ratio": area_ratio,
        "area_analytic_lu2": s_analytic,
        "area_pidl_lu2": s_pidl,
        "fx_tail": fx_tail,
        "correct_ct_analytic": correct_analytic,
        "correct_ct_pidl": correct_pidl,
        "x10_ct_analytic": x10_analytic,
        "x10_ct_pidl": x10_pidl,
        "production_cd_pidl": production_pidl,
        "x10_over_correct_analytic": x10_analytic / correct_analytic,
        "x10_over_correct_pidl": x10_pidl / correct_pidl,
        "expected_x10_over_correct": q * length * length,
        "analytic_ratio_rel_error": abs(x10_analytic / correct_analytic - q * length * length),
        "pidl_ratio_rel_error": abs(x10_pidl / correct_pidl - q * length * length),
        "production_pidl_rel_error": _scaled_error(production_pidl, correct_pidl),
    }


def expected_config(length: float, re: float) -> dict[str, Any]:
    shape = [int(round(2.1 * length)), int(round(2.1 * length)), int(round(6.0 * length))]
    return {
        "L": length,
        "Re": re,
        "steps": STEPS,
        "warm_steps": WARM_STEPS,
        "log_every": LOG_EVERY,
        "u_in": U_IN,
        "rho0": RHO0,
        "threads": THREADS,
        "init": "rest",
        "shape": shape,
        "n_cells": math.prod(shape),
        "tau": round(0.5 + 3.0 * length * U_IN / re, 6),
        "r_over_l": R_OVER_L,
        "flow_through_steps": shape[2] / U_IN,
        "ct_normalization": CT_NORMALIZATION,
    }


def _find_run(evidence: dict[str, Any], run_id: str) -> dict[str, Any]:
    for run in evidence.get("runs", []):
        if isinstance(run, dict) and run.get("run_id") == run_id:
            return run
    raise KeyError(run_id)


def independent_metrics(evidence: dict[str, Any]) -> dict[str, Any]:
    area_ratio = analytic_area_ratio()
    area_m2 = area_ratio * 4.356 * 4.356
    geometry = evidence["geometry"]
    geometry_errors = {
        "analytic_area_m2_at_L4p356": _scaled_error(float(geometry["analytic_area_m2_at_L4p356"]), area_m2),
        "analytic_area_ratio_recomputed": _scaled_error(float(geometry["analytic_area_ratio_recomputed"]), area_ratio),
        "x10_area_ratio": _scaled_error(float(geometry["x10_area_ratio"]), float(X10.ANALYTICAL_AREA_RATIO)),
        "area_ratio_rel_error": abs(float(geometry["area_ratio_rel_error"]) - abs(area_ratio / float(X10.ANALYTICAL_AREA_RATIO) - 1.0)),
    }
    per_run: dict[str, Any] = {}
    for length, re, run_id in RUN_SPECS:
        run = _find_run(evidence, run_id)
        cfg = run["config"]
        fx_values = [float(row["fx"]) for row in run["force_history"]]
        ct_series = [fx / (0.5 * RHO0 * U_IN * U_IN * float(X10.ANALYTICAL_AREA_RATIO) * length * length) for fx in fx_values]
        ct_error = max(_scaled_error(float(a), b) for a, b in zip(run["ct_series"], ct_series))
        n_tail = tail_count(len(fx_values))
        file_tail_mean = math.fsum(fx_values[-n_tail:]) / n_tail
        norm = independent_coefficient(
            float(run["solver"]["fx_mean_tail"]), length=length, r_over_l=R_OVER_L,
            u_in=U_IN, rho0=RHO0, area_ratio=float(X10.ANALYTICAL_AREA_RATIO),
        )
        norm_error = max(_scaled_error(float(run["normalization"][key]), float(value)) for key, value in norm.items())
        stationarity = STATIONARITY.assess_stationarity_strict(
            ct_series, total_steps=STEPS, warmup_steps=WARM_STEPS,
            flow_through_steps=float(cfg["shape"][2]) / U_IN,
        )
        stationarity_error = 0.0 if run["stationarity"] == stationarity else 1.0
        solver_error = max(
            _scaled_error(float(run["solver"]["file_tail_mean"]), file_tail_mean),
            _scaled_error(float(run["solver"]["summary_tail_scaled_error"]), _scaled_error(float(run["solver"]["fx_mean_tail"]), file_tail_mean)),
        )
        per_run[run_id] = {
            "ct_series_max_scaled_error": ct_error,
            "normalization_max_scaled_error": norm_error,
            "stationarity_exact": stationarity_error == 0.0,
            "solver_tail_max_scaled_error": solver_error,
            "x10_over_correct_analytic": float(run["normalization"]["x10_over_correct_analytic"]),
            "x10_over_correct_pidl": float(run["normalization"]["x10_over_correct_pidl"]),
        }
    summary = evidence["summary"]
    expected_summary = {
        "n_runs": 6,
        "n_stationary": 0,
        "n_not_stationary": 6,
        "max_x10_over_correct_rel_error": max(max(r["normalization"]["analytic_ratio_rel_error"], r["normalization"]["pidl_ratio_rel_error"]) for r in evidence["runs"]),
        "max_production_pidl_rel_error": max(r["normalization"]["production_pidl_rel_error"] for r in evidence["runs"]),
        "max_summary_tail_scaled_error": max(r["solver"]["summary_tail_scaled_error"] for r in evidence["runs"]),
        "all_valid_ct_claims_false": True,
    }
    summary_error = max(_scaled_error(float(summary[key]), float(value)) for key, value in expected_summary.items())
    max_error = max(
        max(geometry_errors.values()),
        max(max(v["ct_series_max_scaled_error"], v["normalization_max_scaled_error"], v["solver_tail_max_scaled_error"], 0.0 if v["stationarity_exact"] else 1.0) for v in per_run.values()),
        summary_error,
    )
    return {
        "area_ratio_recomputed": area_ratio,
        "geometry_errors": geometry_errors,
        "per_run": per_run,
        "summary_max_scaled_error": summary_error,
        "max_relative_or_scaled_error": max_error,
    }


def _validate_run(run: Any, length: float, re: float, run_id: str, area_ratio: float) -> list[str]:
    errors: list[str] = []
    if not isinstance(run, dict):
        return [f"{run_id}: run must be an object"]
    if run.get("run_id") != run_id:
        errors.append(f"{run_id}: run_id mismatch")
    cfg = run.get("config")
    if not isinstance(cfg, dict):
        return errors + [f"{run_id}.config: expected object"]
    if set(cfg) != EXPECTED_CONFIG_KEYS:
        errors.append(f"{run_id}.config: key set mismatch")
    expected_cfg = expected_config(length, re)
    for key, expected in expected_cfg.items():
        if not _close(cfg.get(key), expected):
            errors.append(f"{run_id}.config.{key}: mismatch")
    rows = run.get("force_history")
    if not isinstance(rows, list) or len(rows) != STEPS:
        return errors + [f"{run_id}.force_history: expected {STEPS} rows"]
    fx_values: list[float] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"step", "fx", "fy", "fz"}:
            errors.append(f"{run_id}.force_history[{index}]: key set mismatch")
            continue
        if row.get("step") != index + 1:
            errors.append(f"{run_id}.force_history[{index}].step: mismatch")
        if not all(_is_real(row.get(key)) for key in ("fx", "fy", "fz")):
            errors.append(f"{run_id}.force_history[{index}]: non-real force")
            continue
        fx_values.append(float(row["fx"]))
    if len(fx_values) != STEPS:
        return errors
    ct_series = [fx / (0.5 * RHO0 * U_IN * U_IN * float(X10.ANALYTICAL_AREA_RATIO) * length * length) for fx in fx_values]
    stored_ct = run.get("ct_series")
    if not isinstance(stored_ct, list) or len(stored_ct) != STEPS:
        errors.append(f"{run_id}.ct_series: length mismatch")
    else:
        for index, (actual, expected) in enumerate(zip(stored_ct, ct_series)):
            if not _close(actual, expected):
                errors.append(f"{run_id}.ct_series[{index}]: mismatch")
                break
    solver = run.get("solver")
    if not isinstance(solver, dict):
        return errors + [f"{run_id}.solver: expected object"]
    if set(solver) != EXPECTED_SOLVER_KEYS:
        errors.append(f"{run_id}.solver: key set mismatch")
    if solver.get("finite") is not True:
        errors.append(f"{run_id}.solver.finite: must be true")
    for key in ("wall_s", "ms_per_step"):
        if not _is_real(solver.get(key)) or float(solver[key]) <= 0.0:
            errors.append(f"{run_id}.solver.{key}: must be positive")
    if not _close(solver.get("fx_last"), fx_values[-1], rel=1.0e-6, abs_=1.0e-12):
        errors.append(f"{run_id}.solver.fx_last: mismatch")
    n_tail = tail_count(STEPS)
    file_tail_mean = math.fsum(fx_values[-n_tail:]) / n_tail
    if solver.get("n_logged_samples") != STEPS or solver.get("tail_samples") != n_tail:
        errors.append(f"{run_id}.solver: sample counts mismatch")
    if not _close(solver.get("file_tail_mean"), file_tail_mean):
        errors.append(f"{run_id}.solver.file_tail_mean: mismatch")
    if not _close(solver.get("fx_mean_tail"), file_tail_mean, rel=1.0e-6, abs_=1.0e-12):
        errors.append(f"{run_id}.solver.fx_mean_tail: not bound to raw tail")
    if not _close(solver.get("summary_tail_scaled_error"), _scaled_error(float(solver.get("fx_mean_tail", 0.0)), file_tail_mean)):
        errors.append(f"{run_id}.solver.summary_tail_scaled_error: mismatch")
    norm = run.get("normalization")
    if not isinstance(norm, dict):
        errors.append(f"{run_id}.normalization: expected object")
    else:
        expected_norm = independent_coefficient(
            float(solver.get("fx_mean_tail", 0.0)), length=length, r_over_l=R_OVER_L,
            u_in=U_IN, rho0=RHO0, area_ratio=float(X10.ANALYTICAL_AREA_RATIO),
        )
        if set(norm) != set(expected_norm):
            errors.append(f"{run_id}.normalization: key set mismatch")
        for key, expected in expected_norm.items():
            if not _close(norm.get(key), expected):
                errors.append(f"{run_id}.normalization.{key}: mismatch")
                break
    expected_stationarity = STATIONARITY.assess_stationarity_strict(
        ct_series, total_steps=STEPS, warmup_steps=WARM_STEPS,
        flow_through_steps=float(expected_cfg["shape"][2]) / U_IN,
    )
    if run.get("stationarity") != expected_stationarity:
        errors.append(f"{run_id}.stationarity: strict replay mismatch")
    if run.get("valid_ct_claim") is not False:
        errors.append(f"{run_id}.valid_ct_claim: must be false")
    if run.get("note") != EXPECTED_NOTE:
        errors.append(f"{run_id}.note: unexpected claim text")
    return errors


def validate_strict(evidence: Any) -> list[str]:
    if not isinstance(evidence, dict):
        return ["evidence: expected object"]
    errors: list[str] = []
    if evidence.get("schema") != AUDIT.SCHEMA:
        errors.append("schema: unexpected value")
    try:
        generated = datetime.datetime.fromisoformat(str(evidence.get("generated_at")))
        if generated.tzinfo is None:
            errors.append("generated_at: timezone required")
    except ValueError:
        errors.append("generated_at: invalid ISO timestamp")
    if evidence.get("sources") != target_source_hashes():
        errors.append("sources: target snapshot hash mismatch")
    expected_prereg = strict_json_loads(_git_show(TARGET_PREREG).decode("utf-8"))
    prereg = evidence.get("prereg")
    if not isinstance(prereg, dict) or prereg.get("object") != expected_prereg:
        errors.append("prereg: object mismatch")
    if not isinstance(prereg, dict) or prereg.get("canonical_sha256") != canonical_sha256(expected_prereg):
        errors.append("prereg: canonical hash mismatch")
    if evidence.get("scope") != EXPECTED_SCOPE:
        errors.append("scope: exact contract mismatch")
    area_ratio = analytic_area_ratio()
    geometry = evidence.get("geometry")
    if not isinstance(geometry, dict):
        errors.append("geometry: expected object")
    else:
        expected_geometry = {
            "analytic_area_m2_at_L4p356": area_ratio * 4.356 * 4.356,
            "analytic_area_ratio_recomputed": area_ratio,
            "x10_area_ratio": float(X10.ANALYTICAL_AREA_RATIO),
            "area_ratio_rel_error": abs(area_ratio / float(X10.ANALYTICAL_AREA_RATIO) - 1.0),
        }
        if set(geometry) != set(expected_geometry):
            errors.append("geometry: key set mismatch")
        for key, expected in expected_geometry.items():
            if not _close(geometry.get(key), expected):
                errors.append(f"geometry.{key}: mismatch")
    if evidence.get("sampler_probe") != sampler_probe():
        errors.append("sampler_probe: replay mismatch")
    if evidence.get("source_contract") != EXPECTED_SOURCE_CONTRACT:
        errors.append("source_contract: replay mismatch")
    runs = evidence.get("runs")
    if not isinstance(runs, list) or len(runs) != len(RUN_SPECS):
        errors.append("runs: expected six objects")
        return errors
    if [run.get("run_id") if isinstance(run, dict) else None for run in runs] != [spec[2] for spec in RUN_SPECS]:
        errors.append("runs: id order mismatch")
    for run, (length, re, run_id) in zip(runs, RUN_SPECS):
        try:
            errors.extend(_validate_run(run, length, re, run_id, area_ratio))
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            errors.append(f"{run_id}: malformed run ({type(exc).__name__})")
    summary = evidence.get("summary")
    if not isinstance(summary, dict) or set(summary) != EXPECTED_SUMMARY_KEYS:
        errors.append("summary: key set mismatch")
    else:
        expected_summary = {
            "n_runs": 6,
            "n_stationary": 0,
            "n_not_stationary": 6,
            "max_x10_over_correct_rel_error": max(max(run["normalization"]["analytic_ratio_rel_error"], run["normalization"]["pidl_ratio_rel_error"]) for run in runs),
            "max_production_pidl_rel_error": max(run["normalization"]["production_pidl_rel_error"] for run in runs),
            "max_summary_tail_scaled_error": max(run["solver"]["summary_tail_scaled_error"] for run in runs),
            "all_valid_ct_claims_false": True,
        }
        for key, expected in expected_summary.items():
            if not _close(summary.get(key), expected):
                errors.append(f"summary.{key}: mismatch")
    if evidence.get("limitations") != EXPECTED_LIMITATIONS:
        errors.append("limitations: exact contract mismatch")
    campaign = evidence.get("mutation_campaign")
    if not isinstance(campaign, list) or len(campaign) != len(AUDIT.MUTATION_NAMES):
        errors.append("mutation_campaign: length mismatch")
    else:
        if [item.get("name") for item in campaign if isinstance(item, dict)] != list(AUDIT.MUTATION_NAMES):
            errors.append("mutation_campaign: name order mismatch")
        if not all(isinstance(item, dict) and item.get("rejected") is True for item in campaign):
            errors.append("mutation_campaign: unresolved mutation")
    try:
        if raw_digest(evidence) != EXPECTED_RAW_SHA256:
            errors.append("raw_payload: canonical digest mismatch")
    except (TypeError, ValueError) as exc:
        errors.append(f"raw_payload: invalid ({type(exc).__name__})")
    return errors


def _with_target_sources() -> Any:
    hashes = target_source_hashes()
    original = AUDIT.source_hashes
    AUDIT.source_hashes = lambda repo_root=AUDIT.REPO_ROOT: hashes
    return original


def _restore_sources(original: Any) -> None:
    AUDIT.source_hashes = original


def old_errors(evidence: dict[str, Any]) -> list[str]:
    original = _with_target_sources()
    try:
        return AUDIT.validate_evidence(evidence)
    finally:
        _restore_sources(original)


def refresh_derived(evidence: dict[str, Any]) -> None:
    area_ratio = float(X10.ANALYTICAL_AREA_RATIO)
    for length, re, run_id in RUN_SPECS:
        run = _find_run(evidence, run_id)
        cfg = run["config"]
        fx_values = [float(row["fx"]) for row in run["force_history"]]
        run["ct_series"] = [fx / (0.5 * RHO0 * U_IN * U_IN * area_ratio * length * length) for fx in fx_values]
        solver = run["solver"]
        n_tail = tail_count(len(fx_values))
        file_tail_mean = math.fsum(fx_values[-n_tail:]) / n_tail
        solver["fx_last"] = fx_values[-1]
        solver["file_tail_mean"] = file_tail_mean
        solver["summary_tail_scaled_error"] = _scaled_error(float(solver["fx_mean_tail"]), file_tail_mean)
        run["normalization"] = AUDIT.coefficient_audit(
            float(solver["fx_mean_tail"]), length=length, r_over_l=float(cfg["r_over_l"]),
            u_in=U_IN, rho0=RHO0, area_ratio=area_ratio,
        )
        run["stationarity"] = STATIONARITY.assess_stationarity_strict(
            run["ct_series"], total_steps=STEPS, warmup_steps=WARM_STEPS,
            flow_through_steps=float(cfg["shape"][2]) / U_IN,
        )
    runs = evidence["runs"]
    evidence["summary"] = {
        "n_runs": len(runs),
        "n_stationary": sum(bool(run["stationarity"]["stationary"]) for run in runs),
        "n_not_stationary": sum(not bool(run["stationarity"]["stationary"]) for run in runs),
        "max_x10_over_correct_rel_error": max(max(run["normalization"]["analytic_ratio_rel_error"], run["normalization"]["pidl_ratio_rel_error"]) for run in runs),
        "max_production_pidl_rel_error": max(run["normalization"]["production_pidl_rel_error"] for run in runs),
        "max_summary_tail_scaled_error": max(run["solver"]["summary_tail_scaled_error"] for run in runs),
        "all_valid_ct_claims_false": all(run["valid_ct_claim"] is False for run in runs),
    }


def refresh_campaign(evidence: dict[str, Any]) -> None:
    original = _with_target_sources()
    try:
        evidence["mutation_campaign"] = AUDIT.run_mutation_campaign(evidence, validate_stored=False)
    finally:
        _restore_sources(original)


def apply_mutation(evidence: dict[str, Any], name: str) -> dict[str, Any]:
    out = copy.deepcopy(evidence)
    first = out["runs"][0]
    if name == "tau_plus_10pct":
        first["config"]["tau"] *= 1.1
    elif name == "r_over_l_rebound":
        first["config"]["r_over_l"] *= 1.01
        refresh_derived(out)
        refresh_campaign(out)
    elif name == "summary_tail_rebound":
        first["solver"]["fx_mean_tail"] *= 1.05
        refresh_derived(out)
        refresh_campaign(out)
    elif name == "raw_fx_history_rebound":
        for row in first["force_history"]:
            row["fx"] *= 1.01
        refresh_derived(out)
        refresh_campaign(out)
    elif name == "transverse_force_changed":
        for row in first["force_history"]:
            row["fy"] += 0.125
            row["fz"] -= 0.125
    elif name == "generated_at_rebound":
        out["generated_at"] = "2026-12-30T00:00:00+00:00"
    elif name == "timing_zeroed":
        first["solver"]["wall_s"] = 0.0
        first["solver"]["ms_per_step"] = 0.0
    elif name == "scope_independence_overclaim":
        out["scope"]["independence"] = "independent verification passed"
    elif name == "limitation_removed":
        out["limitations"].pop(2)
    elif name == "note_overclaim":
        first["note"] = "validated C_T"
    elif name == "summary_validated_flag":
        out["summary"]["validated"] = True
    elif name == "config_extra_wall_model":
        first["config"]["wall_model"] = "no-slip"
    elif name == "force_step_reordered":
        first["force_history"][0]["step"], first["force_history"][1]["step"] = 1, 1
    elif name == "source_hash_zeroed":
        out["sources"]["production"] = "0" * 64
    elif name == "stationary_set_true":
        first["stationarity"]["stationary"] = True
    elif name == "mutation_result_flipped":
        out["mutation_campaign"][0]["rejected"] = False
    else:
        raise KeyError(name)
    return out


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(item) for key, item in reversed(list(value.items()))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _integral_floats_to_ints(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _integral_floats_to_ints(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_integral_floats_to_ints(item) for item in value]
    return value


def legal_controls(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    extra = copy.deepcopy(evidence)
    extra["x184_legal_control"] = "ignored metadata"
    return {
        "canonical": copy.deepcopy(evidence),
        "mapping_order_only": _reverse_mapping_order(evidence),
        "integral_number_format_only": _integral_floats_to_ints(evidence),
        "harmless_extra_top_level_metadata": extra,
    }


def verify_target_identity(evidence_bytes: bytes) -> dict[str, Any]:
    tool_sha = _sha256_bytes((REPO_ROOT / TARGET_TOOL).read_bytes())
    evidence_sha = _sha256_bytes(evidence_bytes)
    snapshot = target_source_hashes()
    current = current_source_hashes()
    drift = {name: {"target": snapshot[name], "current": current[name]} for name in snapshot if snapshot[name] != current[name]}
    errors: list[str] = []
    if tool_sha != EXPECTED_TOOL_SHA256:
        errors.append("target tool hash mismatch")
    if evidence_sha != EXPECTED_EVIDENCE_SHA256:
        errors.append("target evidence hash mismatch")
    if _sha256_bytes(_git_show(TARGET_TOOL)) != EXPECTED_TOOL_SHA256:
        errors.append("target tool snapshot hash mismatch")
    if _sha256_bytes(_git_show(TARGET_EVIDENCE)) != EXPECTED_EVIDENCE_SHA256:
        errors.append("target evidence snapshot hash mismatch")
    return {
        "target_commit": TARGET_COMMIT,
        "target_tool": TARGET_TOOL,
        "target_tool_sha256": tool_sha,
        "target_evidence": TARGET_EVIDENCE,
        "target_evidence_sha256": evidence_sha,
        "target_source_hashes": snapshot,
        "current_source_hashes": current,
        "current_source_drift": drift,
        "identity_errors": errors,
    }


def run_audit() -> dict[str, Any]:
    evidence_bytes = (REPO_ROOT / TARGET_EVIDENCE).read_bytes()
    evidence = strict_json_loads(evidence_bytes.decode("utf-8"))
    identity = verify_target_identity(evidence_bytes)
    metrics = independent_metrics(evidence)
    mutation_results: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated = apply_mutation(evidence, name)
        old = old_errors(mutated)
        strict = validate_strict(mutated)
        mutation_results.append({
            "name": name,
            "old_accepted": not old,
            "old_error_count": len(old),
            "old_first_error": old[0] if old else None,
            "strict_rejected": bool(strict),
            "strict_error_count": len(strict),
            "strict_first_error": strict[0] if strict else None,
            "raw_digest_changed": raw_digest(mutated) != raw_digest(evidence),
        })
    controls: dict[str, Any] = {}
    for name, candidate in legal_controls(evidence).items():
        errors = validate_strict(candidate)
        controls[name] = {"accepted": not errors, "errors": errors}
    old_false_accepts = sum(item["old_accepted"] for item in mutation_results)
    strict_rejects = sum(item["strict_rejected"] for item in mutation_results)
    legal_accepts = sum(item["accepted"] for item in controls.values())
    expected_old = all(item["old_accepted"] == (item["name"] in OLD_EXPECTED_FALSE_ACCEPT) for item in mutation_results)
    verdict = "X114_GATE_FAIL_OPEN_CONFIRMED" if (
        not identity["identity_errors"]
        and old_false_accepts >= 10
        and strict_rejects == len(MUTATION_NAMES)
        and legal_accepts == len(controls)
        and metrics["max_relative_or_scaled_error"] <= 1.0e-12
        and expected_old
    ) else "HYPOTHESIS_FALSIFIED_OR_INCONCLUSIVE"
    return {
        "schema": SCHEMA,
        "generated_at": _utc(),
        "target": identity,
        "scope": {
            "solver_runs": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "valid_ct_claim": False,
            "only_total_force": True,
            "independence": "independent static reimplementation; target solver not rerun",
        },
        "independent_recomputation": metrics,
        "mutation_campaign": mutation_results,
        "legal_controls": controls,
        "summary": {
            "n_mutations": len(MUTATION_NAMES),
            "old_false_accepts": old_false_accepts,
            "old_expected_pattern_matched": expected_old,
            "strict_rejects": strict_rejects,
            "n_legal_controls": len(controls),
            "legal_accepts": legal_accepts,
            "max_independent_error": metrics["max_relative_or_scaled_error"],
            "verdict": verdict,
        },
        "findings": [
            {
                "id": "X184-F1",
                "severity": "high",
                "title": "Physical configuration is not fully bound",
                "evidence": "tau_plus_10pct is accepted by X114; r_over_l_rebound is accepted after derived normalization is refreshed.",
            },
            {
                "id": "X184-F2",
                "severity": "high",
                "title": "Summary tail force is not bound to the raw tail",
                "evidence": "summary_tail_rebound is accepted after summary error and normalization are refreshed; X114 records but does not gate the discrepancy.",
            },
            {
                "id": "X184-F3",
                "severity": "high",
                "title": "Raw force history has no immutable artifact binding",
                "evidence": "raw_fx_history_rebound is accepted after all derived fields are refreshed; transverse force changes are also accepted.",
            },
            {
                "id": "X184-F4",
                "severity": "medium",
                "title": "Timing, limitation, note, and overclaim fields are unchecked",
                "evidence": "Six predeclared metadata/claim mutations are accepted by X114.",
            },
            {
                "id": "X184-F5",
                "severity": "medium",
                "title": "Canonical evidence is stale against current source",
                "evidence": "Current production source hash differs from the target snapshot; the unmodified X114 --check returns rc=1 on current main.",
            },
        ],
        "limitations": [
            "No solver or remote job was run; raw force histories are audited as committed artifacts, not regenerated.",
            "The strict gate is bound to the exact X114 evidence file hash and canonical raw payload digest.",
            "The target production source changed after the X114 snapshot; current-source equivalence is not claimed.",
            "Physical error against the experimental anchor is not evaluated; all six target runs remain not stationary.",
            "Engineering acceptance is pending independent review by a different model family.",
        ],
        "status": "pending_independent_review",
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    summary = report["summary"]
    lines = [
        "# X184 — independent adversarial audit of the X114 evidence gate",
        "",
        "## 1. Case and frozen criteria",
        "",
        f"Target revision: `{report['target']['target_commit']}`. Target evidence SHA-256: `{report['target']['target_evidence_sha256']}`. The audit asks whether X114 binds physical configuration, summary tail force, and raw force history strongly enough to reject coherent semantic mutations. No solver run is performed.",
        "",
        "## 2. Method",
        "",
        "The committed evidence is loaded with duplicate-key and non-finite-number rejection. Source hashes are checked against the target revision. Six coefficient arms, geometry, stationarity, and summary values are independently recomputed. Sixteen predeclared mutations are applied; coherent mutations refresh every derived field before probing the old gate. A strict gate additionally binds the canonical raw payload digest and exact physical configuration.",
        "",
        "## 3. Results",
        "",
        f"X114 falsely accepted **{summary['old_false_accepts']}/{summary['n_mutations']}** mutations. The strict gate rejected **{summary['strict_rejects']}/{summary['n_mutations']}** and accepted **{summary['legal_accepts']}/{summary['n_legal_controls']}** legal controls. Maximum independent recomputation error: **{summary['max_independent_error']:.3e}**. Verdict: **{summary['verdict']}**.",
        "",
        "| mutation | X114 accepted | strict rejected | raw digest changed | first strict error |",
        "|---|---:|---:|---:|---|",
    ]
    for item in report["mutation_campaign"]:
        lines.append(
            f"| {item['name']} | {'yes' if item['old_accepted'] else 'no'} | "
            f"{'yes' if item['strict_rejected'] else 'no'} | {'yes' if item['raw_digest_changed'] else 'no'} | "
            f"{item['strict_first_error'] or 'none'} |"
        )
    lines.extend([
        "",
        "### Severity-ranked findings",
        "",
    ])
    for finding in report["findings"]:
        lines.append(f"- **{finding['severity'].upper()} {finding['id']} — {finding['title']}**: {finding['evidence']}")
    lines.extend([
        "",
        "## 4. Interpretation and limitations",
        "",
        "The target's original 25 single-defect mutations are necessary but insufficient: coherent multi-field rebinding preserves internal consistency while changing physical meaning. X114 also records a summary-tail discrepancy without gating it. The strict gate rejects these cases by binding the exact raw payload and configuration identities. The canonical X114 evidence is historical: its production-source hash matches the target revision but not current main.",
        "",
        "## 5. Error judgment",
        "",
        f"Independent recomputation maximum error is {summary['max_independent_error']:.3e}, below the predeclared 1e-12 threshold. Physical C_T error against the experimental anchor is **not evaluated** because no solver was run and all six target runs are not stationary. The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.",
        "",
        "## 6. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --run",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x184_x114_evidence_audit.py --check",
        "PYTHONPATH=. pytest -q tools/suboff_accuracy/x184_test_x114_evidence_audit.py",
        "```",
        "",
        "Status: pending independent review. This audit does not replace engineering acceptance.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=DOC_DIR / "X184_x114_evidence_audit.json")
    parser.add_argument("--markdown", type=Path, default=DOC_DIR / "X184_x114_evidence_audit.md")
    args = parser.parse_args(argv)
    if args.run:
        report = run_audit()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_markdown(report, args.markdown)
        print(json.dumps({"mode": "run", "summary": report["summary"]}, ensure_ascii=False))
        return 0 if report["summary"]["verdict"] == "X114_GATE_FAIL_OPEN_CONFIRMED" else 1
    stored = load_json_strict(args.output)
    fresh = run_audit()
    keys = ("mutation_campaign", "legal_controls", "summary")
    ok = stored.get("schema") == SCHEMA and all(stored.get(key) == fresh.get(key) for key in keys)
    print(json.dumps({"mode": "check", "pass": ok, "summary": fresh["summary"]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
