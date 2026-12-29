#!/usr/bin/env python3
"""Independent numerical and provenance audit for the X49 SUBOFF candidate.

The auditor deliberately does not import the X49 or X46 numerical functions.  It
recomputes the post-warmup C_T and every protocol stationarity field from the raw
solver artifacts, verifies candidate payload hashes and source hashes, binds the
updater/reference source files that X49 omits, and runs a predeclared mutation
matrix against the real X49 check mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CASE_REL = "benchmarks/LBM-SUBOFF-BENCH/case.json"
SOLVER_DIR_REL = "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
REFS_REL = "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
PUBLISHED_RESULTS_REL = "benchmarks/LBM-SUBOFF-BENCH/results.json"
PUBLISHED_VERDICT_REL = "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
X46_EVIDENCE_REL = "docs/suboff_accuracy/X46_bench_stationarity.json"
X49_TOOL_REL = "tools/suboff_accuracy/x49_bench_update.py"
X46_TOOL_REL = "tools/suboff_accuracy/x46_bench_stationarity.py"
X06_TOOL_REL = "tools/suboff_accuracy/x06_stationarity.py"
REFERENCE_REL = "src/tensorlbm/suboff_reference_data.py"
PACKAGE_INIT_REL = "src/tensorlbm/__init__.py"
PACKAGE_VERSION_REL = "src/tensorlbm/_version.py"
TOOLS_INIT_REL = "tools/suboff_accuracy/__init__.py"
X106_TOOL_REL = "tools/suboff_accuracy/x106_x49_numerical_provenance_audit.py"
PREREG_REL = "docs/suboff_accuracy/X106_prereg.json"
RESULTS_REL = "docs/suboff_accuracy/X49_stationarity_aware_results.json"
VERDICT_REL = "docs/suboff_accuracy/X49_stationarity_aware_verdict.json"
AUDIT_REL = "docs/suboff_accuracy/X49_stationarity_aware_audit.json"
MARKDOWN_REL = "docs/suboff_accuracy/X49_stationarity_aware.md"
EVIDENCE_REL = "docs/suboff_accuracy/X106_x49_numerical_provenance_audit.json"
MARKDOWN_OUT_REL = "docs/suboff_accuracy/X106_x49_numerical_provenance_audit.md"

CANDIDATE_RELS = (RESULTS_REL, VERDICT_REL, AUDIT_REL, MARKDOWN_REL)
SOURCE_RELS = (
    CASE_REL,
    REFS_REL,
    PUBLISHED_RESULTS_REL,
    PUBLISHED_VERDICT_REL,
    X46_EVIDENCE_REL,
    X49_TOOL_REL,
    X46_TOOL_REL,
    X06_TOOL_REL,
    REFERENCE_REL,
    PACKAGE_INIT_REL,
    PACKAGE_VERSION_REL,
    TOOLS_INIT_REL,
    X106_TOOL_REL,
    PREREG_REL,
)
EXPECTED_RUNS = {
    "S0-A1": ("primary", "A1", "G1"),
    "S0-A3": ("primary", "A3", "G1"),
    "S0-A5": ("primary", "A5", "G1"),
    "S0-A1-G0": ("diagnostic", "A1", "G0"),
}
EXPECTED_THRESHOLDS = {
    "M1_pass_pct": 5.0,
    "M1_hard_gate_pct": 15.0,
    "M1_strict_band_pct": 3.0,
}
STATIONARITY_KEYS = (
    "flow_through_steps",
    "warmup_steps",
    "warmup_ftt",
    "window_fraction",
    "n_post_warmup_samples",
    "n_ftt_blocks",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "ci95_pct_equal_blocks",
    "post_warmup_mean",
    "stationary",
    "stationarity_verdict",
    "precondition_warmup_ge_2ftt",
    "precondition_window_ge_20pct",
    "item2_split_half_le_2pct",
    "item3_ci95_ftt_le_1pct",
)
T975 = (
    math.inf, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365,
    2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
    2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.072,
    2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)
MUTATION_IDS = (
    "M01_x49_comment",
    "M02_x49_unused_constant",
    "M03_x46_comment",
    "M04_reference_comment",
    "M05_reference_unused_aff8",
    "M06_extra_candidate",
    "M07_results_ct_tamper",
    "M08_verdict_overall_tamper",
    "M09_audit_source_hash_tamper",
    "M10_stationarity_tamper",
    "M11_role_tamper",
    "M12_raw_series_tamper",
    "M13_case_threshold_tamper",
    "M14_duplicate_case_key",
    "M15_nonfinite_candidate",
    "M16_missing_solver_file",
    "M17_coordinated_ct_rewrite",
    "M18_unsafe_source_path",
    "M19_diagnostic_scope_tamper",
    "M20_payload_hash_omitted",
)
PREDICTED_X49_SILENT = {
    "M01_x49_comment",
    "M02_x49_unused_constant",
    "M03_x46_comment",
    "M04_reference_comment",
    "M05_reference_unused_aff8",
    "M06_extra_candidate",
}


class AuditError(ValueError):
    """Raised when an artifact violates the frozen audit contract."""


class DuplicateKeyError(AuditError):
    """Raised when a JSON object contains a duplicate key."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKeyError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise AuditError(f"non-finite JSON constant {value!r}")


def load_json_strict(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except FileNotFoundError as exc:
        raise AuditError(f"missing file: {path.name}") from exc


def canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def payload_hash(payload: Any) -> str:
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_diff(got: Any, expected: Any) -> float:
    if got is None or expected is None:
        return 0.0 if got is expected else math.inf
    if isinstance(got, bool) or isinstance(expected, bool) or isinstance(got, str) or isinstance(expected, str):
        return 0.0 if got == expected else math.inf
    a, b = float(got), float(expected)
    if not math.isfinite(a) or not math.isfinite(b):
        return 0.0 if a == b else math.inf
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def verify_payload_hash(payload: dict[str, Any], label: str) -> str:
    stored = payload.get("payload_sha256")
    if not isinstance(stored, str):
        raise AuditError(f"{label}: missing payload_sha256")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    actual = payload_hash(body)
    if actual != stored:
        raise AuditError(f"{label}: payload hash mismatch")
    return stored


def verify_x49_audit_hash(
    audit: dict[str, Any], *, results_hash: str, verdict_hash: str
) -> dict[str, Any]:
    """Reproduce X49's actual pre-overwrite audit hash and expose its defect."""
    stored = audit.get("payload_sha256")
    if not isinstance(stored, str):
        raise AuditError("audit: missing payload_sha256")
    final_body = {key: value for key, value in audit.items() if key != "payload_sha256"}
    standard_hash = payload_hash(final_body)
    preoverwrite_body = dict(final_body)
    preoverwrite_body["payload_sha256"] = {"results": results_hash, "verdict": verdict_hash}
    actual = payload_hash(preoverwrite_body)
    if actual != stored:
        raise AuditError("audit: X49 pre-overwrite payload hash mismatch")
    return {
        "stored": stored,
        "standard_final_body_hash": standard_hash,
        "x49_preoverwrite_body_hash": actual,
        "standard_verification_pass": standard_hash == stored,
    }


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1e-30 else 1e-30


def _t975(dof: int) -> float:
    if dof < 1:
        return math.inf
    return T975[dof] if dof < len(T975) else 1.96


def flow_through_steps(nx: float, lattice_speed: float) -> float:
    if not math.isfinite(nx) or not math.isfinite(lattice_speed) or nx <= 0 or lattice_speed <= 0:
        raise AuditError("flow-through inputs must be finite and positive")
    return float(nx) / float(lattice_speed)


def half_mean_drift_pct(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return math.inf
    split = n // 2
    return abs(_mean(values[split:]) - _mean(values[:split])) / _scale(values) * 100.0


def trend_pct(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return math.inf
    half = values[n // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denom = math.fsum((i - x_mean) ** 2 for i in range(m))
    y_mean = _mean(half)
    slope = math.fsum((i - x_mean) * (v - y_mean) for i, v in enumerate(half)) / denom
    return abs(slope) * m / _scale(values) * 100.0


def _block_ci_pct(blocks: Sequence[float]) -> float | None:
    if len(blocks) < 2:
        return None
    b_mean = _mean(blocks)
    scale = abs(b_mean) if abs(b_mean) > 1e-30 else 1e-30
    variance = math.fsum((b - b_mean) ** 2 for b in blocks) / (len(blocks) - 1)
    se = math.sqrt(variance / len(blocks)) / scale * 100.0
    return _t975(len(blocks) - 1) * se


def ci95_ftt_pct(values: Sequence[float], ftt: float) -> float | None:
    block_size = max(1, int(ftt))
    n_blocks = len(values) // block_size
    if n_blocks < 8:
        return None
    blocks = [_mean(values[i * block_size : (i + 1) * block_size]) for i in range(n_blocks)]
    return _block_ci_pct(blocks)


def ci95_equal_pct(values: Sequence[float], n_blocks: int = 8) -> float | None:
    block_size = max(1, len(values) // n_blocks)
    blocks = [_mean(values[i * block_size : (i + 1) * block_size]) for i in range(min(n_blocks, len(values) // block_size))]
    return _block_ci_pct(blocks)


def assess_run_independent(
    series: Sequence[dict[str, Any]],
    *,
    nx: float,
    lattice_speed: float,
    warmup_steps: int,
    total_steps: int,
) -> dict[str, Any]:
    ftt = flow_through_steps(nx, lattice_speed)
    post = [float(item["ct_cv"]) for item in series if int(item["step"]) > warmup_steps]
    n_post = len(post)
    window_fraction = n_post / total_steps if total_steps > 0 else math.nan
    warmup_ftt = warmup_steps / ftt
    ci_ftt = ci95_ftt_pct(post, ftt) if post else None
    ci_equal = ci95_equal_pct(post) if post else None
    drift = half_mean_drift_pct(post) if post else math.inf
    trend = trend_pct(post) if post else math.inf
    pre_warmup_ok = warmup_ftt >= 2.0
    pre_window_ok = window_fraction >= 0.20
    item2_ok = drift <= 2.0 and trend <= 1.0
    item3_ok = ci_ftt is not None and ci_ftt <= 1.0
    stationary = bool(
        post and pre_warmup_ok and pre_window_ok and item2_ok and item3_ok
        and math.isfinite(drift) and math.isfinite(trend)
    )
    return {
        "flow_through_steps": ftt,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_post_warmup_samples": n_post,
        "n_ftt_blocks": n_post // int(ftt),
        "half_mean_drift_pct": drift,
        "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci_ftt,
        "ci95_pct_equal_blocks": ci_equal,
        "post_warmup_mean": _mean(post) if post else None,
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "precondition_warmup_ge_2ftt": pre_warmup_ok,
        "precondition_window_ge_20pct": pre_window_ok,
        "item2_split_half_le_2pct": item2_ok,
        "item3_ci95_ftt_le_1pct": item3_ok,
    }


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"{label} must be an integer")
    if not math.isfinite(float(value)) or not float(value).is_integer():
        raise AuditError(f"{label} must be an integer")
    return int(value)


def _validate_series(series: Any, steps: int, run_id: str) -> list[dict[str, Any]]:
    if not isinstance(series, list) or len(series) != steps:
        raise AuditError(f"{run_id}: ct_time_series length must equal steps")
    out: list[dict[str, Any]] = []
    for expected, item in enumerate(series, start=1):
        if not isinstance(item, dict):
            raise AuditError(f"{run_id}: non-object series row")
        step = _as_int(item.get("step"), f"{run_id}.step")
        if step != expected:
            raise AuditError(f"{run_id}: nonconsecutive step")
        value = item.get("ct_cv")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise AuditError(f"{run_id}: non-finite ct_cv")
        out.append({"step": step, "ct_cv": float(value)})
    return out


def _safe_relative(path: str) -> bool:
    p = Path(path)
    return not p.is_absolute() and ".." not in p.parts and path == p.as_posix()


def _compare_fields(got: dict[str, Any], expected: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    maximum = 0.0
    for key in keys:
        if key not in expected:
            raise AuditError(f"missing comparison field {key}")
        difference = rel_diff(got.get(key), expected[key])
        maximum = max(maximum, difference)
        fields[key] = {"got": got.get(key), "expected": expected[key], "relative_difference": difference}
    return {"pass": maximum <= 1e-12, "max_relative_difference": maximum, "fields": fields}


def _reference_point(case: dict[str, Any], anchor: str) -> tuple[float, float]:
    anchors = {str(item["id"]): item for item in case["anchors"]}
    if anchor not in anchors:
        raise AuditError(f"unknown anchor {anchor}")
    speed_kn = float(anchors[anchor]["speed_kn"])
    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    candidates = [
        point for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if point.hull_type == "bare_hull" and point.configuration == 1
        and abs(point.speed_knots - speed_kn) <= 0.02
    ]
    if len(candidates) != 1:
        raise AuditError(f"anchor {anchor} does not match exactly one reference point")
    point = candidates[0]
    return float(point.speed_mps), float(point.resistance_n)


def _candidate_paths(repo: Path) -> list[Path]:
    directory = repo / "docs/suboff_accuracy"
    return sorted(path for path in directory.glob("X49_stationarity_aware*") if path.is_file())


def build_evidence(repo: Path = ROOT) -> dict[str, Any]:
    case = load_json_strict(repo / CASE_REL)
    refs = load_json_strict(repo / REFS_REL)
    published_results = load_json_strict(repo / PUBLISHED_RESULTS_REL)
    published_verdict = load_json_strict(repo / PUBLISHED_VERDICT_REL)
    x46 = load_json_strict(repo / X46_EVIDENCE_REL)
    results = load_json_strict(repo / RESULTS_REL)
    verdict = load_json_strict(repo / VERDICT_REL)
    x49_audit = load_json_strict(repo / AUDIT_REL)

    results_hash = verify_payload_hash(results, "results")
    verdict_hash = verify_payload_hash(verdict, "verdict")
    audit_hash_info = verify_x49_audit_hash(
        x49_audit, results_hash=results_hash, verdict_hash=verdict_hash
    )
    audit_hash = audit_hash_info["stored"]

    expected_candidates = {repo / rel for rel in CANDIDATE_RELS}
    actual_candidates = set(_candidate_paths(repo))
    if actual_candidates != expected_candidates:
        raise AuditError("unexpected or missing X49 candidate file")

    thresholds = case.get("predeclared_thresholds", {})
    for key, expected in EXPECTED_THRESHOLDS.items():
        value = thresholds.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != expected:
            raise AuditError(f"frozen threshold mismatch: {key}")

    declared: dict[str, tuple[str, str, str]] = {}
    for role, key in (("primary", "primary"), ("diagnostic", "diagnostics")):
        specs = case.get("runs", {}).get(key)
        if not isinstance(specs, list):
            raise AuditError(f"case.runs.{key} must be a list")
        for spec in specs:
            run_id = str(spec.get("id"))
            if run_id in declared:
                raise AuditError(f"duplicate run id {run_id}")
            declared[run_id] = (role, str(spec.get("anchor")), str(spec.get("grid")))
    if declared != EXPECTED_RUNS:
        raise AuditError("declared run set/role/anchor/grid does not match frozen benchmark")

    rows = results.get("solver_runs")
    if not isinstance(rows, list):
        raise AuditError("results.solver_runs must be a list")
    result_rows = {str(row.get("run_id")): row for row in rows if isinstance(row, dict)}
    if set(result_rows) != set(EXPECTED_RUNS) or len(result_rows) != len(rows):
        raise AuditError("candidate run set is not exact")

    published_rows = {str(row.get("run_id")): row for row in published_results.get("solver_runs", [])}
    x46_rows = x46.get("runs", {})
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    if rho <= 0 or wsa <= 0:
        raise AuditError("rho and WSA must be positive")

    numeric_rows: dict[str, Any] = {}
    maximum_numeric = 0.0
    maximum_stationarity = 0.0
    for run_id, (role, anchor, grid_id) in EXPECTED_RUNS.items():
        spec_grid = case["grids"][grid_id]
        shape = [int(spec_grid["nx"]), int(spec_grid["ny"]), int(spec_grid["nz"])]
        blob = load_json_strict(repo / SOLVER_DIR_REL / f"{run_id}.json")
        meta = blob.get("benchmark_meta", {})
        cfg = blob.get("configuration", {})
        if str(meta.get("run_id")) != run_id or str(meta.get("anchor")) != anchor or str(meta.get("grid")) != grid_id:
            raise AuditError(f"{run_id}: metadata identity mismatch")
        if list(meta.get("grid_shape", [])) != shape:
            raise AuditError(f"{run_id}: grid shape mismatch")
        steps = _as_int(meta.get("steps"), f"{run_id}.steps")
        series = _validate_series(blob.get("ct_time_series"), steps, run_id)
        declared_warmup = _as_int(meta.get("warmup_steps", 0), f"{run_id}.warmup_steps")
        window_start = _as_int(meta.get("window_start_steps", declared_warmup), f"{run_id}.window_start_steps")
        if not 0 <= window_start <= steps:
            raise AuditError(f"{run_id}: invalid warmup boundary")
        lattice_speed = float(cfg.get("lattice_speed", 0.0))
        stationarity = assess_run_independent(
            series, nx=float(shape[0]), lattice_speed=lattice_speed,
            warmup_steps=window_start, total_steps=steps,
        )
        row = result_rows[run_id]
        if row.get("role") != role or row.get("anchor") != anchor or row.get("grid") != grid_id:
            raise AuditError(f"{run_id}: candidate role/anchor/grid mismatch")
        stationarity_check = _compare_fields(row.get("stationarity", {}), stationarity, STATIONARITY_KEYS)
        x46_check = _compare_fields(x46_rows.get(run_id, {}), stationarity, STATIONARITY_KEYS)
        if not stationarity_check["pass"] or not x46_check["pass"]:
            raise AuditError(f"{run_id}: independent stationarity mismatch")

        speed, resistance = _reference_point(case, anchor)
        meta_speed = float(meta["anchor_speed_mps"])
        meta_resistance = float(meta["anchor_RT_N"])
        if rel_diff(meta_speed, speed) > 1e-12 or rel_diff(meta_resistance, resistance) > 1e-12:
            raise AuditError(f"{run_id}: raw reference metadata mismatch")
        ct_ref = resistance / (0.5 * rho * speed**2 * wsa)
        ct_sim = float(stationarity["post_warmup_mean"])
        err_pct = 100.0 * (ct_sim - ct_ref) / ct_ref
        ct_row = row.get("C_T", {})
        ct_check = _compare_fields(
            ct_row,
            {
                "post_warmup_mean": ct_sim,
                "reference": ct_ref,
                "err_pct_M1": err_pct,
                "numerical_pass_5pct": abs(err_pct) <= float(thresholds["M1_pass_pct"]),
                "within_15pct_hard_gate": abs(err_pct) <= float(thresholds["M1_hard_gate_pct"]),
                "strict_3pct": abs(err_pct) < float(thresholds["M1_strict_band_pct"]),
            },
            ("post_warmup_mean", "reference", "err_pct_M1", "numerical_pass_5pct", "within_15pct_hard_gate", "strict_3pct"),
        )
        published_ct = float(published_rows[run_id]["Ct_sim_primary"])
        if rel_diff(ct_sim, published_ct) > 1e-12:
            raise AuditError(f"{run_id}: published C_T mismatch")
        if not ct_check["pass"]:
            raise AuditError(f"{run_id}: independent C_T mismatch")
        maximum_numeric = max(maximum_numeric, ct_check["max_relative_difference"])
        maximum_stationarity = max(maximum_stationarity, stationarity_check["max_relative_difference"], x46_check["max_relative_difference"])
        numeric_rows[run_id] = {
            "role": role,
            "C_T": ct_sim,
            "C_T_ref": ct_ref,
            "err_pct_M1": err_pct,
            "stationarity": stationarity,
            "max_C_T_relative_difference": ct_check["max_relative_difference"],
            "max_stationarity_relative_difference": max(stationarity_check["max_relative_difference"], x46_check["max_relative_difference"]),
        }

    primary = [run_id for run_id, value in EXPECTED_RUNS.items() if value[0] == "primary"]
    diagnostics = [run_id for run_id, value in EXPECTED_RUNS.items() if value[0] == "diagnostic"]
    n_primary_stationary = sum(bool(numeric_rows[r]["stationarity"]["stationary"]) for r in primary)
    n_numerical_pass = sum(bool(abs(numeric_rows[r]["err_pct_M1"]) <= float(thresholds["M1_pass_pct"])) for r in primary)
    criteria = published_verdict.get("criteria", {})
    g1_pass = criteria.get("G1_geometry", {}).get("pass")
    g2_pass = criteria.get("G2_reference_spread", {}).get("pass")
    if not isinstance(g1_pass, bool) or not isinstance(g2_pass, bool):
        raise AuditError("inherited G1/G2 gates must be JSON booleans")
    s1_pass = bool(primary) and n_primary_stationary == len(primary)
    overall_without_s1 = bool(primary and n_numerical_pass >= 2 and g1_pass and g2_pass)
    overall_with_s1 = overall_without_s1 and s1_pass
    if verdict.get("overall") != ("PASS" if overall_with_s1 else "FAIL"):
        raise AuditError("independent overall verdict mismatch")
    if verdict.get("overall_without_S1") != ("PASS" if overall_without_s1 else "FAIL"):
        raise AuditError("independent overall_without_S1 mismatch")
    expected_s1_not_stationary = [r for r in primary if not numeric_rows[r]["stationarity"]["stationary"]]
    actual_s1_not_stationary = verdict.get("criteria", {}).get("S1_protocol_stationarity", {}).get("not_stationary_runs")
    if actual_s1_not_stationary != expected_s1_not_stationary:
        raise AuditError("S1 not-stationary scope mismatch")

    source_hashes: dict[str, str] = {}
    for rel in SOURCE_RELS:
        path = repo / rel
        if not path.is_file():
            raise AuditError(f"missing bound source: {rel}")
        source_hashes[rel] = file_hash(path)
    for run_id in EXPECTED_RUNS:
        rel = f"{SOLVER_DIR_REL}/{run_id}.json"
        source_hashes[rel] = file_hash(repo / rel)
    candidate_hashes = {rel: file_hash(repo / rel) for rel in CANDIDATE_RELS}

    x49_source_paths = set(x49_audit.get("source_files", {}))
    for rel, expected_hash in x49_audit.get("source_files", {}).items():
        if not _safe_relative(rel) or not (repo / rel).is_file():
            raise AuditError(f"unsafe or missing X49 source path: {rel}")
        if file_hash(repo / rel) != expected_hash:
            raise AuditError(f"X49 source hash mismatch: {rel}")
    omitted_tool_sources = sorted(set((X49_TOOL_REL, X46_TOOL_REL, X06_TOOL_REL, REFERENCE_REL)) - x49_source_paths)

    blocking = str(verdict.get("honest_flags", {}).get("blocking_issue", ""))
    diagnostic_in_blocking = [r for r in diagnostics if r in blocking]
    strict_per_anchor = verdict.get("explicit_answers", {}).get("is_error_below_3pct", {}).get("per_anchor", {})
    diagnostic_in_strict_scope = [r for r in diagnostics if r in strict_per_anchor]
    findings = [
        {
            "id": "F00_audit_hash_convention",
            "severity": "medium",
            "evidence": audit_hash_info,
            "claim": "X49 audit payload_sha256 hashes a pre-overwrite body containing a nested payload_sha256 object; standard final-body verification fails.",
        },
        {
            "id": "F01_provenance_gap",
            "severity": "high",
            "evidence": {"omitted_tool_sources": omitted_tool_sources},
            "claim": "X49 source_files omits the updater, stationarity implementation, and reference transcription source hashes.",
        },
        {
            "id": "F02_blocking_scope",
            "severity": "medium",
            "evidence": {"diagnostic_in_blocking": diagnostic_in_blocking, "primary_not_stationary": expected_s1_not_stationary},
            "claim": "The blocking message includes diagnostic runs although S1 is defined over primary anchors only.",
        },
        {
            "id": "F03_strict_scope",
            "severity": "low",
            "evidence": {"diagnostic_in_strict_scope": diagnostic_in_strict_scope},
            "claim": "The strict-3pct per_anchor object includes a diagnostic run without a separate primary/all-runs scope label.",
        },
    ]
    return {
        "schema": "suboff-accuracy/x106/x49-numerical-provenance-audit/v1",
        "integrity_pass": True,
        "numeric_reproduction": {
            "n_runs": len(numeric_rows),
            "max_C_T_relative_difference": maximum_numeric,
            "max_stationarity_relative_difference": maximum_stationarity,
            "tolerance": 1e-12,
            "pass": maximum_numeric <= 1e-12 and maximum_stationarity <= 1e-12,
        },
        "independent_decision": {
            "n_primary": len(primary),
            "n_primary_stationary": n_primary_stationary,
            "n_numerical_M1_pass": n_numerical_pass,
            "S1_pass": s1_pass,
            "overall_without_S1": "PASS" if overall_without_s1 else "FAIL",
            "overall_with_S1": "PASS" if overall_with_s1 else "FAIL",
            "primary_not_stationary": expected_s1_not_stationary,
            "diagnostic_not_stationary": [r for r in diagnostics if not numeric_rows[r]["stationarity"]["stationary"]],
        },
        "runs": numeric_rows,
        "source_hashes": source_hashes,
        "candidate_hashes": candidate_hashes,
        "x49_candidate_payload_hashes": {"results": results_hash, "verdict": verdict_hash, "audit": audit_hash},
        "findings": findings,
        "limitations": [
            "No solver step is run; this audit recomputes archived artifact semantics only.",
            "Reference values are bound to the repository transcription, not independently re-read from the literature.",
            "The independent implementation shares the frozen protocol definitions and t-quantile constants.",
            "Hash equality detects changes relative to the recorded evidence but cannot detect a coordinated rewrite of both data and evidence.",
        ],
    }


def _copy_repo(source: Path, destination: Path) -> None:
    for rel in SOURCE_RELS + CANDIDATE_RELS:
        src = source / rel
        dst = destination / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for run_id in EXPECTED_RUNS:
        rel = f"{SOLVER_DIR_REL}/{run_id}.json"
        src = source / rel
        dst = destination / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _rewrite_json(path: Path, mutator: Callable[[dict[str, Any]], None]) -> None:
    payload = load_json_strict(path)
    mutator(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _refresh_payload_hash(payload: dict[str, Any]) -> None:
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    payload["payload_sha256"] = payload_hash(body)


def _append_text(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def _run_x49_check(repo: Path) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + str(repo)
    try:
        proc = subprocess.run(
            [sys.executable, str(repo / X49_TOOL_REL), "--check"],
            cwd=repo, env=env, text=True, capture_output=True, timeout=30,
        )
        return proc.returncode, (proc.stdout + proc.stderr)[-1200:]
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def _coordinated_ct_rewrite(repo: Path) -> None:
    # Change one post-warmup sample, then regenerate every derived artifact so the
    # real X49 check sees a self-consistent but source-changed bundle.
    raw_path = repo / SOLVER_DIR_REL / "S0-A1.json"
    raw = load_json_strict(raw_path)
    raw["ct_time_series"][700]["ct_cv"] += 1e-5
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = raw["benchmark_meta"]
    steps = int(meta["steps"])
    warmup = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
    values = [float(row["ct_cv"]) for row in raw["ct_time_series"] if int(row["step"]) > warmup]
    new_ct = math.fsum(values) / len(values)
    published_path = repo / PUBLISHED_RESULTS_REL
    published = load_json_strict(published_path)
    for row in published["solver_runs"]:
        if row["run_id"] == "S0-A1":
            row["Ct_sim_primary"] = new_ct
            row["err_pct_M1"] = 100.0 * (new_ct - float(row["CT_ref_S0"])) / float(row["CT_ref_S0"])
    published_path.write_text(json.dumps(published, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + str(repo)
    for tool in (X46_TOOL_REL, X49_TOOL_REL):
        proc = subprocess.run([sys.executable, str(repo / tool)], cwd=repo, env=env, text=True, capture_output=True, timeout=30)
        if proc.returncode != 0:
            raise AuditError(f"coordinated rewrite regeneration failed: {tool}: {(proc.stdout + proc.stderr)[-800:]}")


def apply_mutation(repo: Path, mutation_id: str) -> None:
    if mutation_id == "M01_x49_comment":
        _append_text(repo / X49_TOOL_REL, "\n# X106 mutation: comment-only source change.\n")
    elif mutation_id == "M02_x49_unused_constant":
        path = repo / X49_TOOL_REL
        text = path.read_text(encoding="utf-8")
        marker = "REPO = Path(__file__).resolve().parents[2]"
        path.write_text(text.replace(marker, "X106_MUTATION_UNUSED = 1\n" + marker, 1), encoding="utf-8")
    elif mutation_id == "M03_x46_comment":
        _append_text(repo / X46_TOOL_REL, "\n# X106 mutation: comment-only source change.\n")
    elif mutation_id == "M04_reference_comment":
        _append_text(repo / REFERENCE_REL, "\n# X106 mutation: comment-only source change.\n")
    elif mutation_id == "M05_reference_unused_aff8":
        path = repo / REFERENCE_REL
        text = path.read_text(encoding="utf-8")
        old = 'SuboffTowTankResistancePoint("full", 8, 5.93, 102.3)'
        new = 'SuboffTowTankResistancePoint("full", 8, 5.93, 102.4)'
        if old not in text:
            raise AuditError("AFF-8 mutation target not found")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
    elif mutation_id == "M06_extra_candidate":
        (repo / "docs/suboff_accuracy/X49_stationarity_aware_extra.json").write_text("{}\n", encoding="utf-8")
    elif mutation_id == "M07_results_ct_tamper":
        path = repo / RESULTS_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["solver_runs"][0]["C_T"]["post_warmup_mean"] += 1e-6
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M08_verdict_overall_tamper":
        path = repo / VERDICT_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["overall"] = "PASS" if blob["overall"] == "FAIL" else "FAIL"
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M09_audit_source_hash_tamper":
        path = repo / AUDIT_REL
        def mutate(blob: dict[str, Any]) -> None:
            key = sorted(blob["source_files"])[0]
            blob["source_files"][key] = "0" * 64
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M10_stationarity_tamper":
        path = repo / RESULTS_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["solver_runs"][0]["stationarity"]["ci95_pct_ftt_blocks"] = 0.0
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M11_role_tamper":
        path = repo / RESULTS_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["solver_runs"][0]["role"] = "diagnostic"
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M12_raw_series_tamper":
        path = repo / SOLVER_DIR_REL / "S0-A1.json"
        def mutate(blob: dict[str, Any]) -> None:
            blob["ct_time_series"][700]["ct_cv"] += 1e-4
        _rewrite_json(path, mutate)
    elif mutation_id == "M13_case_threshold_tamper":
        path = repo / CASE_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["predeclared_thresholds"]["M1_pass_pct"] = 6.0
        _rewrite_json(path, mutate)
    elif mutation_id == "M14_duplicate_case_key":
        path = repo / CASE_REL
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"case_id":', '"case_id": "LBM-SUBOFF-BENCH", "case_id":', 1), encoding="utf-8")
    elif mutation_id == "M15_nonfinite_candidate":
        path = repo / RESULTS_REL
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"post_warmup_mean":', '"post_warmup_mean": NaN, "ignored_post_warmup_mean":', 1), encoding="utf-8")
    elif mutation_id == "M16_missing_solver_file":
        (repo / SOLVER_DIR_REL / "S0-A5.json").unlink()
    elif mutation_id == "M17_coordinated_ct_rewrite":
        _coordinated_ct_rewrite(repo)
    elif mutation_id == "M18_unsafe_source_path":
        path = repo / AUDIT_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["source_files"]["../escape"] = "0" * 64
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M19_diagnostic_scope_tamper":
        path = repo / VERDICT_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob["criteria"]["S1_protocol_stationarity"]["not_stationary_runs"].append("S0-A1-G0")
            _refresh_payload_hash(blob)
        _rewrite_json(path, mutate)
    elif mutation_id == "M20_payload_hash_omitted":
        path = repo / RESULTS_REL
        def mutate(blob: dict[str, Any]) -> None:
            blob.pop("payload_sha256", None)
        _rewrite_json(path, mutate)
    else:
        raise AuditError(f"unknown mutation {mutation_id}")


def build_mutation_audit(repo: Path = ROOT, baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    baseline = baseline or build_evidence(repo)
    baseline_canonical = canonical(baseline)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x106_audit_") as tmp:
        root = Path(tmp)
        for mutation_id in MUTATION_IDS:
            tree = root / mutation_id
            tree.mkdir(parents=True)
            _copy_repo(repo, tree)
            apply_mutation(tree, mutation_id)
            x49_rc, x49_output = _run_x49_check(tree)
            try:
                fresh = build_evidence(tree)
                x106_reject = canonical(fresh) != baseline_canonical
                reason = "evidence_differs_from_baseline" if x106_reject else "none"
            except (AuditError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                x106_reject = True
                reason = f"{type(exc).__name__}: {exc}"
            rows.append({
                "mutation_id": mutation_id,
                "predicted_x49_silent_accept": mutation_id in PREDICTED_X49_SILENT,
                "x49_check_rc": x49_rc,
                "x49_silent_accept": x49_rc == 0,
                "x106_reject": x106_reject,
                "x106_reason": reason,
            })
    n_silent = sum(row["x49_silent_accept"] for row in rows)
    n_reject = sum(row["x106_reject"] for row in rows)
    predictions_match = all(row["x49_silent_accept"] == row["predicted_x49_silent_accept"] for row in rows)
    return {
        "schema": "suboff-accuracy/x106/mutation-audit/v1",
        "n_mutations": len(rows),
        "n_x49_silent_accept": n_silent,
        "n_x106_reject": n_reject,
        "predictions_match": predictions_match,
        "pass": n_reject == len(rows) and n_silent >= 4,
        "rows": rows,
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    numeric = evidence["numeric_reproduction"]
    decision = evidence["independent_decision"]
    mutation = evidence["mutation_audit"]
    lines = [
        "# X106 — independent X49 numerical and provenance audit",
        "",
        "## 1. Case and contract",
        "",
        "The frozen LBM-SUBOFF-BENCH candidate contains three primary bare-hull anchors and one coarse-grid diagnostic. The audit recomputes post-warmup total C_T and the three protocol stationarity items from the four raw `ct_time_series` artifacts. G1/G2 remain inherited gates; no solver step is run.",
        "",
        "## 2. Method",
        "",
        "An independent implementation uses strict JSON parsing, `math.fsum` aggregation, direct split-half/trend/block-CI formulas, payload-hash verification, exact run-role binding, and source hashes for the updater, stationarity implementation, reference transcription, raw artifacts, and candidate files. A 20-case mutation matrix invokes the real X49 check mode and compares the mutated tree with the sealed baseline evidence.",
        "",
        "## 3. Results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| runs independently recomputed | {numeric['n_runs']} |",
        f"| max C_T relative difference | {numeric['max_C_T_relative_difference']:.3e} |",
        f"| max stationarity relative difference | {numeric['max_stationarity_relative_difference']:.3e} |",
        f"| primary stationary | {decision['n_primary_stationary']}/{decision['n_primary']} |",
        f"| numerical M1 passes | {decision['n_numerical_M1_pass']}/{decision['n_primary']} |",
        f"| overall with S1 | {decision['overall_with_S1']} |",
        f"| X49 silent accepts | {mutation['n_x49_silent_accept']}/{mutation['n_mutations']} |",
        f"| X106 rejections | {mutation['n_x106_reject']}/{mutation['n_mutations']} |",
        "",
        "### Per-run independent values",
        "",
        "| run | role | C_T | reference | error (%) | stationary | half drift (%) | trend (%) | CI95 FTT (%) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for run_id, row in evidence["runs"].items():
        st = row["stationarity"]
        ci = st["ci95_pct_ftt_blocks"]
        lines.append(
            f"| {run_id} | {row['role']} | {row['C_T']:.12g} | {row['C_T_ref']:.12g} | "
            f"{row['err_pct_M1']:.6f} | {st['stationary']} | {st['half_mean_drift_pct']:.6f} | "
            f"{st['trend_pct']:.6f} | {'null' if ci is None else f'{ci:.6f}'} |"
        )
    lines.extend(["", "## 4. Findings", ""])
    for finding in evidence["findings"]:
        lines.append(f"- **{finding['severity']} — {finding['id']}**: {finding['claim']} Evidence: `{canonical(finding['evidence'])}`.")
    lines.extend([
        "",
        "## 5. Mutation evidence",
        "",
        "| mutation | predicted X49 silent | X49 rc | X49 silent | X106 reject |",
        "|---|---|---:|---:|---:|",
    ])
    for row in mutation["rows"]:
        lines.append(f"| {row['mutation_id']} | {row['predicted_x49_silent_accept']} | {row['x49_check_rc']} | {row['x49_silent_accept']} | {row['x106_reject']} |")
    lines.extend([
        "",
        "## 6. Error decision and limitations",
        "",
        f"The independent numeric reproduction gate is **{'PASS' if numeric['pass'] else 'FAIL'}** at relative tolerance {numeric['tolerance']:.0e}. The physical M1 gate remains **{decision['overall_with_S1']}** because no primary run is stationary; no claim of <3% physical error is made.",
        "",
        "The audit does not run a solver, re-read the literature, or prove external validity. It proves scoped artifact reproducibility and detects the predeclared mutations. Independent review remains required.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python tools/suboff_accuracy/x106_x49_numerical_provenance_audit.py --write",
        "python tools/suboff_accuracy/x106_x49_numerical_provenance_audit.py --check",
        "PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x106_test_x49_numerical_provenance_audit.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def build_full_evidence(repo: Path = ROOT) -> dict[str, Any]:
    evidence = build_evidence(repo)
    evidence["mutation_audit"] = build_mutation_audit(repo, evidence)
    evidence["payload_sha256"] = payload_hash(evidence)
    return evidence


def write_evidence(repo: Path = ROOT) -> dict[str, Any]:
    evidence = build_full_evidence(repo)
    out_json = repo / EVIDENCE_REL
    out_md = repo / MARKDOWN_OUT_REL
    out_json.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="rebuild and compare saved evidence")
    args = parser.parse_args(argv)
    try:
        fresh = build_full_evidence(ROOT)
        if args.write:
            (ROOT / EVIDENCE_REL).write_text(json.dumps(fresh, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (ROOT / MARKDOWN_OUT_REL).write_text(render_markdown(fresh), encoding="utf-8")
        else:
            saved = load_json_strict(ROOT / EVIDENCE_REL)
            if canonical(saved) != canonical(fresh):
                raise AuditError("saved X106 evidence does not reproduce")
            saved_md = (ROOT / MARKDOWN_OUT_REL).read_text(encoding="utf-8")
            if saved_md != render_markdown(fresh):
                raise AuditError("saved X106 Markdown does not reproduce")
    except (AuditError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"X106 audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    numeric = fresh["numeric_reproduction"]
    mutation = fresh["mutation_audit"]
    print(json.dumps({
        "mode": "write" if args.write else "check",
        "integrity_pass": fresh["integrity_pass"],
        "numeric_pass": numeric["pass"],
        "max_C_T_relative_difference": numeric["max_C_T_relative_difference"],
        "max_stationarity_relative_difference": numeric["max_stationarity_relative_difference"],
        "overall_with_S1": fresh["independent_decision"]["overall_with_S1"],
        "n_mutations": mutation["n_mutations"],
        "n_x49_silent_accept": mutation["n_x49_silent_accept"],
        "n_x106_reject": mutation["n_x106_reject"],
        "mutation_pass": mutation["pass"],
        "evidence_sha256": fresh["payload_sha256"],
    }, ensure_ascii=False))
    return 0 if numeric["pass"] and mutation["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
