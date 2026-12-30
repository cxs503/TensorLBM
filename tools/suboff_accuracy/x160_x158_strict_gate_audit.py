"""Adversarial audit of the X158 strict artifact and evidence gate.

The audit mutates one evidence-contract field at a time on the archived S0-A5
artifact.  It independently checks warmup metadata, anchor/reference binding,
strict numeric types, and source-commit provenance.  It does not run a solver
and does not claim physical C_T acceptance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x158_x156_repair_audit as x158  # noqa: E402

SCHEMA = "suboff-accuracy/x160-x158-strict-gate-audit/v1"
ARTIFACT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json")
RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
TARGET_REL = Path("tools/suboff_accuracy/x158_x156_repair_audit.py")
PREREG_REL = Path("docs/suboff_accuracy/X160_prereg.json")
EVIDENCE_REL = Path("docs/suboff_accuracy/X160_x158_strict_gate_audit.json")
MARKDOWN_REL = Path("docs/suboff_accuracy/X160_x158_strict_gate_audit.md")
REL_TOL = 1.0e-12
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SERIES_KEYS = ("ct_cv", "ct_fric", "ct_wall_total")
INT_STATIONARITY_FIELDS = {
    "sample_count",
    "block_size",
    "block_count",
    "autocorrelation_zero_crossing_lag",
}
BOOL_STATIONARITY_FIELDS = {"finite", "sufficiently_sampled"}
NULLABLE_STATIONARITY_FIELDS = {
    "autocorrelation_zero_crossing_lag",
    "dominant_period_steps",
}

ARTIFACT_MUTATIONS = (
    "window_start_negative",
    "window_start_bool",
    "window_start_float",
    "window_start_after_last",
    "missing_window_start",
    "warmup_window_conflict",
    "missing_meta_total_steps",
    "missing_meta_n_series_samples",
    "wrong_re_anchor",
    "wrong_config_reynolds",
    "effective_sample_count_float_to_int",
    "results_anchor_mismatch",
)
EVIDENCE_MUTATIONS = ("no_git_source_commit",)
LEGAL_CONTROLS = (
    "normalized_reference_qualified_control",
    "harmless_top_level_metadata",
    "harmless_series_row_metadata",
    "harmless_configuration_metadata",
)


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_object,
    )


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be a strict integer")
    return value


def _close(left: Any, right: Any, rel_tol: float = REL_TOL) -> bool:
    try:
        a = _number(left, "left")
        b = _number(right, "right")
    except (ValueError, OverflowError):
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0)


def strict_equal(left: Any, right: Any) -> bool:
    """JSON equality without Python bool/int or int/float coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) and not math.isfinite(left):
        return False
    return left == right


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit(root: Path, rel: Path) -> str | None:
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", rel.as_posix()],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout.strip() or None


def _case_identity(case: dict[str, Any]) -> dict[str, Any]:
    hull = case.get("hull_configuration")
    runs = case.get("runs")
    if not isinstance(hull, dict) or not isinstance(runs, dict):
        raise ValueError("case.json hull_configuration and runs must be objects")
    entries: list[dict[str, Any]] = []
    for group in ("primary", "diagnostics"):
        values = runs.get(group)
        if not isinstance(values, list):
            raise ValueError(f"case.json runs.{group} must be a list")
        entries.extend(value for value in values if isinstance(value, dict))
    matches = [row for row in entries if row.get("id") == "S0-A5"]
    if len(matches) != 1:
        raise ValueError("case.json must contain exactly one S0-A5 run")
    anchors = case.get("anchors")
    if not isinstance(anchors, list):
        raise ValueError("case.json anchors must be a list")
    anchor_matches = [row for row in anchors if isinstance(row, dict) and row.get("id") == "A5"]
    if len(anchor_matches) != 1:
        raise ValueError("case.json must contain exactly one A5 anchor")
    return {
        "run_id": "S0-A5",
        "anchor": matches[0].get("anchor"),
        "anchor_speed_kn": anchor_matches[0].get("speed_kn"),
        "hull_type": hull.get("solver_hull_type"),
        "hull_configuration": hull.get("code"),
        "mesh_source": hull.get("solver_mesh_source"),
    }


def _results_row(results: dict[str, Any]) -> dict[str, Any]:
    rows = results.get("solver_runs")
    if not isinstance(rows, list):
        raise ValueError("results.json solver_runs must be a list")
    matches = [row for row in rows if isinstance(row, dict) and row.get("run_id") == "S0-A5"]
    if len(matches) != 1:
        raise ValueError("results.json must contain exactly one S0-A5 row")
    return matches[0]


def _validate_series(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    series = artifact.get("ct_time_series")
    if not isinstance(series, list) or not series:
        raise ValueError("ct_time_series must be a non-empty list")
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(series):
        if not isinstance(raw, dict):
            raise ValueError(f"series row {index} must be an object")
        step = _strict_int(raw.get("step"), f"series row {index} step")
        if step != index + 1:
            raise ValueError(
                f"series steps must be contiguous from 1: row {index} has {step}, expected {index + 1}"
            )
        row = {"step": step}
        for key in SERIES_KEYS:
            row[key] = _number(raw.get(key), f"series row {index} {key}")
        rows.append(row)
    return rows


def _expected_stationarity(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from tensorlbm.force_convergence import assess_force_stationarity

    return assess_force_stationarity(
        [row["ct_cv"] for row in rows],
        block_size=max(1, len(rows) // 8),
    ).to_dict()


def _validate_stationarity(
    actual: Any, expected: dict[str, Any], errors: list[str]
) -> None:
    if not isinstance(actual, dict):
        errors.append("result.drag_stationarity must be an object")
        return
    if set(actual) != set(expected):
        errors.append("result.drag_stationarity fields do not match the recomputed schema")
        return
    for key, wanted in expected.items():
        value = actual[key]
        if key in BOOL_STATIONARITY_FIELDS:
            if type(value) is not bool or value is not wanted:
                errors.append(f"result.drag_stationarity.{key} must be the recomputed boolean")
        elif key in INT_STATIONARITY_FIELDS:
            if wanted is None:
                if value is not None:
                    errors.append(f"result.drag_stationarity.{key} must be null")
            elif type(value) is not int or value != wanted:
                errors.append(f"result.drag_stationarity.{key} must be the recomputed integer")
        elif key == "block_means":
            if not isinstance(value, list) or len(value) != len(wanted):
                errors.append(f"result.drag_stationarity.{key} must be the recomputed list")
            elif any(not _close(a, b) for a, b in zip(value, wanted)):
                errors.append(f"result.drag_stationarity.{key} must contain recomputed values")
        elif wanted is None:
            if value is not None:
                errors.append(f"result.drag_stationarity.{key} must be null")
        elif type(wanted) is float:
            if type(value) is not float or not _close(value, wanted):
                errors.append(f"result.drag_stationarity.{key} must be the recomputed float")
        elif not _close(value, wanted):
            errors.append(f"result.drag_stationarity.{key} must be the recomputed value")


def protocol_eligibility(artifact: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    """Return protocol diagnostics without asserting physical acceptance."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    rows = _validate_series(artifact)
    meta = artifact.get("benchmark_meta", {})
    config = artifact.get("configuration", {})
    final_step = rows[-1]["step"]
    window_start = meta.get("window_start_steps")
    warmup = meta.get("warmup_steps")
    if type(window_start) is not int or type(warmup) is not int:
        return {"eligible": False, "reason": "invalid_warmup_metadata"}
    effective_warmup = max(window_start, warmup)
    post = rows[effective_warmup:]
    stationarity = _expected_stationarity(post) if post else {}
    case = load_json_strict(root / CASE_REL)
    identity = _case_identity(case)
    results = load_json_strict(root / RESULTS_REL)
    result_row = _results_row(results)
    conventions = results.get("conventions", {})
    grid_shape = meta.get("grid_shape")
    if not isinstance(grid_shape, list) or not grid_shape or any(type(v) is not int or v <= 0 for v in grid_shape):
        return {"eligible": False, "reason": "invalid_grid_shape"}
    domain_lu = float(max(grid_shape))
    lattice_speed = _number(config.get("lattice_speed"), "configuration.lattice_speed")
    flow_through_steps = domain_lu / lattice_speed if lattice_speed > 0 else math.inf
    warmup_ftt = effective_warmup / flow_through_steps
    window_fraction = len(post) / len(rows)
    n_ftt_blocks = int(len(post) // flow_through_steps) if math.isfinite(flow_through_steps) else 0
    drift = stationarity.get("half_mean_drift_pct")
    trend = stationarity.get("linear_trend_pct")
    ci95 = stationarity.get("confidence95_half_width_pct")
    eligible = bool(
        identity["anchor"] == result_row.get("anchor")
        and warmup_ftt >= 2.0
        and window_fraction >= 0.2
        and n_ftt_blocks >= 8
        and drift is not None and drift <= 2.0
        and trend is not None and trend <= 1.0
        and ci95 is not None and ci95 <= 1.0
        and final_step / flow_through_steps >= 5.0
    )
    return {
        "eligible": eligible,
        "reason": "protocol_preconditions_and_stationarity" if eligible else "protocol_preconditions_or_stationarity_failed",
        "flow_through_steps": flow_through_steps,
        "effective_warmup_steps": effective_warmup,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_ftt_blocks": n_ftt_blocks,
        "half_mean_drift_pct": drift,
        "linear_trend_pct": trend,
        "confidence95_half_width_pct": ci95,
        "total_flow_through": final_step / flow_through_steps,
        "ct_normalization": "C_T = R_T / (0.5 rho V^2 S_wetted); total force only",
    }


def strict_validate_artifact(
    artifact: dict[str, Any], repo_root: Path | None = None
) -> list[str]:
    """Fail-closed X160 reference gate for the S0-A5 merged artifact."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    errors: list[str] = []
    if not isinstance(artifact, dict):
        return ["artifact must be an object"]
    result = artifact.get("result")
    meta = artifact.get("benchmark_meta")
    config = artifact.get("configuration")
    if not isinstance(result, dict):
        return ["result must be an object"]
    if not isinstance(meta, dict):
        errors.append("benchmark_meta must be an object")
    if not isinstance(config, dict):
        errors.append("configuration must be an object")
    if errors:
        return errors
    if artifact.get("schema") != "tensorlbm.suboff-wallmodel-les/v1":
        errors.append("artifact.schema is not the registered S0-A5 schema")
    try:
        case = load_json_strict(root / CASE_REL)
        identity = _case_identity(case)
        results = load_json_strict(root / RESULTS_REL)
        result_row = _results_row(results)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return errors + [f"reference inputs are invalid: {exc}"]
    if identity != {
        "run_id": "S0-A5",
        "anchor": "A5",
        "anchor_speed_kn": 16.0,
        "hull_type": "BARE_HULL",
        "hull_configuration": "S0",
        "mesh_source": "suboff",
    }:
        errors.append("case.json identity is not the registered bare-hull A5 case")
    if result_row.get("anchor") != identity["anchor"]:
        errors.append("results.json S0-A5 anchor does not match case.json A5")
    if result_row.get("role") != "primary":
        errors.append("results.json S0-A5 role must be primary")
    if result_row.get("source_file") != ARTIFACT_REL.as_posix():
        errors.append("results.json S0-A5 source_file does not match the artifact path")
    reference_source = result_row.get("CT_ref_S0_source")
    if not isinstance(reference_source, str) or not reference_source.startswith(
        "src/tensorlbm/suboff_reference_data.py::"
    ) or "Table 14" not in reference_source:
        errors.append("results.json CT_ref_S0_source is not the qualified Table 14 source")
    try:
        reference = _number(result_row.get("CT_ref_S0"), "results.json CT_ref_S0")
        if reference <= 0.0:
            raise ValueError("results.json CT_ref_S0 must be positive")
        rows = _validate_series(artifact)
    except (ValueError, OverflowError) as exc:
        return errors + [str(exc)]
    final_step = rows[-1]["step"]
    for key, wanted in (
        ("run_id", identity["run_id"]),
        ("anchor", identity["anchor"]),
        ("hull_type", identity["hull_type"]),
        ("hull_configuration", identity["hull_configuration"]),
        ("mesh_source", identity["mesh_source"]),
    ):
        if meta.get(key) != wanted:
            errors.append(f"benchmark_meta.{key} does not match case.json")
    for key, wanted in (
        ("hull_type", identity["hull_type"]),
        ("mesh_source", identity["mesh_source"]),
    ):
        if config.get(key) != wanted:
            errors.append(f"configuration.{key} does not match case.json")
    for key, wanted in (
        ("n_series_samples", len(rows)),
        ("steps", final_step),
        ("total_steps", final_step),
    ):
        if type(meta.get(key)) is not int or meta.get(key) != wanted:
            errors.append(f"benchmark_meta.{key} is required and must match the merged series")
    if type(config.get("steps")) is not int or config.get("steps") != final_step:
        errors.append("configuration.steps is required and must match the merged series")
    window_start = meta.get("window_start_steps")
    warmup = meta.get("warmup_steps")
    config_warmup = config.get("warmup_steps")
    if type(window_start) is not int or not (0 <= window_start <= final_step):
        errors.append("benchmark_meta.window_start_steps must be an integer within the series")
    if type(warmup) is not int or warmup < 0:
        errors.append("benchmark_meta.warmup_steps must be a non-negative integer")
    if type(config_warmup) is not int or config_warmup < 0:
        errors.append("configuration.warmup_steps must be a non-negative integer")
    if type(window_start) is int and type(warmup) is int and window_start != warmup:
        errors.append("benchmark_meta.warmup_steps conflicts with window_start_steps")
    if type(config_warmup) is int and type(warmup) is int and config_warmup != warmup:
        errors.append("configuration.warmup_steps conflicts with benchmark_meta.warmup_steps")
    conventions = results.get("conventions")
    if not isinstance(conventions, dict):
        errors.append("results.json conventions must be an object")
        conventions = {}
    for meta_key, result_key in (
        ("re_anchor", "Re_anchor"),
        ("anchor_speed_kn", "speed_kn"),
        ("anchor_speed_mps", "V_ms"),
        ("anchor_RT_N", "RT_ref_N"),
        ("resolved_reynolds", "Re_resolved"),
    ):
        if not _close(meta.get(meta_key), result_row.get(result_key)):
            errors.append(f"benchmark_meta.{meta_key} does not match the qualified results row")
    for meta_key, convention_key in (
        ("L_max_m", "L_max_m"),
        ("nu_m2_s", "nu_m2_s"),
        ("rho_kg_m3", "rho_kg_m3"),
        ("wsa_m2", "WSA_m2"),
    ):
        if not _close(meta.get(meta_key), conventions.get(convention_key)):
            errors.append(f"benchmark_meta.{meta_key} does not match results.json conventions")
    if not _close(config.get("reynolds"), result_row.get("Re_anchor")):
        errors.append("configuration.reynolds does not match the qualified anchor Reynolds number")
    if not _close(config.get("resolved_reynolds"), result_row.get("Re_resolved")):
        errors.append("configuration.resolved_reynolds does not match the qualified results row")
    if meta.get("grid") != result_row.get("grid") or meta.get("grid_shape") != result_row.get("grid_shape"):
        errors.append("benchmark_meta grid identity does not match the qualified results row")
    means = {key: math.fsum(row[key] for row in rows) / len(rows) for key in SERIES_KEYS}
    cv_mean = means["ct_cv"]
    wall_mean = means["ct_wall_total"]
    expected = {
        "Ct_cv": cv_mean,
        "Ct_fric": means["ct_fric"],
        "Ct_wall_total": wall_mean,
        "ct_reference": reference,
        "reference_error_pct": abs(cv_mean - reference) / reference * 100.0,
        "observer_difference_pct": abs(cv_mean - wall_mean)
        / max(abs(cv_mean), 1.0e-30)
        * 100.0,
    }
    for key, wanted in expected.items():
        if not _close(result.get(key), wanted):
            errors.append(f"result.{key} is inconsistent with the qualified reference/series")
    if type(result.get("steps_completed")) is not int or result.get("steps_completed") != final_step:
        errors.append("result.steps_completed is inconsistent with the merged series")
    if result.get("finite") is not True:
        errors.append("result.finite is inconsistent with the merged series")
    _validate_stationarity(
        result.get("drag_stationarity"), _expected_stationarity(rows), errors
    )
    return errors


def normalized_control(original: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    control = x158.reference_qualified_control(original, repo_root)
    warmup = control["benchmark_meta"]["window_start_steps"]
    control["benchmark_meta"]["warmup_steps"] = warmup
    control["configuration"]["warmup_steps"] = warmup
    control["result"]["drag_stationarity"]["block_means"] = list(
        control["result"]["drag_stationarity"]["block_means"]
    )
    return control


def make_legal_control(name: str, base: dict[str, Any]) -> dict[str, Any]:
    control = copy.deepcopy(base)
    if name == "harmless_top_level_metadata":
        control["audit_note"] = "harmless top-level metadata"
    elif name == "harmless_series_row_metadata":
        control["ct_time_series"][0]["audit_note"] = "harmless row metadata"
    elif name == "harmless_configuration_metadata":
        control["configuration"]["audit_note"] = "harmless configuration metadata"
    elif name != "normalized_reference_qualified_control":
        raise ValueError(name)
    return control


def mutate_artifact(name: str, base: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(base)
    meta = value["benchmark_meta"]
    config = value["configuration"]
    stationarity = value["result"]["drag_stationarity"]
    if name == "window_start_negative":
        meta["window_start_steps"] = -1
    elif name == "window_start_bool":
        meta["window_start_steps"] = True
    elif name == "window_start_float":
        meta["window_start_steps"] = float(meta["window_start_steps"])
    elif name == "window_start_after_last":
        meta["window_start_steps"] = meta["total_steps"] + 1
    elif name == "missing_window_start":
        del meta["window_start_steps"]
    elif name == "warmup_window_conflict":
        meta["warmup_steps"] = meta["window_start_steps"] - 1
    elif name == "missing_meta_total_steps":
        del meta["total_steps"]
    elif name == "missing_meta_n_series_samples":
        del meta["n_series_samples"]
    elif name == "wrong_re_anchor":
        meta["re_anchor"] = 1.0
    elif name == "wrong_config_reynolds":
        config["reynolds"] = 1.0
    elif name == "effective_sample_count_float_to_int":
        stationarity["effective_sample_count"] = int(stationarity["effective_sample_count"])
    elif name != "results_anchor_mismatch":
        raise ValueError(name)
    return value


def _copy_reference_inputs(source: Path, destination: Path) -> None:
    for rel in (ARTIFACT_REL, RESULTS_REL, CASE_REL, TARGET_REL, x158.TARGET_REL):
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, target)


def _results_anchor_mismatch_root(source: Path) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="x160_results_"))
    _copy_reference_inputs(source, temporary)
    results_path = temporary / RESULTS_REL
    results = load_json_strict(results_path)
    row = _results_row(results)
    row["anchor"] = "A1"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return temporary


def _no_git_root(source: Path) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="x160_no_git_"))
    _copy_reference_inputs(source, temporary)
    return temporary


def strict_check_evidence(
    evidence_path: Path, markdown_path: Path, repo_root: Path | None = None
) -> bool:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        saved = load_json_strict(evidence_path)
        fresh = x158.build_evidence(root)
        if not isinstance(saved, dict) or not isinstance(saved.get("input"), dict):
            return False
        source_input = saved["input"]
        for key in ("artifact_source_commit", "target_source_commit"):
            if not isinstance(source_input.get(key), str) or not COMMIT_RE.fullmatch(source_input[key]):
                return False
        for key in ("artifact_sha256", "target_sha256"):
            if not isinstance(source_input.get(key), str) or not SHA256_RE.fullmatch(source_input[key]):
                return False
        return strict_equal(saved, fresh) and markdown_path.read_text(encoding="utf-8") == x158.render_markdown(fresh)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def run_artifact_mutations(
    base: dict[str, Any], repo_root: Path | None = None
) -> list[dict[str, Any]]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    rows: list[dict[str, Any]] = []
    for name in ARTIFACT_MUTATIONS:
        mutated = mutate_artifact(name, base)
        mutation_root = root
        if name == "results_anchor_mismatch":
            mutation_root = _results_anchor_mismatch_root(root)
        try:
            target_errors = x158.validate_artifact(mutated, mutation_root)
            strict_errors = strict_validate_artifact(mutated, mutation_root)
            rows.append(
                {
                    "mutation": name,
                    "x158_accepted": not target_errors,
                    "x158_errors": target_errors,
                    "x160_rejected": bool(strict_errors),
                    "x160_errors": strict_errors,
                }
            )
        finally:
            if mutation_root != root:
                shutil.rmtree(mutation_root)
    return rows


def run_no_git_evidence_mutation(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    temporary = _no_git_root(root)
    try:
        x158.write_evidence(temporary)
        evidence_path = temporary / x158.EVIDENCE_REL
        markdown_path = temporary / x158.MARKDOWN_REL
        saved = load_json_strict(evidence_path)
        return {
            "mutation": "no_git_source_commit",
            "x158_accepted": x158.check_evidence(temporary),
            "artifact_source_commit": saved["input"]["artifact_source_commit"],
            "target_source_commit": saved["input"]["target_source_commit"],
            "x160_rejected": not strict_check_evidence(evidence_path, markdown_path, temporary),
        }
    finally:
        shutil.rmtree(temporary)


def build_payload(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    original = load_json_strict(root / ARTIFACT_REL)
    base = normalized_control(original, root)
    artifact_mutations = run_artifact_mutations(base, root)
    evidence_mutation = run_no_git_evidence_mutation(root)
    controls = []
    for name in LEGAL_CONTROLS:
        control = make_legal_control(name, base)
        errors = strict_validate_artifact(control, root)
        controls.append({"control": name, "x160_accepted": not errors, "x160_errors": errors})
    all_mutations = artifact_mutations + [evidence_mutation]
    false_accepts = sum(row["x158_accepted"] for row in all_mutations)
    strict_rejections = sum(row["x160_rejected"] for row in all_mutations)
    controls_accepted = sum(row["x160_accepted"] for row in controls)
    target_commit = _source_commit(root, TARGET_REL)
    prereg_path = root / PREREG_REL
    return {
        "schema": SCHEMA,
        "target": {
            "path": TARGET_REL.as_posix(),
            "commit": target_commit,
            "sha256": sha256_file(root / TARGET_REL),
        },
        "prereg": {
            "path": PREREG_REL.as_posix(),
            "sha256": sha256_file(prereg_path) if prereg_path.is_file() else None,
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_static_evidence_audit",
            "threat_model": "One evidence-contract field is changed at a time; harmless metadata controls are retained.",
        },
        "input": {
            "artifact": ARTIFACT_REL.as_posix(),
            "artifact_sha256": sha256_file(root / ARTIFACT_REL),
            "results_sha256": sha256_file(root / RESULTS_REL),
            "case_sha256": sha256_file(root / CASE_REL),
            "series_samples": len(original["ct_time_series"]),
        },
        "protocol_eligibility": protocol_eligibility(base, root),
        "mutations": all_mutations,
        "controls": controls,
        "summary": {
            "n_mutations": len(all_mutations),
            "n_x158_false_accept": false_accepts,
            "n_x160_strict_rejection": strict_rejections,
            "n_controls": len(controls),
            "n_x160_control_accept": controls_accepted,
            "defect_reproduced": false_accepts == len(all_mutations)
            and strict_rejections == len(all_mutations)
            and controls_accepted == len(controls),
        },
        "findings": [
            {
                "id": "X160-F1",
                "severity": "high",
                "finding": "X158 does not validate window_start_steps type/range/presence or warmup consistency; five window mutations and one conflict mutation are false-accepted.",
                "remediation": "Require strict integer window_start_steps within the series and require benchmark/configuration warmup metadata to agree.",
            },
            {
                "id": "X160-F2",
                "severity": "high",
                "finding": "X158 does not bind the results row anchor to case.json and does not bind meta/configuration Reynolds numbers to the qualified anchor; three coherent identity mutations are false-accepted.",
                "remediation": "Cross-bind case anchor, results anchor/source/role, meta anchor fields, and configuration Reynolds numbers before accepting the summary.",
            },
            {
                "id": "X160-F3",
                "severity": "medium",
                "finding": "X158 treats optional count metadata as optional and accepts int/float coercion for effective_sample_count; three type/presence mutations are false-accepted.",
                "remediation": "Require count metadata and enforce strict JSON types for every recomputed stationarity field.",
            },
            {
                "id": "X160-F4",
                "severity": "high",
                "finding": "X158 evidence reproduction accepts null source_commit values in a no-Git archive, so the evidence check can pass without commit provenance.",
                "remediation": "Require 40-character hexadecimal source commits and 64-character SHA-256 digests before comparing evidence.",
            },
        ],
        "checks_not_run": [
            "No solver step, new force history, remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.",
            "No physical C_T accuracy or engineering acceptance is claimed; protocol_eligibility is diagnostic only.",
            "No different-model or human independent review was performed.",
        ],
        "overstated_claims": [
            "The 13 mutations are a predeclared adversarial sample, not a proof that all possible evidence attacks are covered.",
            "A strict evidence gate does not establish physical accuracy or engineering acceptance.",
        ],
        "disposition": "request_changes_to_x158_warmup_identity_type_and_provenance_contracts",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    eligibility = payload["protocol_eligibility"]
    lines = [
        "# X160 — adversarial audit of the X158 strict artifact and evidence gate",
        "",
        "## Scope and independence",
        "",
        f"Target: `{payload['target']['path']}` at `{payload['target']['commit']}`.",
        "The review reconstructs the X158 validation path from source and mutates one evidence-contract field at a time. The executor shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.",
        "",
        "## Predeclared mutations",
        "",
        f"- X158 false accepts: `{summary['n_x158_false_accept']}/{summary['n_mutations']}`.",
        f"- X160 strict rejections: `{summary['n_x160_strict_rejection']}/{summary['n_mutations']}`.",
        f"- Legal controls accepted: `{summary['n_x160_control_accept']}/{summary['n_controls']}`.",
        "",
        "| mutation | X158 accepted | X160 rejected | first X160 error |",
        "|---|---:|---:|---|",
    ]
    for row in payload["mutations"]:
        errors = row.get("x160_errors") or []
        first = errors[0] if errors else ("null source_commit" if row["mutation"] == "no_git_source_commit" else "")
        lines.append(
            f"| `{row['mutation']}` | {str(row['x158_accepted']).lower()} | {str(row['x160_rejected']).lower()} | {first} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| control | X160 accepted |",
            "|---|---:|",
        ]
    )
    for row in payload["controls"]:
        lines.append(f"| `{row['control']}` | {str(row['x160_accepted']).lower()} |")
    lines.extend(
        [
            "",
            "## Protocol diagnostics",
            "",
            f"- Eligible under the frozen stationarity preconditions: `{str(eligibility['eligible']).lower()}`.",
            f"- Warmup: `{eligibility['effective_warmup_steps']}` steps = `{eligibility['warmup_ftt']:.6g}` flow-through times.",
            f"- Sampling fraction: `{eligibility['window_fraction']:.6g}`; complete flow-through blocks: `{eligibility['n_ftt_blocks']}`.",
            f"- Half-mean drift: `{eligibility['half_mean_drift_pct']:.6g}%`; trend: `{eligibility['linear_trend_pct']:.6g}%`; CI95 half width: `{eligibility['confidence95_half_width_pct']:.6g}%`.",
            "These diagnostics are not used to claim physical acceptance.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}",
                "",
                finding["finding"],
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## Error judgment", ""])
    lines.append(
        "No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are predeclared mutation rejection, legal-control acceptance, and strict evidence provenance."
    )
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "**Request changes** to the X158 warmup, identity, type, and provenance contracts. Status: **待独立复核**.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    payload = build_payload(root)
    json_path = root / EVIDENCE_REL
    md_path = root / MARKDOWN_REL
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def check_evidence(repo_root: Path | None = None) -> bool:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        saved = load_json_strict(root / EVIDENCE_REL)
        fresh = build_payload(root)
        return strict_equal(saved, fresh) and (root / MARKDOWN_REL).read_text(encoding="utf-8") == render_markdown(fresh)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-target", action="store_true", help="exit 1 when the X158 defect is reproduced")
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check-evidence", action="store_true", help="verify committed evidence reproduces")
    args = parser.parse_args(argv)
    if args.write:
        payload = write_evidence()
        print(json.dumps({"written": [str(EVIDENCE_REL), str(MARKDOWN_REL)], "summary": payload["summary"]}, ensure_ascii=False))
        return 0
    if args.check_evidence:
        ok = check_evidence()
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    payload = build_payload()
    print(
        json.dumps(
            {
                "defect_reproduced": payload["summary"]["defect_reproduced"],
                "summary": payload["summary"],
                "protocol_eligibility": payload["protocol_eligibility"],
            },
            ensure_ascii=False,
        )
    )
    return 1 if payload["summary"]["defect_reproduced"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
