"""Adversarial audit of the X156 merged-summary repair and evidence gate.

The audit is read-only with respect to production code.  It reconstructs the
S0-A5 summary independently, binds the artifact to the bare-hull A5 reference
recorded by the benchmark, and challenges X156 with predeclared coherent
mutations.  A strict reference gate checks every stationarity field and strict
integer/boolean types.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x156_chunk_merge_audit as x156  # noqa: E402

ARTIFACT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json")
RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
TARGET_REL = Path("tools/suboff_accuracy/x156_chunk_merge_audit.py")
EVIDENCE_REL = Path("docs/suboff_accuracy/X158_x156_repair_audit.json")
MARKDOWN_REL = Path("docs/suboff_accuracy/X158_x156_repair_audit.md")
REL_TOL = 1.0e-12
EXPECTED_RUN_ID = "S0-A5"
EXPECTED_ANCHOR = "A5"
EXPECTED_HULL_TYPE = "BARE_HULL"
SERIES_KEYS = ("ct_cv", "ct_fric", "ct_wall_total")
INT_STATIONARITY_FIELDS = {
    "sample_count",
    "block_size",
    "block_count",
    "autocorrelation_zero_crossing_lag",
}
BOOL_STATIONARITY_FIELDS = {"finite", "sufficiently_sampled"}
MUTATIONS = (
    "wrong_reference_aff8",
    "wrong_reference_coherent",
    "missing_stationarity_drift",
    "forged_stationarity_drift",
    "forged_stationarity_trend",
    "forged_stationarity_ci95",
    "forged_stationarity_block_means",
    "forged_stationarity_finite",
    "forged_stationarity_sufficiently_sampled",
    "forged_stationarity_block_count",
    "float_stationarity_sample_count",
    "float_steps_completed",
    "float_config_steps",
    "float_meta_steps",
    "float_meta_n_series",
    "extra_stationarity_key",
    "wrong_run_id",
    "wrong_anchor",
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


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(
            handle,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
            object_pairs_hook=_unique_object,
        )
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value must be an object")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _close(left: Any, right: Any, rel_tol: float = REL_TOL) -> bool:
    try:
        a = _number(left, "left")
        b = _number(right, "right")
    except ValueError:
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0)


def validate_series(artifact: dict[str, Any]) -> list[dict[str, Any]]:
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
        row: dict[str, Any] = {"step": step}
        for key in SERIES_KEYS:
            row[key] = _number(raw.get(key), f"series row {index} {key}")
        rows.append(row)
    return rows


def expected_reference(repo_root: Path | None = None) -> float:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    results = load_json(root / RESULTS_REL)
    rows = results.get("solver_runs")
    if not isinstance(rows, list):
        raise ValueError("results.json solver_runs must be a list")
    matches = [row for row in rows if isinstance(row, dict) and row.get("run_id") == EXPECTED_RUN_ID]
    if len(matches) != 1:
        raise ValueError("results.json must contain exactly one S0-A5 row")
    reference = _number(matches[0].get("CT_ref_S0"), "results.json CT_ref_S0")
    if reference <= 0.0:
        raise ValueError("results.json CT_ref_S0 must be positive")
    return reference


def expected_identity(repo_root: Path | None = None) -> dict[str, str]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    case = load_json(root / CASE_REL)
    runs = case.get("runs")
    if not isinstance(runs, dict):
        raise ValueError("case.json runs must be an object")
    entries: list[dict[str, Any]] = []
    for group in ("primary", "diagnostics"):
        values = runs.get(group)
        if not isinstance(values, list):
            raise ValueError(f"case.json runs.{group} must be a list")
        entries.extend(value for value in values if isinstance(value, dict))
    matches = [row for row in entries if row.get("id") == EXPECTED_RUN_ID]
    if len(matches) != 1:
        raise ValueError("case.json must contain exactly one S0-A5 run")
    hull = case.get("hull_configuration")
    if not isinstance(hull, dict):
        raise ValueError("case.json hull_configuration must be an object")
    return {
        "run_id": EXPECTED_RUN_ID,
        "anchor": str(matches[0].get("anchor")),
        "hull_type": str(hull.get("solver_hull_type")),
        "hull_configuration": str(hull.get("code")),
        "mesh_source": str(hull.get("solver_mesh_source")),
    }


def recompute_expected(
    artifact: dict[str, Any], repo_root: Path | None = None
) -> dict[str, Any]:
    rows = validate_series(artifact)
    result = artifact.get("result")
    if not isinstance(result, dict):
        raise ValueError("result must be an object")
    if result.get("diverged_at_step") is not None:
        raise ValueError("S0-A5 merged-summary audit requires a non-diverged run")
    reference = expected_reference(repo_root)
    means = {
        key: math.fsum(float(row[key]) for row in rows) / len(rows)
        for key in SERIES_KEYS
    }
    cv_mean = means["ct_cv"]
    wall_mean = means["ct_wall_total"]
    from tensorlbm.force_convergence import assess_force_stationarity

    stationarity = assess_force_stationarity(
        [row["ct_cv"] for row in rows],
        block_size=max(1, len(rows) // 8),
    ).to_dict()
    return {
        "Ct_fric": means["ct_fric"],
        "Ct_cv": means["ct_cv"],
        "Ct_wall_total": means["ct_wall_total"],
        "ct_reference": reference,
        "reference_error_pct": abs(cv_mean - reference) / reference * 100.0,
        "observer_difference_pct": abs(cv_mean - wall_mean)
        / max(abs(cv_mean), 1.0e-30)
        * 100.0,
        "drag_stationarity": stationarity,
        "finite": True,
        "steps_completed": rows[-1]["step"],
    }


def _validate_stationarity(
    actual: Any, expected: dict[str, Any], errors: list[str]
) -> None:
    if not isinstance(actual, dict):
        errors.append("result.drag_stationarity must be an object")
        return
    actual_keys = set(actual)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing:
            errors.append(f"result.drag_stationarity missing fields: {missing}")
        if extra:
            errors.append(f"result.drag_stationarity has unexpected fields: {extra}")
    for key in sorted(expected_keys & actual_keys):
        value = actual[key]
        wanted = expected[key]
        if key in BOOL_STATIONARITY_FIELDS:
            if type(value) is not bool or value is not wanted:
                errors.append(f"result.drag_stationarity.{key} is inconsistent")
        elif key in INT_STATIONARITY_FIELDS:
            if key == "autocorrelation_zero_crossing_lag" and wanted is None:
                if value is not None:
                    errors.append(f"result.drag_stationarity.{key} is inconsistent")
            elif type(value) is not int or value != wanted:
                errors.append(f"result.drag_stationarity.{key} is inconsistent")
        elif key == "block_means":
            if not isinstance(value, (list, tuple)) or len(value) != len(wanted):
                errors.append(f"result.drag_stationarity.{key} is inconsistent")
            elif any(not _close(a, b) for a, b in zip(value, wanted)):
                errors.append(f"result.drag_stationarity.{key} is inconsistent")
        elif key == "dominant_period_steps" and wanted is None:
            if value is not None:
                errors.append(f"result.drag_stationarity.{key} is inconsistent")
        elif not _close(value, wanted):
            errors.append(f"result.drag_stationarity.{key} is inconsistent")


def validate_artifact(
    artifact: dict[str, Any], repo_root: Path | None = None
) -> list[str]:
    """Return all reference, identity, type, and summary consistency errors."""
    errors: list[str] = []
    identity = expected_identity(repo_root)
    result = artifact.get("result")
    meta = artifact.get("benchmark_meta")
    config = artifact.get("configuration")
    if not isinstance(result, dict):
        return ["result must be an object"]
    if not isinstance(meta, dict):
        errors.append("benchmark_meta must be an object")
    if not isinstance(config, dict):
        errors.append("configuration must be an object")
    if isinstance(meta, dict):
        for key, wanted in (
            ("run_id", identity["run_id"]),
            ("anchor", identity["anchor"]),
            ("hull_configuration", identity["hull_configuration"]),
        ):
            if meta.get(key) != wanted:
                errors.append(f"benchmark_meta.{key} does not match case.json")
    if isinstance(config, dict):
        for key, wanted in (
            ("hull_type", identity["hull_type"]),
            ("mesh_source", identity["mesh_source"]),
        ):
            if config.get(key) != wanted:
                errors.append(f"configuration.{key} does not match case.json")
    try:
        rows = validate_series(artifact)
    except ValueError as exc:
        return errors + [str(exc)]
    final_step = rows[-1]["step"]
    if isinstance(meta, dict):
        for key, wanted in (
            ("n_series_samples", len(rows)),
            ("steps", final_step),
            ("total_steps", final_step),
        ):
            if key in meta and (type(meta[key]) is not int or meta[key] != wanted):
                errors.append(f"benchmark_meta.{key} is inconsistent with the merged series")
    if isinstance(config, dict):
        if type(config.get("steps")) is not int or config.get("steps") != final_step:
            errors.append("configuration.steps is inconsistent with the merged series")
    try:
        expected = recompute_expected(artifact, repo_root)
    except ValueError as exc:
        return errors + [str(exc)]
    for key in (
        "Ct_cv",
        "Ct_fric",
        "Ct_wall_total",
        "ct_reference",
        "reference_error_pct",
        "observer_difference_pct",
    ):
        if not _close(result.get(key), expected[key]):
            errors.append(f"result.{key} is inconsistent with the qualified reference/series")
    if type(result.get("steps_completed")) is not int or result.get("steps_completed") != final_step:
        errors.append("result.steps_completed is inconsistent with the merged series")
    if result.get("finite") is not True:
        errors.append("result.finite is inconsistent with the merged series")
    _validate_stationarity(result.get("drag_stationarity"), expected["drag_stationarity"], errors)
    return errors


def reference_qualified_control(
    original: dict[str, Any], repo_root: Path | None = None
) -> dict[str, Any]:
    control = x156.repair_artifact(original)
    expected = recompute_expected(original, repo_root)
    control["result"]["ct_reference"] = expected["ct_reference"]
    control["result"]["reference_error_pct"] = expected["reference_error_pct"]
    return control


def _set_coherent_reference(artifact: dict[str, Any], reference: float) -> None:
    result = artifact["result"]
    result["ct_reference"] = reference
    result["reference_error_pct"] = abs(result["Ct_cv"] - reference) / reference * 100.0


def mutate_control(control: dict[str, Any], name: str) -> dict[str, Any]:
    value = copy.deepcopy(control)
    result = value["result"]
    stationarity = result["drag_stationarity"]
    if name == "wrong_reference_aff8":
        _set_coherent_reference(value, 0.003667)
    elif name == "wrong_reference_coherent":
        _set_coherent_reference(value, 0.0031420662705313055)
    elif name == "missing_stationarity_drift":
        del stationarity["half_mean_drift_pct"]
    elif name == "forged_stationarity_drift":
        stationarity["half_mean_drift_pct"] = 0.0
    elif name == "forged_stationarity_trend":
        stationarity["linear_trend_pct"] = 0.0
    elif name == "forged_stationarity_ci95":
        stationarity["confidence95_half_width_pct"] = 0.0
    elif name == "forged_stationarity_block_means":
        stationarity["block_means"] = [0.0] * len(stationarity["block_means"])
    elif name == "forged_stationarity_finite":
        stationarity["finite"] = False
    elif name == "forged_stationarity_sufficiently_sampled":
        stationarity["sufficiently_sampled"] = False
    elif name == "forged_stationarity_block_count":
        stationarity["block_count"] = 999
    elif name == "float_stationarity_sample_count":
        stationarity["sample_count"] = float(stationarity["sample_count"])
    elif name == "float_steps_completed":
        result["steps_completed"] = float(result["steps_completed"])
    elif name == "float_config_steps":
        value["configuration"]["steps"] = float(value["configuration"]["steps"])
    elif name == "float_meta_steps":
        value["benchmark_meta"]["steps"] = float(value["benchmark_meta"]["steps"])
    elif name == "float_meta_n_series":
        value["benchmark_meta"]["n_series_samples"] = float(
            value["benchmark_meta"]["n_series_samples"]
        )
    elif name == "extra_stationarity_key":
        stationarity["audit_note"] = "forged"
    elif name == "wrong_run_id":
        value["benchmark_meta"]["run_id"] = "S0-A1"
    elif name == "wrong_anchor":
        value["benchmark_meta"]["anchor"] = "A1"
    else:  # pragma: no cover - test guard
        raise AssertionError(name)
    return value


def _target_stationarity_fields(source: str) -> list[str]:
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_artifact"
    )
    fields: set[str] = set()
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "stationarity"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            fields.add(node.args[0].value)
    return sorted(fields)


def _source_commit(root: Path, rel: Path) -> str | None:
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


def build_evidence(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    original = load_json(root / ARTIFACT_REL)
    x156_repaired = x156.repair_artifact(original)
    control = reference_qualified_control(original, root)
    expected = recompute_expected(original, root)
    identity = expected_identity(root)
    target_source = (root / TARGET_REL).read_text(encoding="utf-8")
    target_fields = _target_stationarity_fields(target_source)
    expected_fields = sorted(expected["drag_stationarity"])
    mutation_rows = []
    for name in MUTATIONS:
        mutated = mutate_control(control, name)
        target_errors = x156.validate_artifact(mutated)
        strict_errors = validate_artifact(mutated, root)
        mutation_rows.append(
            {
                "name": name,
                "x156_accepted": not target_errors,
                "x156_errors": target_errors,
                "x158_rejected": bool(strict_errors),
                "x158_errors": strict_errors,
            }
        )
    extra_control = copy.deepcopy(control)
    extra_control["audit_note"] = "reference-qualified control with harmless top-level metadata"
    controls = {
        "reference_qualified_control": {
            "x156_errors": x156.validate_artifact(control),
            "x158_errors": validate_artifact(control, root),
        },
        "harmless_extra_metadata": {
            "x156_errors": x156.validate_artifact(extra_control),
            "x158_errors": validate_artifact(extra_control, root),
        },
    }
    x156_error = float(x156_repaired["result"]["reference_error_pct"])
    x156_ct = float(x156_repaired["result"]["Ct_cv"])
    independent_ct = float(expected["Ct_cv"])
    correct_error = abs(x156_ct - float(expected["ct_reference"])) / float(expected["ct_reference"]) * 100.0
    independent_error = float(expected["reference_error_pct"])
    false_accepts = sum(row["x156_accepted"] for row in mutation_rows)
    strict_rejections = sum(row["x158_rejected"] for row in mutation_rows)
    controls_ok = all(
        not row["x156_errors"] and not row["x158_errors"] for row in controls.values()
    )
    return {
        "schema": "tensorlbm.x158-x156-repair-audit/v1",
        "input": {
            "artifact": ARTIFACT_REL.as_posix(),
            "artifact_sha256": hashlib.sha256((root / ARTIFACT_REL).read_bytes()).hexdigest(),
            "target": TARGET_REL.as_posix(),
            "target_sha256": hashlib.sha256(target_source.encode("utf-8")).hexdigest(),
            "artifact_source_commit": _source_commit(root, ARTIFACT_REL),
            "target_source_commit": _source_commit(root, TARGET_REL),
            "series_samples": len(original["ct_time_series"]),
        },
        "identity": identity,
        "reference": {
            "x156_repaired_ct_reference": x156_repaired["result"]["ct_reference"],
            "x156_repaired_reference_error_pct": x156_error,
            "qualified_ct_reference": expected["ct_reference"],
            "qualified_reference_error_pct": correct_error,
            "error_delta_percentage_points": correct_error - x156_error,
            "x156_repaired_ct_cv": x156_ct,
            "independent_full_series_ct_cv": independent_ct,
            "ct_relative_difference": abs(independent_ct - x156_ct) / max(abs(x156_ct), 1.0e-30),
            "independent_reference_error_pct": independent_error,
            "post_warmup_ct_cv": math.fsum(
                row["ct_cv"]
                for row in original["ct_time_series"]
                if row["step"] > original["benchmark_meta"]["window_start_steps"]
            )
            / sum(
                row["step"] > original["benchmark_meta"]["window_start_steps"]
                for row in original["ct_time_series"]
            ),
        },
        "stationarity_schema": {
            "expected_field_count": len(expected_fields),
            "expected_fields": expected_fields,
            "x156_checked_field_count": len(target_fields),
            "x156_checked_fields": target_fields,
            "x156_unchecked_fields": sorted(set(expected_fields) - set(target_fields)),
        },
        "x156_repaired_artifact": {
            "x156_errors": x156.validate_artifact(x156_repaired),
            "x158_errors": validate_artifact(x156_repaired, root),
        },
        "mutations": mutation_rows,
        "controls": controls,
        "summary": {
            "mutation_count": len(mutation_rows),
            "x156_false_accepts": false_accepts,
            "x158_strict_rejections": strict_rejections,
            "controls_accepted": controls_ok,
            "defect_reproduced": false_accepts >= 14
            and strict_rejections == len(MUTATIONS)
            and controls_ok
            and not x156.validate_artifact(x156_repaired)
            and bool(validate_artifact(x156_repaired, root)),
        },
        "disposition": "request_changes_to_x156_reference_binding_and_stationarity_gate",
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    reference = evidence["reference"]
    schema = evidence["stationarity_schema"]
    summary = evidence["summary"]
    lines = [
        "# X158 — adversarial audit of the X156 merged-summary repair",
        "",
        "## Scope and independence",
        "",
        "Read-only static audit of the S0-A5 artifact, X156 repair/gate, and the benchmark's registered bare-hull A5 reference. No solver step or remote job was run. The executor is not the independent verifier.",
        "",
        "## Results",
        "",
        f"- X156 repaired `Ct_cv`: `{reference['x156_repaired_ct_cv']:.17g}`; independent `math.fsum` mean: `{reference['independent_full_series_ct_cv']:.17g}` (relative difference `{reference['ct_relative_difference']:.3e}`).",
        f"- X156 repaired reference: `{reference['x156_repaired_ct_reference']:.17g}` (AFF-8 default).",
        f"- Qualified S0-A5/A5 reference: `{reference['qualified_ct_reference']:.17g}`.",
        f"- X156 repaired reference error: `{reference['x156_repaired_reference_error_pct']:.17g}%`.",
        f"- Reference-qualified error: `{reference['qualified_reference_error_pct']:.17g}%`.",
        f"- Error delta: `{reference['error_delta_percentage_points']:.17g}` percentage points.",
        f"- X156 stationarity checks: `{schema['x156_checked_field_count']}/{schema['expected_field_count']}` fields (`{', '.join(schema['x156_checked_fields'])}`).",
        f"- Predeclared mutations: X156 false accepts `{summary['x156_false_accepts']}/{summary['mutation_count']}`; X158 strict rejections `{summary['x158_strict_rejections']}/{summary['mutation_count']}`; honest controls accepted `{summary['controls_accepted']}`.",
        "",
        "## Mutation evidence",
        "",
        "| mutation | X156 accepted | X158 rejected | first strict error |",
        "|---|---:|---:|---|",
    ]
    for row in evidence["mutations"]:
        first = row["x158_errors"][0] if row["x158_errors"] else ""
        lines.append(
            f"| `{row['name']}` | {str(row['x156_accepted']).lower()} | {str(row['x158_rejected']).lower()} | {first} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
            "1. **High / blocking — reference qualification is not bound.** X156 accepts its repaired artifact with `ct_reference=0.003667`, while the benchmark registers `0.002839277854784622` for bare-hull S0-A5/A5. The resulting reference error is understated by 767.014 percentage points.",
            "2. **High / blocking — stationarity evidence is mostly unvalidated.** X156 checks only `sample_count` and `mean`; drift, trend, CI95, block means, finiteness, sampling sufficiency, and other fields can be removed or forged without rejection.",
            "3. **Medium — strict types and run identity are not enforced.** Float counts, an extra stationarity key, a wrong run id, and a wrong anchor are accepted by X156.",
            "",
            "## Remediation",
            "",
            "Apply the X144 per-anchor reference repair before X156 recomputes `reference_error_pct`; bind `run_id`/anchor/hull identity to `case.json` and `CT_ref_S0` to `results.json`; compare all 18 stationarity fields with strict integer/boolean types; retain the predeclared mutations as regression tests.",
            "",
            "## Limits",
            "",
            "This audit proves internal evidence-gate defects, not physical inaccuracy of the simulated force. The full-series and post-warmup means remain nonstationary diagnostic values. No engineering acceptance is claimed. Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    evidence = build_evidence(root)
    json_path = root / EVIDENCE_REL
    md_path = root / MARKDOWN_REL
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def check_evidence(repo_root: Path | None = None) -> bool:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    fresh = build_evidence(root)
    saved = load_json(root / EVIDENCE_REL)
    return json.dumps(saved, ensure_ascii=False, sort_keys=True) == json.dumps(
        fresh, ensure_ascii=False, sort_keys=True
    ) and (root / MARKDOWN_REL).read_text(encoding="utf-8") == render_markdown(fresh)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 when the target defect is reproduced")
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check-evidence", action="store_true", help="verify committed evidence reproduces")
    args = parser.parse_args(argv)
    if args.write:
        evidence = write_evidence()
        print(json.dumps({"written": [str(EVIDENCE_REL), str(MARKDOWN_REL)], "summary": evidence["summary"]}, ensure_ascii=False))
        return 0
    if args.check_evidence:
        ok = check_evidence()
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    evidence = build_evidence()
    print(
        json.dumps(
            {
                "defect_reproduced": evidence["summary"]["defect_reproduced"],
                "reference": evidence["reference"],
                "stationarity_schema": evidence["stationarity_schema"],
                "summary": evidence["summary"],
            },
            ensure_ascii=False,
        )
    )
    return 1 if evidence["summary"]["defect_reproduced"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
