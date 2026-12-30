#!/usr/bin/env python3
"""X156 - audit and repair proposal for merged SUBOFF force summaries.

The benchmark driver appends resumed force series after the solver has already
computed its result summary.  This module independently reconstructs the
summary from the archived series, identifies the window that produced each
stored field, and provides a fail-closed consistency gate plus an in-memory
repair proposal.  It runs no flow-solver steps.

Usage:
    python3 tools/suboff_accuracy/x156_chunk_merge_audit.py --check
    python3 tools/suboff_accuracy/x156_chunk_merge_audit.py --write
    python3 tools/suboff_accuracy/x156_chunk_merge_audit.py --check-evidence
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json")
DRIVER_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_run.py")
RUNNER_REL = Path("src/tensorlbm/suboff_wallmodel_les_runner.py")
EVIDENCE_REL = Path("docs/suboff_accuracy/X156_chunk_merge_audit.json")
MARKDOWN_REL = Path("docs/suboff_accuracy/X156_chunk_merge_audit.md")
REL_TOL = 1.0e-12
SERIES_KEYS = ("ct_cv", "ct_fric", "ct_wall_total")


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
    """Load strict JSON, rejecting duplicate keys and non-finite numbers."""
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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)


def _close(left: Any, right: Any, rel_tol: float = REL_TOL) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    try:
        a = _number(left, "left")
        b = _number(right, "right")
    except ValueError:
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0)


def validate_series(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Return typed, contiguous force rows or raise a descriptive ValueError."""
    series = artifact.get("ct_time_series")
    if not isinstance(series, list) or not series:
        raise ValueError("ct_time_series must be a non-empty list")
    rows: list[dict[str, Any]] = []
    expected_step = 1
    for index, raw in enumerate(series):
        if not isinstance(raw, dict):
            raise ValueError(f"series row {index} must be an object")
        step = raw.get("step")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"series row {index} has a non-integer step")
        if step != expected_step:
            raise ValueError(
                f"series steps must be contiguous from 1: row {index} has {step}, expected {expected_step}"
            )
        row = {"step": step}
        for key in SERIES_KEYS:
            row[key] = _number(raw.get(key), f"series row {index} {key}")
        rows.append(row)
        expected_step += 1
    return rows


def recompute_summary(artifact: dict[str, Any]) -> dict[str, Any]:
    """Recompute every result field derivable from the merged force series."""
    rows = validate_series(artifact)
    result = artifact.get("result")
    if not isinstance(result, dict):
        raise ValueError("result must be an object")
    ct_ref = _number(result.get("ct_reference"), "result.ct_reference")
    if ct_ref <= 0.0:
        raise ValueError("result.ct_reference must be positive")

    means = {key: _mean([row[key] for row in rows]) for key in SERIES_KEYS}
    cv_mean = means["ct_cv"]
    wall_mean = means["ct_wall_total"]
    observer_difference = abs(cv_mean - wall_mean) / max(abs(cv_mean), 1.0e-30) * 100.0
    reference_error = abs(cv_mean - ct_ref) / ct_ref * 100.0

    from tensorlbm.force_convergence import assess_force_stationarity

    stationarity = assess_force_stationarity(
        [row["ct_cv"] for row in rows],
        block_size=max(1, len(rows) // 8),
    ).to_dict()
    diverged_at = result.get("diverged_at_step")
    if diverged_at is not None:
        if isinstance(diverged_at, bool) or not isinstance(diverged_at, int) or diverged_at < 1:
            raise ValueError("result.diverged_at_step must be a positive integer or null")
        steps_completed = diverged_at - 1
        finite = False
    else:
        steps_completed = rows[-1]["step"]
        finite = True

    return {
        "Ct_fric": means["ct_fric"],
        "Ct_cv": means["ct_cv"],
        "Ct_wall_total": means["ct_wall_total"],
        "reference_error_pct": reference_error,
        "observer_difference_pct": observer_difference,
        "drag_stationarity": stationarity,
        "finite": finite,
        "steps_completed": steps_completed,
    }


def repair_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Return a repaired copy; fields not derivable from the series are retained."""
    repaired = copy.deepcopy(artifact)
    summary = recompute_summary(artifact)
    repaired["result"].update(summary)
    repaired.setdefault("configuration", {})["steps"] = summary["steps_completed"]
    meta = repaired.setdefault("benchmark_meta", {})
    meta["steps"] = summary["steps_completed"]
    meta["n_series_samples"] = len(artifact["ct_time_series"])
    return repaired


def _stationarity_mean(row_slice: Sequence[dict[str, Any]]) -> float:
    from tensorlbm.force_convergence import assess_force_stationarity

    report = assess_force_stationarity(
        [row["ct_cv"] for row in row_slice],
        block_size=max(1, len(row_slice) // 8),
    )
    return float(report.mean)


def _window(row_slice: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = {key: _mean([row[key] for row in row_slice]) for key in SERIES_KEYS}
    return {
        "start_step": row_slice[0]["step"],
        "end_step": row_slice[-1]["step"],
        "n_samples": len(row_slice),
        **values,
        "stationarity_mean": _stationarity_mean(row_slice),
    }


def _matching_windows(
    stored: Any,
    windows: dict[str, dict[str, Any]],
    field: str,
) -> list[str]:
    matches = []
    for name, window in windows.items():
        if window is None:
            continue
        candidate = window.get(field)
        if candidate is not None and _close(stored, candidate):
            matches.append(name)
    return matches


def analyze_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct full, block, trailing, and post-warmup summaries."""
    rows = validate_series(artifact)
    result = artifact["result"]
    meta = artifact.get("benchmark_meta", {})
    ct_ref = _number(result.get("ct_reference"), "result.ct_reference")
    if ct_ref <= 0.0:
        raise ValueError("result.ct_reference must be positive")

    windows: dict[str, dict[str, Any]] = {"full_series": _window(rows)}
    block_size = 300
    for start in range(0, len(rows), block_size):
        block = rows[start : start + block_size]
        windows[f"block_{start // block_size + 1}"] = _window(block)
    windows["trailing_300"] = _window(rows[-block_size:])
    warm = meta.get("window_start_steps", meta.get("warmup_steps"))
    if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
        raise ValueError("benchmark_meta.window_start_steps must be a non-negative integer")
    post = [row for row in rows if row["step"] > warm]
    windows["post_warmup"] = _window(post) if post else None
    for window in windows.values():
        if window is not None:
            window["reference_error_pct"] = (
                abs(window["ct_cv"] - ct_ref) / ct_ref * 100.0
            )

    stored_ct = _number(result.get("Ct_cv"), "result.Ct_cv")
    implied_error = abs(stored_ct - ct_ref) / ct_ref * 100.0
    stored_error = _number(result.get("reference_error_pct"), "result.reference_error_pct")
    ct_sources = _matching_windows(stored_ct, windows, "ct_cv")
    error_sources = _matching_windows(stored_error, windows, "reference_error_pct")
    fric_sources = _matching_windows(result.get("Ct_fric"), windows, "ct_fric")
    wall_sources = _matching_windows(result.get("Ct_wall_total"), windows, "ct_wall_total")
    stationarity = result.get("drag_stationarity") or {}
    stationarity_sources = _matching_windows(
        stationarity.get("mean"), windows, "stationarity_mean"
    )

    full = windows["full_series"]
    post_window = windows["post_warmup"]
    repaired = repair_artifact(artifact)
    repaired_summary = recompute_summary(repaired)
    max_repair_rel_diff = max(
        abs(_number(repaired["result"][key], key) - _number(repaired_summary[key], key))
        / max(abs(_number(repaired_summary[key], key)), 1.0e-30)
        for key in ("Ct_cv", "Ct_fric", "Ct_wall_total", "reference_error_pct")
    )

    return {
        "input": {
            "artifact": str(ARTIFACT_REL),
            "sha256": hashlib.sha256(
                (REPO_ROOT / ARTIFACT_REL).read_bytes()
            ).hexdigest(),
            "series_samples": len(rows),
            "first_step": rows[0]["step"],
            "last_step": rows[-1]["step"],
            "window_start_steps": warm,
            "ct_reference": ct_ref,
        },
        "stored": {
            "Ct_cv": stored_ct,
            "Ct_fric": result.get("Ct_fric"),
            "Ct_wall_total": result.get("Ct_wall_total"),
            "reference_error_pct": stored_error,
            "implied_reference_error_pct_from_Ct_cv": implied_error,
            "reference_error_matches_Ct_cv": _close(stored_error, implied_error),
            "steps_completed": result.get("steps_completed"),
            "stationarity_sample_count": stationarity.get("sample_count"),
            "stationarity_mean": stationarity.get("mean"),
        },
        "provenance_matches": {
            "Ct_cv": ct_sources,
            "Ct_fric": fric_sources,
            "Ct_wall_total": wall_sources,
            "reference_error_pct": error_sources,
            "stationarity_mean": stationarity_sources,
        },
        "windows": windows,
        "defect": {
            "mixed_Ct_cv_and_error_provenance": bool(ct_sources and error_sources and ct_sources != error_sources),
            "stored_Ct_cv_is_trailing_300": bool(ct_sources) and set(ct_sources).issubset({"block_4", "trailing_300"}),
            "stored_error_is_block_3": error_sources == ["block_3"],
            "stored_Ct_fric_is_block_3": fric_sources == ["block_3"],
            "stored_Ct_wall_total_is_block_3": wall_sources == ["block_3"],
            "stored_stationarity_is_block_3": stationarity_sources == ["block_3"],
            "full_series_mean": full["ct_cv"],
            "post_warmup_mean": post_window["ct_cv"] if post_window else None,
        },
        "repair_preview": {
            "summary": {key: repaired["result"][key] for key in repaired_summary},
            "max_relative_diff_vs_independent_recompute": max_repair_rel_diff,
            "not_recomputed_fields": [
                "result.maximum_positivity_limited_fraction",
                "result.wall_stress_applicability",
                "y_plus_history",
            ],
        },
    }


def validate_artifact(artifact: dict[str, Any]) -> list[str]:
    """Return all internal-consistency violations; empty means acceptable."""
    errors: list[str] = []
    try:
        rows = validate_series(artifact)
    except ValueError as exc:
        return [str(exc)]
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
        if meta.get("n_series_samples") != len(rows):
            errors.append("benchmark_meta.n_series_samples does not match series length")
        if meta.get("steps") != rows[-1]["step"]:
            errors.append("benchmark_meta.steps does not match final series step")
    if isinstance(config, dict) and config.get("steps") != rows[-1]["step"]:
        errors.append("configuration.steps does not match final series step")
    try:
        expected = recompute_summary(artifact)
    except ValueError as exc:
        return errors + [str(exc)]
    for key in ("Ct_cv", "Ct_fric", "Ct_wall_total", "reference_error_pct", "observer_difference_pct"):
        if not _close(result.get(key), expected[key]):
            errors.append(f"result.{key} is inconsistent with the merged series")
    if result.get("steps_completed") != expected["steps_completed"]:
        errors.append("result.steps_completed is inconsistent with the merged series")
    if result.get("finite") is not expected["finite"]:
        errors.append("result.finite is inconsistent with the merged series")
    stationarity = result.get("drag_stationarity")
    if not isinstance(stationarity, dict):
        errors.append("result.drag_stationarity must be an object")
    else:
        if stationarity.get("sample_count") != len(rows):
            errors.append("result.drag_stationarity.sample_count does not match series length")
        if not _close(stationarity.get("mean"), expected["drag_stationarity"]["mean"]):
            errors.append("result.drag_stationarity.mean is inconsistent with the merged series")
    return errors



def _patched_runner_source(original: str) -> str:
    if "def recompute_merged_artifact_summary(" in original:
        raise ValueError("runner already contains the X156 repair")
    helper = '''def recompute_merged_artifact_summary(artifact: dict[str, Any]) -> dict[str, Any]:
    """Recompute result summaries after force series from resumed chunks are merged."""
    series = artifact.get("ct_time_series") or []
    if not series:
        raise ValueError("cannot recompute a merged summary without force samples")
    steps = [row.get("step") for row in series]
    if any(isinstance(step, bool) or not isinstance(step, int) for step in steps):
        raise ValueError("force-sample steps must be integers")
    if steps != list(range(1, steps[-1] + 1)):
        raise ValueError("merged force-sample steps must be contiguous from 1")
    result = artifact["result"]
    if result.get("diverged_at_step") is not None:
        raise ValueError("cannot recompute a merged summary for a diverged run")
    for key in ("ct_cv", "ct_fric", "ct_wall_total"):
        values = [float(row[key]) for row in series]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite force sample in {key}")
    ct_ref = float(result["ct_reference"])
    if not math.isfinite(ct_ref) or ct_ref <= 0.0:
        raise ValueError("ct_reference must be positive and finite")
    means = {
        key: sum(float(row[key]) for row in series) / len(series)
        for key in ("ct_cv", "ct_fric", "ct_wall_total")
    }
    stationarity = assess_force_stationarity(
        [float(row["ct_cv"]) for row in series],
        block_size=max(1, len(series) // 8),
    )
    result.update(
        {
            "Ct_fric": means["ct_fric"],
            "Ct_cv": means["ct_cv"],
            "Ct_wall_total": means["ct_wall_total"],
            "reference_error_pct": abs(means["ct_cv"] - ct_ref) / ct_ref * 100.0,
            "observer_difference_pct": (
                abs(means["ct_cv"] - means["ct_wall_total"])
                / max(abs(means["ct_cv"]), 1.0e-30)
                * 100.0
            ),
            "drag_stationarity": stationarity.to_dict(),
            "finite": True,
            "steps_completed": steps[-1],
        }
    )
    artifact.setdefault("configuration", {})["steps"] = steps[-1]
    meta = artifact.setdefault("benchmark_meta", {})
    meta["steps"] = steps[-1]
    meta["n_series_samples"] = len(series)
    return artifact


'''
    anchor = "def write_artifact(artifact: dict[str, Any], path: str | Path) -> None:"
    if anchor not in original:
        raise ValueError("write_artifact anchor not found")
    patched = original.replace(anchor, helper + anchor, 1)
    export_anchor = '    "run_suboff_wallmodel_les",\n'
    if export_anchor not in patched:
        raise ValueError("runner __all__ anchor not found")
    return patched.replace(
        export_anchor,
        export_anchor + '    "recompute_merged_artifact_summary",\n',
        1,
    )


def _patched_driver_source(original: str) -> str:
    if "artifact = recompute_merged_artifact_summary(artifact)" in original:
        raise ValueError("driver already contains the X156 repair")
    import_anchor = "        SuboffWallModelLesConfig,\n"
    if import_anchor not in original:
        raise ValueError("driver import anchor not found")
    patched = original.replace(
        import_anchor,
        import_anchor + "        recompute_merged_artifact_summary,\n",
        1,
    )
    call_anchor = '    artifact["benchmark_meta"] = meta\n'
    if call_anchor not in patched:
        raise ValueError("driver merge anchor not found")
    return patched.replace(
        call_anchor,
        call_anchor + "    artifact = recompute_merged_artifact_summary(artifact)\n",
        1,
    )


def minimal_patch_text(repo_root: Path | None = None) -> str:
    """Return an apply-able two-file unified diff for the minimal repair."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    chunks = []
    for rel, transform in (
        (RUNNER_REL, _patched_runner_source),
        (DRIVER_REL, _patched_driver_source),
    ):
        original = (root / rel).read_text(encoding="utf-8")
        patched = transform(original)
        chunks.append(
            "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    patched.splitlines(keepends=True),
                    fromfile=f"a/{rel.as_posix()}",
                    tofile=f"b/{rel.as_posix()}",
                )
            )
        )
    return "".join(chunks)

def source_findings() -> dict[str, Any]:
    driver = (REPO_ROOT / DRIVER_REL).read_text(encoding="utf-8")
    runner = (REPO_ROOT / RUNNER_REL).read_text(encoding="utf-8")
    merge_anchor = 'artifact["ct_time_series"] = list(prev_series) + list(artifact["ct_time_series"])'
    summary_anchor = "ct_cv = sum(e[\"ct_cv\"] for e in ct_time_series) / max(len(ct_time_series), 1)"
    return {
        "driver_sha256": hashlib.sha256(driver.encode("utf-8")).hexdigest(),
        "runner_sha256": hashlib.sha256(runner.encode("utf-8")).hexdigest(),
        "driver_merges_series_after_solver_return": merge_anchor in driver,
        "driver_recomputes_result_after_merge": "recompute_summary(" in driver
        or "repair_artifact(" in driver,
        "runner_computes_summary_before_return": summary_anchor in runner,
        "driver_merge_line": driver[: driver.index(merge_anchor)].count("\n") + 1
        if merge_anchor in driver
        else None,
        "runner_summary_line": runner[: runner.index(summary_anchor)].count("\n") + 1
        if summary_anchor in runner
        else None,
    }


def build_evidence(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    artifact = load_json(root / ARTIFACT_REL)
    analysis = analyze_artifact(artifact)
    analysis["source"] = source_findings()
    analysis["minimal_patch"] = minimal_patch_text(root)
    try:
        commit = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", str(ARTIFACT_REL)],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    analysis["source_commit"] = commit
    analysis["validation"] = {
        "original_errors": validate_artifact(artifact),
        "repaired_errors": validate_artifact(repair_artifact(artifact)),
    }
    analysis["disposition"] = "request_changes_to_chunk_merge_summary"
    return analysis


def render_markdown(evidence: dict[str, Any]) -> str:
    verification_path = REPO_ROOT / "docs/suboff_accuracy/X156_verification.json"
    verification = load_json(verification_path) if verification_path.exists() else None
    stored = evidence["stored"]
    defect = evidence["defect"]
    repair = evidence["repair_preview"]
    windows = evidence["windows"]
    source = evidence["source"]
    lines = [
        "# X156 - S0-A5 chunk-merge summary provenance audit",
        "",
        "## Scope",
        "",
        "Read-only reconstruction of the archived S0-A5 force history and the benchmark merge path. "
        "No solver step, remote job, or physical accuracy claim is made.",
        "",
        "## Reproduction",
        "",
        "| quantity | stored / reproduced value | matching window |",
        "|---|---:|---|",
        f"| `Ct_cv` | {stored['Ct_cv']:.17g} | {', '.join(evidence['provenance_matches']['Ct_cv']) or 'none'} |",
        f"| `Ct_fric` | {stored['Ct_fric']:.17g} | {', '.join(evidence['provenance_matches']['Ct_fric']) or 'none'} |",
        f"| `Ct_wall_total` | {stored['Ct_wall_total']:.17g} | {', '.join(evidence['provenance_matches']['Ct_wall_total']) or 'none'} |",
        f"| `reference_error_pct` | {stored['reference_error_pct']:.17g} | {', '.join(evidence['provenance_matches']['reference_error_pct']) or 'none'} |",
        f"| error implied by stored `Ct_cv` | {stored['implied_reference_error_pct_from_Ct_cv']:.17g} | n/a |",
        f"| full-series `Ct_cv` | {defect['full_series_mean']:.17g} | full_series |",
        f"| post-warmup `Ct_cv` | {defect['post_warmup_mean']:.17g} | post_warmup |",
        "",
        "The stored result is field-wise mixed: `Ct_cv` comes from the final 300-step block, while "
        "`Ct_fric`, `Ct_wall_total`, `reference_error_pct`, stationarity, and `steps_completed` come "
        "from block 3. The recorded error therefore does not correspond to the recorded `Ct_cv`.",
        "",
        "## Root cause",
        "",
        f"The solver computes its summary before returning (`src/tensorlbm/suboff_wallmodel_les_runner.py:{source['runner_summary_line']}`). "
        f"The driver later appends the previous series (`benchmarks/LBM-SUBOFF-BENCH/solver_run.py:{source['driver_merge_line']}`) "
        "but does not recompute the result. The archived S0-A5 artifact also contains a manual merge, "
        "which mixed fields from blocks 3 and 4.",
        "",
        "## Repair proposal",
        "",
        "After any series merge, recompute `Ct_fric`, `Ct_cv`, `Ct_wall_total`, "
        "`reference_error_pct`, `observer_difference_pct`, `drag_stationarity`, `finite`, and "
        "`steps_completed` from the merged series; set `configuration.steps` and "
        "`benchmark_meta.steps` to the final step. Preserve non-derivable wall diagnostics and mark "
        "them as inherited rather than silently treating them as merged summaries.",
        "",
        f"The in-memory repaired artifact has `Ct_cv={repair['summary']['Ct_cv']:.17g}`, "
        f"`reference_error_pct={repair['summary']['reference_error_pct']:.17g}`, "
        f"`steps_completed={repair['summary']['steps_completed']}`, and "
        f"`stationarity.sample_count={repair['summary']['drag_stationarity']['sample_count']}`. "
        f"Maximum relative difference versus independent recomputation is "
        f"{repair['max_relative_diff_vs_independent_recompute']:.3e}.",
        "",
        "The independent benchmark post-warmup value remains "
        f"`{windows['post_warmup']['ct_cv']:.17g}`; repairing artifact provenance does not change the "
        "already recomputed benchmark primary value.",
        "",
        "## Minimal repair diff",
        "",
        "```diff",
        evidence["minimal_patch"].rstrip(),
        "```",
        "",
        "## Severity-ranked findings",
        "",
        "1. **High / blocking:** stored `Ct_cv` and `reference_error_pct` have different block provenance.",
        "2. **High / blocking:** stationarity and step count describe block 3 while the series contains 1200 steps.",
        "3. **Medium:** the production merge path permits stale summaries after append and does not validate run identity or step continuity.",
        "",
        "## Checks and limits",
        "",
        "- Original artifact violations and repaired-artifact violations are recorded in the JSON evidence.",
        *(
            [
                f"- Targeted and related regression: **{verification['pytest']['passed']} passed**, "
                f"{verification['pytest']['failed']} failed, {verification['pytest']['skipped']} skipped; "
                f"pytest rc={verification['pytest']['rc']}.",
                f"- Real-defect `--check` rc={verification['defect_check']['rc']} (expected 1); "
                f"`--check-evidence` rc={verification['evidence_check']['rc']}.",
            ]
            if verification
            else []
        ),
        "- No solver run, grid study, remote compute, stationarity-based physical acceptance, or experimental error judgment was performed.",
        "- Same-executor review; independent review remains pending.",
        "- Disposition: **request changes** before the archived summary is reused in an error budget.",
        "",
    ]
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
    saved_json = json.dumps(saved, ensure_ascii=False, sort_keys=True)
    fresh_json = json.dumps(fresh, ensure_ascii=False, sort_keys=True)
    return saved_json == fresh_json and (root / MARKDOWN_REL).read_text(encoding="utf-8") == render_markdown(fresh)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 when the real defect is reproduced")
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check-evidence", action="store_true", help="verify committed evidence reproduces")
    args = parser.parse_args(argv)
    if args.write:
        evidence = write_evidence()
        print(json.dumps({"written": [str(EVIDENCE_REL), str(MARKDOWN_REL)], "defect": evidence["defect"]}, ensure_ascii=False))
        return 0
    if args.check_evidence:
        ok = check_evidence()
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    evidence = build_evidence()
    reproduced = (
        evidence["defect"]["mixed_Ct_cv_and_error_provenance"]
        and evidence["defect"]["stored_Ct_cv_is_trailing_300"]
        and evidence["defect"]["stored_error_is_block_3"]
        and evidence["stored"]["reference_error_matches_Ct_cv"] is False
    )
    print(json.dumps({"defect_reproduced": reproduced, "stored": evidence["stored"], "defect": evidence["defect"]}, ensure_ascii=False))
    return 1 if reproduced else 0


if __name__ == "__main__":
    raise SystemExit(main())
