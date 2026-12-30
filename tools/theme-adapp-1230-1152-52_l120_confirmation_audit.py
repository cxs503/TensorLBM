#!/usr/bin/env python3
"""Independent audit of the L=120 sharded-AD confirmation-window selector.

The audited ledger says that it minimises AD seconds per step among groups whose
maximum feasible window is at least 20.  Its implementation instead considers
every group with any feasible window.  This tool recomputes the ledger from the
archived raw records, reproduces the resulting false recommendation, and provides
a fail-closed checker plus a corrected artifact in which no confirmation path is
reported when no group can sustain the required window.

This is an evidence and selection-semantics audit.  It does not make a physical
resistance-accuracy or engineering-availability claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

SCHEMA = "tensorlbm.adapp-x183-l120-confirmation-audit/v1"
TASK_KEY = "theme-adapp-1230-1152-52"
AUDITED_TASK_KEY = "theme-adapp-1229-2337-19"
AUDITED_SCHEMA = "tensorlbm.adapp-l120-path-recompute/v1"
GIB = float(2**30)
L120_SOURCES = tuple(
    f"docs/evidence/ad_shard1/runs_p1{suffix}.json" for suffix in ("p", "q", "r", "s", "t", "u")
)
AUDIT_RESULTS = "docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json"
T02_RESULTS = "docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json"
AUDITED_TOOL = "tools/theme-adapp-1229-2337-19_l120_path_recompute.py"
AUDITED_RESULTS = "docs/theme-adapp-1229-2337-19/theme-adapp-1229-2337-19_results.json"
WINDOW_GRID = (1, 2, 4, 8, 16, 20, 40, 80, 160, 200, 400, 800, 1600, 2000)
MEMORY_CAPS_GIB = (6.0, 8.0, 12.0)
MIN_CONFIRMATION_WINDOW = 20
CROSS_VALIDATION_WINDOWS = (20, 200, 2000)
CROSS_VALIDATION_TOL = 1.0e-9
RECOMPUTE_TOL = 1.0e-12
SELECTION_RULE = (
    "minimize AD seconds per step among groups with max feasible window >= 20; "
    "if none, cheapest_path is null; the corrected RSS uses the SUBOFF per-step model"
)


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(repo_root: Path, relative_path: str | None = None) -> str:
    command = ["git", "rev-parse", "HEAD"]
    if relative_path is not None:
        command = ["git", "log", "-1", "--format=%H", "--", relative_path]
    completed = subprocess.run(command, cwd=repo_root, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _rel(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else float("inf")
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _all_finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    return True


def _values_equal(actual: Any, expected: Any, tolerance: float = RECOMPUTE_TOL) -> bool:
    if expected is None or isinstance(expected, (str, bool)):
        return actual == expected and type(actual) is type(expected)
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return _finite_number(actual) and _rel(float(actual), expected) <= tolerance
    return actual == expected


def load_archived_records(repo_root: Path) -> list[dict[str, Any]]:
    """Load and validate the 20 raw L=120 records without using the audited tool."""
    records: list[dict[str, Any]] = []
    for source in L120_SOURCES:
        path = repo_root / source
        raw = _load_json(path)
        if not isinstance(raw, list):
            raise ValueError(f"{source}: expected a list")
        for index, row in enumerate(raw):
            grid = [int(value) for value in row["grid"]]
            total_cells = math.prod(grid)
            world = int(row["world_size"])
            steps = int(row["steps"])
            if len(grid) != 3 or total_cells <= 0 or world <= 0 or total_cells % world:
                raise ValueError(f"{source}#{index}: invalid grid or world size")
            ad_s = float(row["ad_s"])
            ad_fwd_s = float(row["ad_fwd_s"])
            ad_bwd_s = float(row["ad_bwd_s"])
            rss_mb = float(row["peak_rss_mb_max"])
            if steps <= 0 or min(ad_s, ad_fwd_s, ad_bwd_s, rss_mb) <= 0.0:
                raise ValueError(f"{source}#{index}: non-positive measurement")
            if not all(math.isfinite(value) for value in (ad_s, ad_fwd_s, ad_bwd_s, rss_mb)):
                raise ValueError(f"{source}#{index}: non-finite measurement")
            if float(row["L"]) != 120.0:
                raise ValueError(f"{source}#{index}: expected L=120")
            records.append(
                {
                    "source": source,
                    "index": index,
                    "tag": str(row["tag"]),
                    "L": 120.0,
                    "form": str(row["form"]),
                    "steps": steps,
                    "world_size": world,
                    "threads": int(row["threads"]),
                    "sdf_dtype": str(row["sdf_dtype"]),
                    "dtype": str(row["dtype"]),
                    "checkpoint": bool(row["checkpoint"]),
                    "grid": grid,
                    "total_cells": total_cells,
                    "cells_per_rank": total_cells // world,
                    "ad_s": ad_s,
                    "ad_fwd_s": ad_fwd_s,
                    "ad_bwd_s": ad_bwd_s,
                    "ad_step_s": ad_s / steps,
                    "ad_fwd_step_s": ad_fwd_s / steps,
                    "ad_bwd_step_s": ad_bwd_s / steps,
                    "peak_rss_mb_max": rss_mb,
                    "per_rank_rss_gib": rss_mb / 1024.0,
                }
            )
    return records


def _group_key(record: dict[str, Any]) -> str:
    return (
        f"{record['form']}|W{record['steps']}|r{record['world_size']}"
        f"|t{record['threads']}|sdf{record['sdf_dtype']}"
    )


def group_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        buckets.setdefault(_group_key(record), []).append(record)
    groups: list[dict[str, Any]] = []
    for key in sorted(buckets):
        rows = buckets[key]
        first = rows[0]
        groups.append(
            {
                "key": key,
                "form": first["form"],
                "steps": first["steps"],
                "world_size": first["world_size"],
                "threads": first["threads"],
                "sdf_dtype": first["sdf_dtype"],
                "dtype": first["dtype"],
                "checkpoint": first["checkpoint"],
                "grid": first["grid"],
                "total_cells": first["total_cells"],
                "cells_per_rank": first["cells_per_rank"],
                "n_records": len(rows),
                "tags": [row["tag"] for row in rows],
                "source_pointers": [f"{row['source']}#/{row['index']}" for row in rows],
                "ad_step_s_median": statistics.median(row["ad_step_s"] for row in rows),
                "ad_fwd_step_s_median": statistics.median(row["ad_fwd_step_s"] for row in rows),
                "ad_bwd_step_s_median": statistics.median(row["ad_bwd_step_s"] for row in rows),
                "per_rank_rss_gib_median": statistics.median(row["per_rank_rss_gib"] for row in rows),
            }
        )
    return groups


def load_model(repo_root: Path) -> dict[str, Any]:
    audit = _load_json(repo_root / AUDIT_RESULTS)
    raw = audit["suboff_per_step_saved_bytes_model"]
    fixed = float(raw["fixed_bytes_per_step"])
    slope = float(raw["bytes_per_cell_per_step"])
    if not math.isfinite(fixed) or not math.isfinite(slope) or slope <= 0.0:
        raise ValueError("invalid corrected saved-byte model")
    return {
        "fixed_bytes_per_step": fixed,
        "bytes_per_cell_per_step": slope,
        "r2": float(raw.get("r2", float("nan"))),
        "max_relative_residual": float(raw.get("max_relative_residual", float("nan"))),
        "source": AUDIT_RESULTS,
    }


def load_backward_ratio(repo_root: Path) -> float:
    t02 = _load_json(repo_root / T02_RESULTS)
    ratio = float(t02["calibration_summary"]["median_backward_time_ratio"])
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("invalid backward-time ratio")
    return ratio


def corrected_rss_gib(group: dict[str, Any], window: int, model: dict[str, Any]) -> float:
    per_step_bytes = (
        model["fixed_bytes_per_step"] + model["bytes_per_cell_per_step"] * group["cells_per_rank"]
    )
    return group["per_rank_rss_gib_median"] + per_step_bytes * (window - group["steps"]) / GIB


def build_analysis(
    groups: list[dict[str, Any]], model: dict[str, Any], backward_ratio: float
) -> list[dict[str, Any]]:
    analysis: list[dict[str, Any]] = []
    for group in groups:
        rss_rows = []
        for window in WINDOW_GRID:
            rss_rows.append(
                {
                    "window": window,
                    "corrected_rss_gib": corrected_rss_gib(group, window, model),
                    "below_measured_window": window < group["steps"],
                }
            )
        w_max: dict[str, int | None] = {}
        for cap in MEMORY_CAPS_GIB:
            feasible = [row["window"] for row in rss_rows if row["corrected_rss_gib"] <= cap]
            w_max[str(cap)] = max(feasible) if feasible else None
        analysis.append(
            {
                "key": group["key"],
                "form": group["form"],
                "measured_steps": group["steps"],
                "world_size": group["world_size"],
                "threads": group["threads"],
                "sdf_dtype": group["sdf_dtype"],
                "cells_per_rank": group["cells_per_rank"],
                "n_records": group["n_records"],
                "ad_step_s_exact": group["ad_step_s_median"],
                "ad_step_s_split_bf16": (
                    group["ad_fwd_step_s_median"] + group["ad_bwd_step_s_median"] * backward_ratio
                ),
                "measured_per_rank_rss_gib": group["per_rank_rss_gib_median"],
                "corrected_rss_grid": rss_rows,
                "max_feasible_window": w_max,
            }
        )
    return analysis


def _rss_at_window(group: dict[str, Any], window: int | None) -> float | None:
    if window is None:
        return None
    for row in group["corrected_rss_grid"]:
        if row["window"] == window:
            return row["corrected_rss_gib"]
    return None


def strict_recommendation(analysis: list[dict[str, Any]], cap_gib: float) -> dict[str, Any]:
    """Select only among groups that can sustain the confirmation window."""
    eligible = [
        row for row in analysis if (row["max_feasible_window"].get(str(cap_gib)) or 0) >= MIN_CONFIRMATION_WINDOW
    ]
    if not eligible:
        return {
            "cap_gib_per_rank": cap_gib,
            "cheapest_path": None,
            "cheapest_form": None,
            "ad_step_s": None,
            "measured_per_rank_rss_gib": None,
            "max_feasible_window": None,
            "corrected_rss_at_wmax_gib": None,
            "n_candidates": 0,
            "confirmation_window_feasible": False,
            "n_groups_with_confirmation_window": 0,
        }
    candidates = []
    for row in eligible:
        exact = float(row["ad_step_s_exact"])
        split = float(row["ad_step_s_split_bf16"])
        step = min(exact, split)
        form = "exact" if exact <= split else "split_bf16"
        candidates.append((step, float(row["measured_per_rank_rss_gib"]), row["key"], row, form))
    step, rss, key, row, form = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    w_max = row["max_feasible_window"][str(cap_gib)]
    return {
        "cap_gib_per_rank": cap_gib,
        "cheapest_path": key,
        "cheapest_form": form,
        "ad_step_s": step,
        "measured_per_rank_rss_gib": rss,
        "max_feasible_window": w_max,
        "corrected_rss_at_wmax_gib": _rss_at_window(row, w_max),
        "n_candidates": len(eligible),
        "confirmation_window_feasible": True,
        "n_groups_with_confirmation_window": len(eligible),
    }


def recompute(repo_root: Path) -> dict[str, Any]:
    records = load_archived_records(repo_root)
    groups = group_records(records)
    model = load_model(repo_root)
    backward_ratio = load_backward_ratio(repo_root)
    analysis = build_analysis(groups, model, backward_ratio)
    recommendations = [strict_recommendation(analysis, cap) for cap in MEMORY_CAPS_GIB]
    sources = list(L120_SOURCES) + [AUDIT_RESULTS, T02_RESULTS]
    return {
        "records": records,
        "groups": groups,
        "model": model,
        "backward_time_ratio": backward_ratio,
        "analysis": analysis,
        "recommendations": recommendations,
        "source_sha256": {source: _sha256(repo_root / source) for source in sources},
    }


def cross_validate(repo_root: Path, analysis: list[dict[str, Any]]) -> dict[str, Any]:
    audit = _load_json(repo_root / AUDIT_RESULTS)
    by_key = {row["key"]: row for row in analysis}
    checks: list[dict[str, Any]] = []
    for raw in audit["corrected_extrapolation"]:
        group = by_key[raw["group_key"]]
        window = int(raw["window"])
        if window not in CROSS_VALIDATION_WINDOWS:
            continue
        actual = _rss_at_window(group, window)
        expected = float(raw["corrected_estimated_per_rank_rss_gib"])
        rel = _rel(float(actual), expected)
        checks.append(
            {
                "group_key": raw["group_key"],
                "window": window,
                "my_rss_gib": actual,
                "audit_rss_gib": expected,
                "relative_difference": rel,
                "within_tolerance": rel <= CROSS_VALIDATION_TOL,
            }
        )
    max_rel = max((row["relative_difference"] for row in checks), default=float("inf"))
    return {
        "n_checked": len(checks),
        "max_relative_difference": max_rel,
        "tolerance": CROSS_VALIDATION_TOL,
        "pass": bool(checks) and max_rel <= CROSS_VALIDATION_TOL,
        "checks": checks,
    }


def compare_groups(actual: Any, expected: list[dict[str, Any]]) -> tuple[bool, float, list[str]]:
    if not isinstance(actual, list):
        return False, float("inf"), ["groups is not a list"]
    actual_map = {row.get("key"): row for row in actual if isinstance(row, dict)}
    expected_map = {row["key"]: row for row in expected}
    mismatches: list[str] = []
    max_rel = 0.0
    if set(actual_map) != set(expected_map):
        mismatches.append("group key set differs")
    for key in sorted(set(actual_map) & set(expected_map)):
        got = actual_map[key]
        want = expected_map[key]
        for field in (
            "form",
            "measured_steps",
            "world_size",
            "threads",
            "sdf_dtype",
            "cells_per_rank",
            "n_records",
            "ad_step_s_exact",
            "ad_step_s_split_bf16",
            "measured_per_rank_rss_gib",
        ):
            if not _values_equal(got.get(field), want[field]):
                mismatches.append(f"{key}.{field}")
        got_grid = got.get("corrected_rss_grid")
        want_grid = want["corrected_rss_grid"]
        if not isinstance(got_grid, list) or len(got_grid) != len(want_grid):
            mismatches.append(f"{key}.corrected_rss_grid.length")
        else:
            for got_row, want_row in zip(got_grid, want_grid):
                if got_row.get("window") != want_row["window"]:
                    mismatches.append(f"{key}.window")
                value = got_row.get("corrected_rss_gib")
                if not _finite_number(value):
                    mismatches.append(f"{key}.rss.nonfinite")
                else:
                    rel = _rel(float(value), float(want_row["corrected_rss_gib"]))
                    max_rel = max(max_rel, rel)
                    if rel > RECOMPUTE_TOL:
                        mismatches.append(f"{key}.rss.{want_row['window']}")
                if got_row.get("below_measured_window") is not want_row["below_measured_window"]:
                    mismatches.append(f"{key}.below_measured_window.{want_row['window']}")
        got_wmax = got.get("max_feasible_window")
        want_wmax = want["max_feasible_window"]
        if not isinstance(got_wmax, dict) or set(got_wmax) != set(want_wmax):
            mismatches.append(f"{key}.max_feasible_window.keys")
        else:
            for cap, value in want_wmax.items():
                if got_wmax.get(cap) != value:
                    mismatches.append(f"{key}.max_feasible_window.{cap}")
    return not mismatches, max_rel, mismatches


def compare_recommendations(actual: Any, expected: list[dict[str, Any]]) -> tuple[bool, float, list[str]]:
    if not isinstance(actual, list):
        return False, float("inf"), ["caps is not a list"]
    actual_map: dict[float, dict[str, Any]] = {}
    for row in actual:
        if not isinstance(row, dict) or not _finite_number(row.get("cap_gib_per_rank")):
            return False, float("inf"), ["invalid cap row"]
        actual_map[float(row["cap_gib_per_rank"])] = row
    expected_map = {float(row["cap_gib_per_rank"]): row for row in expected}
    mismatches: list[str] = []
    max_rel = 0.0
    if set(actual_map) != set(expected_map):
        mismatches.append("cap set differs")
    for cap in sorted(set(actual_map) & set(expected_map)):
        got = actual_map[cap]
        want = expected_map[cap]
        for field, value in want.items():
            if not _values_equal(got.get(field), value):
                mismatches.append(f"cap.{cap}.{field}")
            if isinstance(value, float) and _finite_number(got.get(field)):
                max_rel = max(max_rel, _rel(float(got[field]), value))
    return not mismatches, max_rel, mismatches


def check_results(
    results: Any, repo_root: Path, expected: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Fail closed unless the artifact matches an independent recomputation."""
    expected = expected or recompute(repo_root)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    if not isinstance(results, dict):
        return {
            "checks": {"object": False},
            "passed": 0,
            "total": 1,
            "pass": False,
            "details": {"error": "results is not an object"},
        }
    checks["schema_correct"] = results.get("schema") == AUDITED_SCHEMA
    checks["task_key_correct"] = results.get("task_key") == AUDITED_TASK_KEY
    checks["finite_numbers"] = _all_finite(results)
    checks["source_hashes_match"] = results.get("source_sha256") == expected["source_sha256"]
    checks["record_count"] = results.get("l120_record_count") == len(expected["records"])
    checks["group_count"] = results.get("l120_group_count") == len(expected["analysis"])
    checks["model_matches"] = _values_equal(results.get("corrected_model"), expected["model"])
    checks["backward_ratio_matches"] = _values_equal(
        results.get("backward_time_ratio"), expected["backward_time_ratio"]
    )
    config = results.get("config", {})
    checks["config_matches"] = (
        isinstance(config, dict)
        and config.get("window_grid") == list(WINDOW_GRID)
        and config.get("memory_caps_gib_per_rank") == list(MEMORY_CAPS_GIB)
        and config.get("min_confirmation_window") == MIN_CONFIRMATION_WINDOW
        and config.get("l120_sources") == list(L120_SOURCES)
        and config.get("audit_results") == AUDIT_RESULTS
        and config.get("t02_results") == T02_RESULTS
    )
    group_ok, group_rel, group_mismatches = compare_groups(results.get("groups"), expected["analysis"])
    checks["groups_recompute"] = group_ok
    details["groups_max_relative_difference"] = group_rel
    details["group_mismatches"] = group_mismatches[:20]
    expected_cross = cross_validate(repo_root, expected["analysis"])
    got_cross = results.get("cross_validation", {})
    checks["cross_validation_recompute"] = (
        isinstance(got_cross, dict)
        and got_cross.get("n_checked") == expected_cross["n_checked"]
        and _values_equal(
            got_cross.get("max_relative_difference"), expected_cross["max_relative_difference"]
        )
        and got_cross.get("pass") is True
        and expected_cross["pass"] is True
    )
    recommendation = results.get("corrected_recommendation", {})
    checks["selection_rule"] = recommendation.get("selection_rule") == SELECTION_RULE
    rec_ok, rec_rel, rec_mismatches = compare_recommendations(
        recommendation.get("caps"), expected["recommendations"]
    )
    checks["recommendation_recompute"] = rec_ok
    details["recommendation_max_relative_difference"] = rec_rel
    details["recommendation_mismatches"] = rec_mismatches[:20]
    passed = sum(bool(value) for value in checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "total": len(checks),
        "pass": all(checks.values()),
        "details": details,
    }


def build_corrected_results(repo_root: Path, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    expected = expected or recompute(repo_root)
    corrected = copy.deepcopy(_load_json(repo_root / AUDITED_RESULTS))
    corrected["groups"] = copy.deepcopy(expected["analysis"])
    corrected["corrected_recommendation"] = {
        "caps": copy.deepcopy(expected["recommendations"]),
        "selection_rule": SELECTION_RULE,
    }
    corrected["x183_audit"] = {
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "audited_tool_commit": _git_commit(repo_root, AUDITED_TOOL),
        "audited_tool_sha256": _sha256(repo_root / AUDITED_TOOL),
        "audited_results_sha256": _sha256(repo_root / AUDITED_RESULTS),
        "finding": (
            "The audited selector reports a cheapest path from groups that cannot sustain "
            "the 20-step confirmation window. No group is confirmation-feasible at 6/8/12 GiB."
        ),
        "severity": "high",
        "disposition": "request changes to the audited selector; use null confirmation paths here",
        "independence_limitations": (
            "Independent recomputation by the same executor; no cross-model review and no new "
            "L=120 solver run were performed."
        ),
        "checks_not_run": [
            "new L=120 solver execution",
            "physical C_T accuracy assessment",
            "cross-model independent review",
        ],
    }
    return corrected


def _load_audited_module(repo_root: Path) -> Any:
    path = repo_root / AUDITED_TOOL
    spec = importlib.util.spec_from_file_location("x183_audited_l120_tool", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load audited tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _safe_old_check(module: Any, results: dict[str, Any]) -> dict[str, Any]:
    try:
        verdict = module.check_results(results)
        return {"pass": bool(verdict.get("pass")), "verdict": verdict}
    except Exception as exc:  # adversarial inputs may expose unchecked assumptions
        return {"pass": False, "error": f"{type(exc).__name__}: {exc}"}


def _mutation_selection_rule(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["selection_rule"] = "minimize among any feasible window"


def _mutation_confirmation_flag(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["confirmation_window_feasible"] = True


def _mutation_group_count(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["n_groups_with_confirmation_window"] = 1


def _mutation_candidate_count(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["n_candidates"] = 10


def _mutation_form(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["cheapest_form"] = "exact"


def _mutation_step(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["ad_step_s"] = 1.0


def _mutation_rss(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["measured_per_rank_rss_gib"] = 1.0


def _mutation_wmax(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["max_feasible_window"] = 20


def _mutation_rss_at_wmax(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["corrected_rss_at_wmax_gib"] = 1.0


def _mutation_infeasible_path(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"][0]["cheapest_path"] = results["groups"][0]["key"]


def _mutation_source_hash(results: dict[str, Any]) -> None:
    key = sorted(results["source_sha256"])[0]
    results["source_sha256"][key] = "0" * 64


def _mutation_model_slope(results: dict[str, Any]) -> None:
    results["corrected_model"]["bytes_per_cell_per_step"] *= 2.0


def _mutation_backward_ratio(results: dict[str, Any]) -> None:
    results["backward_time_ratio"] *= 2.0


def _mutation_group_record_count(results: dict[str, Any]) -> None:
    results["groups"][0]["n_records"] += 1


def _mutation_below_flag(results: dict[str, Any]) -> None:
    row = results["groups"][0]["corrected_rss_grid"][0]
    row["below_measured_window"] = not row["below_measured_window"]


def _mutation_group_step(results: dict[str, Any]) -> None:
    results["groups"][0]["ad_step_s_exact"] *= 2.0


def _mutation_cross_validation_detail(results: dict[str, Any]) -> None:
    results["cross_validation"]["max_relative_difference"] = 0.5


def _mutation_config(results: dict[str, Any]) -> None:
    results["config"]["window_grid"] = [1, 20]


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("selection_rule_any_window", _mutation_selection_rule),
    ("false_confirmation_flag", _mutation_confirmation_flag),
    ("false_group_count", _mutation_group_count),
    ("false_candidate_count", _mutation_candidate_count),
    ("wrong_form", _mutation_form),
    ("wrong_step", _mutation_step),
    ("wrong_rss", _mutation_rss),
    ("wrong_wmax", _mutation_wmax),
    ("wrong_rss_at_wmax", _mutation_rss_at_wmax),
    ("infeasible_path", _mutation_infeasible_path),
    ("source_hash", _mutation_source_hash),
    ("model_slope", _mutation_model_slope),
    ("backward_ratio", _mutation_backward_ratio),
    ("group_record_count", _mutation_group_record_count),
    ("below_flag", _mutation_below_flag),
    ("group_step", _mutation_group_step),
    ("cross_validation_detail", _mutation_cross_validation_detail),
    ("config_window_grid", _mutation_config),
)


def _control_reversed_caps(results: dict[str, Any]) -> None:
    results["corrected_recommendation"]["caps"].reverse()


def _control_reversed_groups(results: dict[str, Any]) -> None:
    results["groups"].reverse()


def _control_extra_metadata(results: dict[str, Any]) -> None:
    results["x183_reviewer_note"] = "ordering and extra non-semantic metadata are allowed"


def _control_reversed_sources(results: dict[str, Any]) -> None:
    results["source_sha256"] = dict(reversed(list(results["source_sha256"].items())))


CONTROLS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("reversed_caps", _control_reversed_caps),
    ("reversed_groups", _control_reversed_groups),
    ("extra_metadata", _control_extra_metadata),
    ("reversed_sources", _control_reversed_sources),
)


def build_audit_report(
    repo_root: Path, corrected: dict[str, Any], expected: dict[str, Any] | None = None
) -> dict[str, Any]:
    expected = expected or recompute(repo_root)
    original = _load_json(repo_root / AUDITED_RESULTS)
    old_module = _load_audited_module(repo_root)
    old_original = _safe_old_check(old_module, original)
    strict_original = check_results(original, repo_root, expected)
    group_ok, group_rel, _ = compare_groups(original.get("groups"), expected["analysis"])
    defect_rows = []
    for cap_row in original["corrected_recommendation"]["caps"]:
        cap = float(cap_row["cap_gib_per_rank"])
        selected = next(
            (row for row in expected["analysis"] if row["key"] == cap_row.get("cheapest_path")), None
        )
        eligible = [
            row
            for row in expected["analysis"]
            if (row["max_feasible_window"].get(str(cap)) or 0) >= MIN_CONFIRMATION_WINDOW
        ]
        defect_rows.append(
            {
                "cap_gib_per_rank": cap,
                "audited_selected_path": cap_row.get("cheapest_path"),
                "audited_selected_wmax": None if selected is None else selected["max_feasible_window"][str(cap)],
                "audited_confirmation_flag": cap_row.get("confirmation_window_feasible"),
                "independent_eligible_group_count": len(eligible),
                "strict_selected_path": None,
                "defect": bool(selected is not None and (selected["max_feasible_window"][str(cap)] or 0) < MIN_CONFIRMATION_WINDOW),
            }
        )
    mutation_rows = []
    for name, mutate in MUTATIONS:
        candidate = copy.deepcopy(corrected)
        mutate(candidate)
        old = _safe_old_check(old_module, candidate)
        strict = check_results(candidate, repo_root, expected)
        mutation_rows.append(
            {
                "name": name,
                "old_checker_pass": old["pass"],
                "strict_checker_pass": strict["pass"],
                "old_error": old.get("error"),
                "strict_failed_checks": [key for key, value in strict["checks"].items() if not value],
            }
        )
    control_rows = []
    for name, mutate in CONTROLS:
        candidate = copy.deepcopy(corrected)
        mutate(candidate)
        strict = check_results(candidate, repo_root, expected)
        control_rows.append({"name": name, "strict_checker_pass": strict["pass"]})
    corrected_check = check_results(corrected, repo_root, expected)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "audited_tool_commit": _git_commit(repo_root, AUDITED_TOOL),
        "audited_tool_sha256": _sha256(repo_root / AUDITED_TOOL),
        "audited_results_sha256": _sha256(repo_root / AUDITED_RESULTS),
        "source_sha256": expected["source_sha256"],
        "scope": {
            "raw_records": len(expected["records"]),
            "groups": len(expected["analysis"]),
            "rss_points": len(expected["analysis"]) * len(WINDOW_GRID),
            "memory_caps_gib_per_rank": list(MEMORY_CAPS_GIB),
            "min_confirmation_window": MIN_CONFIRMATION_WINDOW,
        },
        "independent_recomputation": {
            "archived_groups_match": group_ok,
            "max_relative_difference": group_rel,
            "tolerance": RECOMPUTE_TOL,
            "cross_validation": cross_validate(repo_root, expected["analysis"]),
        },
        "defect_reproduction": {
            "old_checker_pass": old_original["pass"],
            "old_checker_verdict": old_original.get("verdict"),
            "strict_checker_pass": strict_original["pass"],
            "strict_failed_checks": [key for key, value in strict_original["checks"].items() if not value],
            "rows": defect_rows,
            "false_recommendation_count": sum(row["defect"] for row in defect_rows),
        },
        "mutation_suite": {
            "predeclared": len(MUTATIONS),
            "old_false_accepts": sum(row["old_checker_pass"] and not row["strict_checker_pass"] for row in mutation_rows),
            "strict_rejects": sum(not row["strict_checker_pass"] for row in mutation_rows),
            "rows": mutation_rows,
        },
        "legal_controls": {
            "total": len(CONTROLS),
            "strict_accepts": sum(row["strict_checker_pass"] for row in control_rows),
            "rows": control_rows,
        },
        "corrected_artifact_check": corrected_check,
        "severity": "high",
        "disposition": "request changes",
        "overstated_claims": [
            "The audited selection_rule claims a >=20-step eligibility constraint that the implementation does not enforce.",
            "The audited cheapest_path is a fastest micro-window path, not a cheapest confirmation path.",
        ],
        "independence_limitations": (
            "The same executor independently reconstructed the formulas and raw-record aggregation, but is not a "
            "different model or reviewer. No new L=120 solver run was made."
        ),
        "checks_not_run": [
            "new L=120 solver execution",
            "physical C_T accuracy assessment",
            "cross-model independent review",
        ],
        "resource_usage": {"remote_jobs": 0, "gpu_jobs": 0},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--check", action="store_true", help="strictly check an existing results JSON")
    parser.add_argument("--results", type=Path, default=None, help="results JSON for --check")
    parser.add_argument("--output", type=Path, default=None, help="write corrected results JSON")
    parser.add_argument("--audit-output", type=Path, default=None, help="write audit report JSON")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    if args.check:
        if args.results is None:
            parser.error("--check requires --results")
        verdict = check_results(_load_json(args.results), repo_root)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["pass"] else 1
    expected = recompute(repo_root)
    corrected = build_corrected_results(repo_root, expected)
    report = build_audit_report(repo_root, corrected, expected)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(corrected, indent=2) + "\n", encoding="utf-8")
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        "defect_reproduced": report["defect_reproduction"]["false_recommendation_count"] == 3,
        "old_false_accepts": report["mutation_suite"]["old_false_accepts"],
        "strict_rejects": report["mutation_suite"]["strict_rejects"],
        "legal_controls_accepted": report["legal_controls"]["strict_accepts"],
        "corrected_artifact_pass": report["corrected_artifact_check"]["pass"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
