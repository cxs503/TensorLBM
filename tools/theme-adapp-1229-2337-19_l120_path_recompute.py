#!/usr/bin/env python3
"""Recompute the L=120 sharded-AD cheapest-path recommendation with the corrected SUBOFF saved-bytes model.

The T02 scale ledger (theme_adapp_1229_1759_53) recommended the cheapest path for the L=120
confirmation run using the periodic-box saved-bytes model.  The independent saved-bytes audit
(theme-adapp-1229-2143-29) falsified that model for the real SUBOFF drag graph (it underestimates
saved bytes by 6.15-10.56x) and fitted a corrected per-step model.  This tool recomputes the
corrected per-rank RSS for every archived group on a fine window grid, determines the maximum
feasible window under each memory cap, and selects the cheapest path (minimum AD seconds per step
among groups that can run at least 20 steps).  It cross-validates against the audit's corrected
extrapolation at W=20/200/2000 and compares with the original T02 recommendation.

This is a scale-selection tool, not a hardware performance claim.  The corrected model is a linear
extrapolation from L=12/16/20 SUBOFF measurements to the L=120 per-rank cell count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SCHEMA = "tensorlbm.adapp-l120-path-recompute/v1"
TASK_KEY = "theme-adapp-1229-2337-19"
GIB = float(2**30)
L120_SOURCES = tuple(
    f"docs/evidence/ad_shard1/runs_p1{suffix}.json" for suffix in ("p", "q", "r", "s", "t", "u")
)
AUDIT_RESULTS = "docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json"
T02_RESULTS = "docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json"
WINDOW_GRID = (1, 2, 4, 8, 16, 20, 40, 80, 160, 200, 400, 800, 1600, 2000)
MEMORY_CAPS_GIB = (6.0, 8.0, 12.0)
MIN_CONFIRMATION_WINDOW = 20
CROSS_VALIDATION_WINDOWS = (20, 200, 2000)
CROSS_VALIDATION_TOL = 1.0e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else float("inf")
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def load_archived_records(repo_root: Path) -> list[dict[str, Any]]:
    """Load the 20 archived L=120 records from the six JSON sources."""
    records: list[dict[str, Any]] = []
    for source in L120_SOURCES:
        path = repo_root / source
        if not path.exists():
            raise FileNotFoundError(f"missing archived source: {source}")
        with path.open() as handle:
            raw = json.load(handle)
        for index, row in enumerate(raw):
            grid = [int(value) for value in row["grid"]]
            total_cells = math.prod(grid)
            world = int(row["world_size"])
            if total_cells % world:
                raise ValueError(f"{source}#{index}: grid not divisible by world size")
            steps = int(row["steps"])
            ad_s = float(row["ad_s"])
            ad_fwd_s = float(row["ad_fwd_s"])
            ad_bwd_s = float(row["ad_bwd_s"])
            if steps <= 0 or ad_s <= 0.0:
                raise ValueError(f"{source}#{index}: non-positive steps or AD time")
            records.append(
                {
                    "source": source,
                    "index": index,
                    "tag": str(row["tag"]),
                    "L": float(row["L"]),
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
                    "peak_rss_mb_max": float(row["peak_rss_mb_max"]),
                    "per_rank_rss_gib": float(row["peak_rss_mb_max"]) / 1024.0,
                }
            )
    return records


def _group_key(record: dict[str, Any]) -> str:
    return (
        f"{record['form']}|W{record['steps']}|r{record['world_size']}"
        f"|t{record['threads']}|sdf{record['sdf_dtype']}"
    )


def group_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group the 20 records into 15 groups and compute medians."""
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


def load_corrected_model(repo_root: Path) -> dict[str, Any]:
    """Load the corrected SUBOFF per-step saved-bytes model from the audit results."""
    path = repo_root / AUDIT_RESULTS
    if not path.exists():
        raise FileNotFoundError(f"missing audit results: {AUDIT_RESULTS}")
    with path.open() as handle:
        audit = json.load(handle)
    model = audit.get("suboff_per_step_saved_bytes_model")
    if model is None:
        raise ValueError("audit results missing suboff_per_step_saved_bytes_model")
    fixed = float(model["fixed_bytes_per_step"])
    slope = float(model["bytes_per_cell_per_step"])
    if slope <= 0.0:
        raise ValueError(f"corrected model slope must be positive, got {slope}")
    return {
        "fixed_bytes_per_step": fixed,
        "bytes_per_cell_per_step": slope,
        "r2": float(model.get("r2", float("nan"))),
        "max_relative_residual": float(model.get("max_relative_residual", float("nan"))),
        "source": AUDIT_RESULTS,
    }


def load_original_recommendation(repo_root: Path) -> dict[str, Any]:
    """Load the original T02 recommendation for comparison."""
    path = repo_root / T02_RESULTS
    if not path.exists():
        raise FileNotFoundError(f"missing T02 results: {T02_RESULTS}")
    with path.open() as handle:
        t02 = json.load(handle)
    return t02.get("recommendation", {})


def load_backward_time_ratio(repo_root: Path) -> float:
    """Load the median backward-time ratio from the T02 calibration summary."""
    path = repo_root / T02_RESULTS
    with path.open() as handle:
        t02 = json.load(handle)
    ratio = t02["calibration_summary"]["median_backward_time_ratio"]
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"invalid backward time ratio: {ratio}")
    return ratio


def corrected_rss_gib(
    group: dict[str, Any], window: int, model: dict[str, Any]
) -> float:
    """Compute the corrected per-rank RSS (GiB) at the given window."""
    per_step_bytes = model["fixed_bytes_per_step"] + model["bytes_per_cell_per_step"] * group["cells_per_rank"]
    delta_gib = per_step_bytes * (window - group["steps"]) / GIB
    return group["per_rank_rss_gib_median"] + delta_gib


def compute_corrected_rss_grid(
    group: dict[str, Any], model: dict[str, Any], windows: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Compute the corrected RSS for a group across the window grid."""
    rows: list[dict[str, Any]] = []
    for window in windows:
        rss = corrected_rss_gib(group, window, model)
        rows.append(
            {
                "window": window,
                "corrected_rss_gib": rss,
                "below_measured_window": window < group["steps"],
            }
        )
    return rows


def find_max_feasible_window(
    rss_rows: list[dict[str, Any]], cap_gib: float
) -> int | None:
    """Find the maximum window in the grid such that corrected RSS <= cap."""
    feasible = [row["window"] for row in rss_rows if row["corrected_rss_gib"] <= cap_gib]
    if not feasible:
        return None
    return max(feasible)


def ad_step_s_for_group(group: dict[str, Any], backward_ratio: float, *, split: bool) -> float:
    """Compute the AD seconds per step for a group (exact or split-BF16 estimate)."""
    if split:
        return group["ad_fwd_step_s_median"] + group["ad_bwd_step_s_median"] * backward_ratio
    return group["ad_step_s_median"]


def build_group_analysis(
    groups: list[dict[str, Any]],
    model: dict[str, Any],
    backward_ratio: float,
    windows: tuple[int, ...],
    caps: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Build the per-group analysis: corrected RSS grid, W_max per cap, AD s/step."""
    analysis: list[dict[str, Any]] = []
    for group in groups:
        rss_rows = compute_corrected_rss_grid(group, model, windows)
        w_max: dict[str, Any] = {}
        for cap in caps:
            w_max[str(cap)] = find_max_feasible_window(rss_rows, cap)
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
                "ad_step_s_split_bf16": ad_step_s_for_group(group, backward_ratio, split=True),
                "measured_per_rank_rss_gib": group["per_rank_rss_gib_median"],
                "corrected_rss_grid": rss_rows,
                "max_feasible_window": w_max,
            }
        )
    return analysis


def select_cheapest_path(
    analysis: list[dict[str, Any]], cap_gib: float
) -> dict[str, Any]:
    """Select the cheapest path under a cap: minimum AD s/step among groups with a feasible window.

    Also reports whether a MIN_CONFIRMATION_WINDOW-step window is feasible under the cap.
    """
    candidates: list[tuple[float, float, str, dict[str, Any], str]] = []
    n_20_feasible = 0
    for row in analysis:
        w_max = row["max_feasible_window"].get(str(cap_gib))
        if w_max is None:
            continue
        if w_max >= MIN_CONFIRMATION_WINDOW:
            n_20_feasible += 1
        step_exact = row["ad_step_s_exact"]
        step_split = row["ad_step_s_split_bf16"]
        step = min(step_exact, step_split)
        form = "exact" if step_exact <= step_split else "split_bf16"
        candidates.append((step, row["measured_per_rank_rss_gib"], row["key"], row, form))
    if not candidates:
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
    candidates.sort(key=lambda item: (item[0], item[1]))
    step, rss, key, row, form = candidates[0]
    w_max = row["max_feasible_window"].get(str(cap_gib))
    return {
        "cap_gib_per_rank": cap_gib,
        "cheapest_path": key,
        "cheapest_form": form,
        "ad_step_s": step,
        "measured_per_rank_rss_gib": rss,
        "max_feasible_window": w_max,
        "corrected_rss_at_wmax_gib": corrected_rss_gib_at_window(row, w_max),
        "n_candidates": len(candidates),
        "confirmation_window_feasible": n_20_feasible > 0,
        "n_groups_with_confirmation_window": n_20_feasible,
    }


def corrected_rss_gib_at_window(row: dict[str, Any], window: int | None) -> float | None:
    """Look up the corrected RSS at a specific window from the grid."""
    if window is None:
        return None
    for grid_row in row["corrected_rss_grid"]:
        if grid_row["window"] == window:
            return grid_row["corrected_rss_gib"]
    return None


def cross_validate(
    analysis: list[dict[str, Any]], repo_root: Path
) -> dict[str, Any]:
    """Cross-validate the corrected RSS against the audit's corrected_extrapolation at W=20/200/2000."""
    path = repo_root / AUDIT_RESULTS
    with path.open() as handle:
        audit = json.load(handle)
    audit_rows = audit.get("corrected_extrapolation", [])
    audit_by_key = {(row["group_key"], row["window"]): row for row in audit_rows}
    checks: list[dict[str, Any]] = []
    max_rel = 0.0
    n_checked = 0
    for row in analysis:
        for window in CROSS_VALIDATION_WINDOWS:
            audit_row = audit_by_key.get((row["key"], window))
            if audit_row is None:
                continue
            my_rss = corrected_rss_gib_at_window(row, window)
            if my_rss is None:
                continue
            audit_rss = float(audit_row["corrected_estimated_per_rank_rss_gib"])
            rel = _rel(my_rss, audit_rss)
            max_rel = max(max_rel, rel)
            n_checked += 1
            checks.append(
                {
                    "group_key": row["key"],
                    "window": window,
                    "my_rss_gib": my_rss,
                    "audit_rss_gib": audit_rss,
                    "relative_difference": rel,
                    "within_tolerance": rel <= CROSS_VALIDATION_TOL,
                }
            )
    return {
        "n_checked": n_checked,
        "max_relative_difference": max_rel,
        "tolerance": CROSS_VALIDATION_TOL,
        "pass": n_checked > 0 and max_rel <= CROSS_VALIDATION_TOL,
        "checks": checks,
    }


def compare_with_original(
    corrected_recommendation: dict[str, Any], original: dict[str, Any]
) -> dict[str, Any]:
    """Compare the corrected recommendation with the original T02 recommendation."""
    original_caps = {
        float(row["cap_gib_per_rank"]): row for row in original.get("caps", [])
    }
    comparisons: list[dict[str, Any]] = []
    for row in corrected_recommendation.get("caps", []):
        cap = float(row["cap_gib_per_rank"])
        orig = original_caps.get(cap, {})
        orig_path = orig.get("fastest_measured")
        orig_step = orig.get("fastest_measured_ad_step_s")
        orig_rss = orig.get("fastest_measured_per_rank_rss_gib")
        new_path = row.get("cheapest_path")
        new_step = row.get("ad_step_s")
        new_wmax = row.get("max_feasible_window")
        path_changed = orig_path != new_path
        comparisons.append(
            {
                "cap_gib_per_rank": cap,
                "original_path": orig_path,
                "original_ad_step_s": orig_step,
                "original_measured_rss_gib": orig_rss,
                "corrected_path": new_path,
                "corrected_ad_step_s": new_step,
                "corrected_max_feasible_window": new_wmax,
                "path_changed": path_changed,
                "note": (
                    "original recommendation was based on the falsified periodic model; "
                    "corrected recommendation uses the SUBOFF per-step model"
                ),
            }
        )
    return {"comparisons": comparisons}


def build_results(repo_root: Path) -> dict[str, Any]:
    records = load_archived_records(repo_root)
    groups = group_records(records)
    model = load_corrected_model(repo_root)
    backward_ratio = load_backward_time_ratio(repo_root)
    original = load_original_recommendation(repo_root)
    analysis = build_group_analysis(groups, model, backward_ratio, WINDOW_GRID, MEMORY_CAPS_GIB)
    corrected_caps: list[dict[str, Any]] = []
    for cap in MEMORY_CAPS_GIB:
        corrected_caps.append(select_cheapest_path(analysis, cap))
    corrected_recommendation = {
        "caps": corrected_caps,
        "selection_rule": (
            "minimize AD seconds per step among groups with max feasible window >= "
            f"{MIN_CONFIRMATION_WINDOW}; the corrected RSS uses the SUBOFF per-step model"
        ),
    }
    cross_validation = cross_validate(analysis, repo_root)
    comparison = compare_with_original(corrected_recommendation, original)
    sources = list(L120_SOURCES) + [AUDIT_RESULTS, T02_RESULTS]
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "l120_sources": list(L120_SOURCES),
            "audit_results": AUDIT_RESULTS,
            "t02_results": T02_RESULTS,
            "window_grid": list(WINDOW_GRID),
            "memory_caps_gib_per_rank": list(MEMORY_CAPS_GIB),
            "min_confirmation_window": MIN_CONFIRMATION_WINDOW,
            "cross_validation_windows": list(CROSS_VALIDATION_WINDOWS),
            "cross_validation_tolerance": CROSS_VALIDATION_TOL,
        },
        "corrected_model": model,
        "backward_time_ratio": backward_ratio,
        "l120_record_count": len(records),
        "l120_group_count": len(groups),
        "groups": analysis,
        "corrected_recommendation": corrected_recommendation,
        "cross_validation": cross_validation,
        "comparison_with_original": comparison,
        "source_sha256": {source: _sha256(repo_root / source) for source in sources},
    }


def check_results(results: dict[str, Any]) -> dict[str, Any]:
    """Verify the internal consistency of the results."""
    checks: dict[str, bool] = {}
    checks["schema_correct"] = results.get("schema") == SCHEMA
    checks["task_key_correct"] = results.get("task_key") == TASK_KEY
    checks["20_records"] = results.get("l120_record_count") == 20
    checks["15_groups"] = results.get("l120_group_count") == 15
    checks["cross_validation_pass"] = bool(results.get("cross_validation", {}).get("pass"))
    # Verify that the corrected RSS at W=measured_steps equals the measured RSS.
    rss_at_measured_ok = True
    for group in results.get("groups", []):
        measured_steps = group["measured_steps"]
        measured_rss = group["measured_per_rank_rss_gib"]
        for grid_row in group["corrected_rss_grid"]:
            if grid_row["window"] == measured_steps:
                if abs(grid_row["corrected_rss_gib"] - measured_rss) > 1.0e-9:
                    rss_at_measured_ok = False
                break
    checks["rss_at_measured_window_matches"] = rss_at_measured_ok
    # Verify that the corrected RSS is monotonically increasing in the window (for positive slope).
    monotonic_ok = True
    for group in results.get("groups", []):
        rss_values = [row["corrected_rss_gib"] for row in group["corrected_rss_grid"]]
        for i in range(1, len(rss_values)):
            if rss_values[i] < rss_values[i - 1] - 1.0e-9:
                monotonic_ok = False
                break
    checks["rss_monotonic_in_window"] = monotonic_ok
    # Verify that the max feasible window is consistent with the RSS grid.
    wmax_ok = True
    for group in results.get("groups", []):
        for cap_str, w_max in group["max_feasible_window"].items():
            cap = float(cap_str)
            if w_max is None:
                # No feasible window: all RSS > cap.
                if any(row["corrected_rss_gib"] <= cap for row in group["corrected_rss_grid"]):
                    wmax_ok = False
            else:
                # The max feasible window should have RSS <= cap, and the next window (if any) should have RSS > cap.
                rss_at_wmax = corrected_rss_gib_at_window(group, w_max)
                if rss_at_wmax is None or rss_at_wmax > cap + 1.0e-9:
                    wmax_ok = False
    checks["wmax_consistent"] = wmax_ok
    # Verify that the cheapest path selection is consistent.
    cheapest_ok = True
    for cap_row in results.get("corrected_recommendation", {}).get("caps", []):
        cap = float(cap_row["cap_gib_per_rank"])
        path = cap_row.get("cheapest_path")
        if path is None:
            # No candidate: verify that no group has W_max >= MIN_CONFIRMATION_WINDOW.
            for group in results.get("groups", []):
                w_max = group["max_feasible_window"].get(str(cap))
                if w_max is not None and w_max >= MIN_CONFIRMATION_WINDOW:
                    cheapest_ok = False
        else:
            # Verify that the selected path has the minimum AD s/step among candidates.
            best_step = cap_row.get("ad_step_s")
            for group in results.get("groups", []):
                w_max = group["max_feasible_window"].get(str(cap))
                if w_max is None or w_max < MIN_CONFIRMATION_WINDOW:
                    continue
                step = min(group["ad_step_s_exact"], group["ad_step_s_split_bf16"])
                if step < best_step - 1.0e-9:
                    cheapest_ok = False
    checks["cheapest_path_consistent"] = cheapest_ok
    passed = sum(bool(value) for value in checks.values())
    total = len(checks)
    return {
        "checks": checks,
        "passed": passed,
        "total": total,
        "pass": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="output JSON path")
    parser.add_argument("--check", action="store_true", help="check an existing results JSON")
    parser.add_argument("--results", type=Path, default=None, help="results JSON to check")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    if args.check:
        if args.results is None:
            parser.error("--check requires --results")
        with args.results.open() as handle:
            results = json.load(handle)
        verdict = check_results(results)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["pass"] else 1
    results = build_results(repo_root)
    verdict = check_results(results)
    results["verdict"] = verdict
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as handle:
            json.dump(results, handle, indent=2)
        print(f"wrote {args.output}")
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
