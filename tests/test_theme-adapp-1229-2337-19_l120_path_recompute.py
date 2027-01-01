"""Tests for the L=120 cheapest-path recompute tool (theme-adapp-1229-2337-19).

The tool recomputes the T02 scale-ledger cheapest-path recommendation with the corrected
SUBOFF saved-bytes model.  These tests verify:

* the archived extraction (20 records, 15 groups) and the group medians;
* the corrected RSS at the measured window equals the measured RSS (model consistency);
* the corrected RSS is monotonic in the window (positive per-step slope);
* cross-validation against the independent saved-bytes audit at W=20/200/2000 (relative diff <= 1e-9);
* the max-feasible-window logic on synthetic groups (boundary, infeasible, exact cap hit);
* the cheapest-path selection (minimum AD s/step, tie-break toward lower RSS);
* fail-closed rejection of invalid inputs (negative window, non-positive slope, missing sources);
* the end-to-end verdict on the archived data (20-step confirmation window infeasible at 6/8/12 GiB).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import importlib.util

_SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1229_2337_19_l120_path_recompute",
    REPO_ROOT / "tools" / "theme-adapp-1229-2337-19_l120_path_recompute.py",
)
mod = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(mod)


def _group(key: str, **overrides) -> dict:
    base = {
        "key": key,
        "form": key.split("|")[0],
        "steps": 4,
        "world_size": 16,
        "threads": 24,
        "sdf_dtype": "float32",
        "dtype": "float32",
        "checkpoint": False,
        "grid": [252, 252, 720],
        "total_cells": 252 * 252 * 720,
        "cells_per_rank": 252 * 252 * 720 // 16,
        "n_records": 1,
        "ad_step_s_median": 1.4,
        "ad_fwd_step_s_median": 0.7,
        "ad_bwd_step_s_median": 0.7,
        "per_rank_rss_gib_median": 7.2,
    }
    base.update(overrides)
    return base


MODEL = {
    "fixed_bytes_per_step": -311785.78929256374,
    "bytes_per_cell_per_step": 825.2559494959355,
    "r2": 0.9990597346270601,
    "max_relative_residual": 0.0416371622532196,
    "source": "docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json",
}


def test_archived_extraction_counts() -> None:
    records = mod.load_archived_records(REPO_ROOT)
    assert len(records) == 20
    groups = mod.group_records(records)
    assert len(groups) == 15
    keys = {group["key"] for group in groups}
    assert "packed|W4|r16|t24|sdffloat32" in keys
    assert "split|W1|r16|t24|sdffloat32" in keys
    for record in records:
        assert record["L"] == 120.0
        assert record["cells_per_rank"] * record["world_size"] == record["total_cells"]


def test_group_medians_match_archived_ledger() -> None:
    """The group medians must reproduce the archived T02 ledger values (zero manual transcription)."""
    with (REPO_ROOT / mod.T02_RESULTS).open() as handle:
        t02 = json.load(handle)
    archived = {group["key"]: group for group in t02["l120_groups"]}
    groups = mod.group_records(mod.load_archived_records(REPO_ROOT))
    assert len(groups) == len(archived)
    for group in groups:
        ref = archived[group["key"]]
        assert group["ad_step_s_median"] == pytest.approx(ref["ad_step_s_median"], rel=1e-12)
        assert group["per_rank_rss_gib_median"] == pytest.approx(
            ref["per_rank_rss_gib_median"], rel=1e-12
        )
        assert group["cells_per_rank"] == ref["cells_per_rank"]


def test_corrected_rss_at_measured_window_equals_measured() -> None:
    group = _group("packed|W4|r16|t24|sdffloat32")
    rss = mod.corrected_rss_gib(group, group["steps"], MODEL)
    assert rss == pytest.approx(group["per_rank_rss_gib_median"], rel=1e-12)


def test_corrected_rss_monotonic_in_window() -> None:
    group = _group("packed|W4|r16|t24|sdffloat32")
    values = [mod.corrected_rss_gib(group, w, MODEL) for w in mod.WINDOW_GRID]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_cross_validation_against_audit() -> None:
    analysis = mod.build_group_analysis(
        mod.group_records(mod.load_archived_records(REPO_ROOT)),
        MODEL,
        mod.load_backward_time_ratio(REPO_ROOT),
        mod.WINDOW_GRID,
        mod.MEMORY_CAPS_GIB,
    )
    result = mod.cross_validate(analysis, REPO_ROOT)
    assert result["n_checked"] == 45
    assert result["max_relative_difference"] <= mod.CROSS_VALIDATION_TOL
    assert result["pass"]


def test_max_feasible_window_boundary() -> None:
    rows = [
        {"window": w, "corrected_rss_gib": 1.0 * w, "below_measured_window": False}
        for w in (1, 2, 4, 8)
    ]
    assert mod.find_max_feasible_window(rows, 4.0) == 4
    assert mod.find_max_feasible_window(rows, 3.9) == 2
    assert mod.find_max_feasible_window(rows, 0.5) is None
    assert mod.find_max_feasible_window(rows, 100.0) == 8


def test_max_feasible_window_exact_cap_hit() -> None:
    rows = [
        {"window": 1, "corrected_rss_gib": 1.0, "below_measured_window": False},
        {"window": 2, "corrected_rss_gib": 2.0, "below_measured_window": False},
        {"window": 4, "corrected_rss_gib": 6.0, "below_measured_window": False},
    ]
    assert mod.find_max_feasible_window(rows, 6.0) == 4
    assert mod.find_max_feasible_window(rows, 5.999999) == 2


def test_cheapest_path_selects_minimum_step() -> None:
    analysis = [
        _group(
            "a|W4|r16|t24|sdffloat32",
            ad_step_s_median=2.0,
            ad_fwd_step_s_median=1.0,
            ad_bwd_step_s_median=1.0,
        ),
        _group(
            "b|W4|r16|t24|sdffloat32",
            ad_step_s_median=1.0,
            ad_fwd_step_s_median=0.5,
            ad_bwd_step_s_median=0.5,
        ),
    ]
    for row in analysis:
        row["ad_step_s_exact"] = row["ad_step_s_median"]
        row["ad_step_s_split_bf16"] = (
            row["ad_fwd_step_s_median"] + row["ad_bwd_step_s_median"] * 1.1631865477872099
        )
        row["measured_per_rank_rss_gib"] = row["per_rank_rss_gib_median"]
        row["corrected_rss_grid"] = [
            {"window": w, "corrected_rss_gib": 1.0 + 0.1 * w, "below_measured_window": w < 4}
            for w in mod.WINDOW_GRID
        ]
        row["max_feasible_window"] = {str(cap): 200 for cap in mod.MEMORY_CAPS_GIB}
    selected = mod.select_cheapest_path(analysis, 6.0)
    assert selected["cheapest_path"] == "b|W4|r16|t24|sdffloat32"
    assert selected["ad_step_s"] == pytest.approx(1.0)
    assert selected["confirmation_window_feasible"] is True


def test_cheapest_path_tie_breaks_toward_lower_rss() -> None:
    analysis = [
        _group("a|W4|r16|t24|sdffloat32", ad_step_s_median=1.0, per_rank_rss_gib_median=5.0),
        _group("b|W4|r16|t24|sdffloat32", ad_step_s_median=1.0, per_rank_rss_gib_median=4.0),
    ]
    for row in analysis:
        row["ad_step_s_exact"] = row["ad_step_s_median"]
        row["ad_step_s_split_bf16"] = (
            row["ad_fwd_step_s_median"] + row["ad_bwd_step_s_median"] * 1.1631865477872099
        )
        row["measured_per_rank_rss_gib"] = row["per_rank_rss_gib_median"]
        row["corrected_rss_grid"] = [
            {"window": w, "corrected_rss_gib": 1.0 + 0.1 * w, "below_measured_window": w < 4}
            for w in mod.WINDOW_GRID
        ]
        row["max_feasible_window"] = {str(cap): 200 for cap in mod.MEMORY_CAPS_GIB}
    selected = mod.select_cheapest_path(analysis, 6.0)
    assert selected["cheapest_path"] == "b|W4|r16|t24|sdffloat32"


def test_cheapest_path_no_candidates() -> None:
    analysis = [_group("a|W4|r16|t24|sdffloat32")]
    analysis[0]["ad_step_s_exact"] = analysis[0]["ad_step_s_median"]
    analysis[0]["ad_step_s_split_bf16"] = 2.0
    analysis[0]["corrected_rss_grid"] = [
        {"window": w, "corrected_rss_gib": 100.0, "below_measured_window": False}
        for w in mod.WINDOW_GRID
    ]
    analysis[0]["max_feasible_window"] = {str(cap): None for cap in mod.MEMORY_CAPS_GIB}
    selected = mod.select_cheapest_path(analysis, 6.0)
    assert selected["cheapest_path"] is None
    assert selected["n_candidates"] == 0
    assert selected["confirmation_window_feasible"] is False


def test_reject_non_positive_slope_model() -> None:
    """The loader must reject a non-positive per-cell slope (fail-closed)."""
    import json as _json
    import tempfile

    bad = dict(MODEL)
    bad["bytes_per_cell_per_step"] = -1.0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        audit_path = root / mod.AUDIT_RESULTS
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("w") as handle:
            _json.dump({"suboff_per_step_saved_bytes_model": bad}, handle)
        with pytest.raises(ValueError):
            mod.load_corrected_model(root)


def test_reject_missing_audit_source() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError):
            mod.load_corrected_model(Path(tmp))


def test_reject_missing_archived_source() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError):
            mod.load_archived_records(Path(tmp))


def test_reject_non_divisible_grid() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for suffix in ("p", "q", "r", "s", "t", "u"):
            path = root / f"docs/evidence/ad_shard1/runs_p1{suffix}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "tag": "bad",
                "L": 120.0,
                "form": "packed",
                "steps": 4,
                "world_size": 5,
                "threads": 24,
                "sdf_dtype": "float32",
                "dtype": "float32",
                "checkpoint": False,
                "grid": [252, 252, 721],
                "ad_s": 5.0,
                "ad_fwd_s": 3.0,
                "ad_bwd_s": 2.0,
                "peak_rss_mb_max": 7000.0,
            }
            with path.open("w") as handle:
                _json_dump(handle, row)
        with pytest.raises(ValueError):
            mod.load_archived_records(root)


def _json_dump(handle, row) -> None:
    import json as _json

    _json.dump([row], handle)


def test_reject_non_positive_ad_time() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for suffix in ("p", "q", "r", "s", "t", "u"):
            path = root / f"docs/evidence/ad_shard1/runs_p1{suffix}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "tag": "bad",
                "L": 120.0,
                "form": "packed",
                "steps": 4,
                "world_size": 16,
                "threads": 24,
                "sdf_dtype": "float32",
                "dtype": "float32",
                "checkpoint": False,
                "grid": [252, 252, 720],
                "ad_s": -1.0,
                "ad_fwd_s": 3.0,
                "ad_bwd_s": 2.0,
                "peak_rss_mb_max": 7000.0,
            }
            with path.open("w") as handle:
                _json_dump(handle, row)
        with pytest.raises(ValueError):
            mod.load_archived_records(root)


def test_end_to_end_verdict_on_archived_data() -> None:
    results = mod.build_results(REPO_ROOT)
    verdict = mod.check_results(results)
    assert verdict["pass"], verdict
    # The corrected model must falsify the 20-step confirmation window at every cap.
    for cap_row in results["corrected_recommendation"]["caps"]:
        assert cap_row["confirmation_window_feasible"] is False
        assert cap_row["n_groups_with_confirmation_window"] == 0
    # The 6 GiB pick must flip from the split W1 path to the packed W4 path.
    cap6 = results["corrected_recommendation"]["caps"][0]
    assert cap6["cap_gib_per_rank"] == 6.0
    assert cap6["cheapest_path"] == "packed|W4|r16|t24|sdffloat32"
    assert cap6["max_feasible_window"] == 2
    # Cross-validation against the independent audit must be bitwise-close.
    assert results["cross_validation"]["pass"]
    assert results["cross_validation"]["max_relative_difference"] <= 1e-9
