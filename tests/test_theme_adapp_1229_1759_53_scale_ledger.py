"""Contract and independent-recompute tests for the L=120 AD scale ledger."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "theme_adapp_1229_1759_53_scale_ledger.py"
RESULTS_PATH = (
    REPO_ROOT / "docs" / "theme_adapp_1229_1759_53" / "theme_adapp_1229_1759_53_results.json"
)
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1759_53_scale_ledger", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


@pytest.fixture(scope="module")
def result() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def _close(actual: float, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> None:
    assert math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_)


def test_schema_and_task_key(result: dict) -> None:
    assert result["schema"] == "tensorlbm.adapp-l120-scale-ledger/v1"
    assert result["task_key"] == "theme_adapp_1229_1759_53"


def test_l120_record_count_and_source_pointers(result: dict) -> None:
    records = result["l120_records"]
    assert result["l120_record_count"] == len(records) == 20
    assert len({record["source_pointer"] for record in records}) == len(records)
    assert {record["L"] for record in records} == {120.0}
    assert {record["source"] for record in records} == set(TOOL.L120_SOURCES)


def test_source_hashes_match_archived_files(result: dict) -> None:
    for source, expected in result["source_sha256"].items():
        assert TOOL._sha256(REPO_ROOT / source) == expected


def test_record_derived_metrics_recompute(result: dict) -> None:
    for record in result["l120_records"]:
        total_cells = math.prod(record["grid"])
        assert record["total_cells"] == total_cells
        assert record["cells_per_rank"] == total_cells // record["world_size"]
        _close(record["ad_step_s"], record["ad_s"] / record["steps"])
        _close(record["ad_fwd_step_s"], record["ad_fwd_s"] / record["steps"])
        _close(record["ad_bwd_step_s"], record["ad_bwd_s"] / record["steps"])
        _close(record["per_rank_rss_gib"], record["peak_rss_mb_max"] / 1024.0)
        _close(
            record["aggregate_rss_gib"], record["peak_rss_mb_max"] * record["world_size"] / 1024.0
        )
        _close(record["throughput_mlups"], total_cells / record["ad_step_s"] / 1.0e6)


def test_group_medians_recompute(result: dict) -> None:
    for group in result["l120_groups"]:
        rows = [
            record for record in result["l120_records"] if TOOL._group_key(record) == group["key"]
        ]
        assert group["runs"] == len(rows)
        _close(group["ad_step_s_median"], statistics.median(row["ad_step_s"] for row in rows))
        _close(
            group["ad_fwd_step_s_median"], statistics.median(row["ad_fwd_step_s"] for row in rows)
        )
        _close(
            group["ad_bwd_step_s_median"], statistics.median(row["ad_bwd_step_s"] for row in rows)
        )
        _close(
            group["per_rank_rss_gib_median"],
            statistics.median(row["per_rank_rss_gib"] for row in rows),
        )


def test_speedup_recompute_against_four_rank_control(result: dict) -> None:
    groups = result["l120_groups"]
    for group in groups:
        if group["speedup_vs_world4"] is None:
            continue
        controls = [
            candidate
            for candidate in groups
            if candidate["world_size"] == 4
            and candidate["form"] == group["form"]
            and candidate["steps"] == group["steps"]
            and candidate["threads"] == group["threads"]
            and candidate["sdf_dtype"] == group["sdf_dtype"]
        ]
        assert len(controls) == 1
        expected = controls[0]["ad_step_s_median"] / group["ad_step_s_median"]
        _close(group["speedup_vs_world4"], expected)
        _close(group["scaling_efficiency_vs_world4"], expected / (group["world_size"] / 4.0))


def test_calibration_has_four_shape_window_cases(result: dict) -> None:
    cases = result["bf16_calibration"]
    assert len(cases) == 4
    assert {(tuple(case["shape"]), case["steps"]) for case in cases} == {
        ((6, 6, 6), 20),
        ((6, 6, 6), 40),
        ((8, 8, 8), 20),
        ((8, 8, 8), 40),
    }


def test_forward_and_loss_are_bitwise_equal(result: dict) -> None:
    assert all(case["forward_bitwise_equal"] for case in result["bf16_calibration"])
    assert all(case["loss_bitwise_equal"] for case in result["bf16_calibration"])


def test_gradient_error_below_predeclared_limit(result: dict) -> None:
    limit = result["config"]["benchmark"]["gradient_relative_l2_limit"]
    assert limit == 1.0e-3
    for case in result["bf16_calibration"]:
        assert case["gradient_relative_l2"] <= limit
        assert case["gradient_relative_l2"] < 0.03


def test_saved_bytes_equal_and_positive(result: dict) -> None:
    for case in result["bf16_calibration"]:
        assert case["saved_bytes_equal"]
        assert case["exact"]["saved_bytes"] > 0
        assert case["split_bf16"]["saved_bytes"] == case["exact"]["saved_bytes"]
        expected = case["exact"]["saved_bytes"] / (math.prod(case["shape"]) * case["steps"])
        _close(case["exact"]["saved_bytes_per_cell_step"], expected)


def test_saved_bytes_model_recompute(result: dict) -> None:
    cases = result["bf16_calibration"]
    xs = [math.prod(case["shape"]) for case in cases]
    ys = [case["exact"]["saved_bytes"] / case["steps"] for case in cases]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sum(
        (x - x_mean) ** 2 for x in xs
    )
    intercept = y_mean - slope * x_mean
    model = result["calibration_summary"]["saved_bytes_model"]
    _close(model["bytes_per_cell_per_step"], slope)
    _close(model["fixed_bytes_per_step"], intercept)
    assert model["bytes_per_cell_per_step"] > 0.0
    assert model["r2"] > 0.99


def test_calibration_summary_recompute(result: dict) -> None:
    cases = result["bf16_calibration"]
    summary = result["calibration_summary"]
    assert summary["cases"] == 4
    _close(summary["max_gradient_relative_l2"], max(case["gradient_relative_l2"] for case in cases))
    _close(
        summary["median_backward_time_ratio"],
        statistics.median(case["backward_time_ratio"] for case in cases),
    )
    _close(
        summary["median_total_time_ratio"],
        statistics.median(case["total_time_ratio"] for case in cases),
    )
    assert summary["all_forward_bitwise_equal"]
    assert summary["all_gradient_within_limit"]


def test_extrapolation_formulas_recompute(result: dict) -> None:
    model = result["calibration_summary"]["saved_bytes_model"]
    ratio = result["calibration_summary"]["median_backward_time_ratio"]
    groups = {group["key"]: group for group in result["l120_groups"]}
    for row in result["extrapolation"]:
        group = groups[row["group_key"]]
        _close(row["estimated_exact_window_s"], group["ad_step_s_median"] * row["window"])
        split_step = group["ad_fwd_step_s_median"] + group["ad_bwd_step_s_median"] * ratio
        _close(row["estimated_split_bf16_ad_step_s"], split_step)
        _close(row["estimated_split_bf16_window_s"], split_step * row["window"])

        def saved(steps: int) -> float:
            return (
                max(
                    0.0,
                    model["fixed_bytes_per_step"]
                    + model["bytes_per_cell_per_step"] * group["cells_per_rank"],
                )
                * steps
            )

        expected_rss = (
            group["per_rank_rss_gib_median"]
            + (saved(row["window"]) - saved(group["steps"])) / TOOL.GIB
        )
        _close(row["estimated_per_rank_rss_gib"], expected_rss)


def test_recommendation_selects_fastest_feasible_group(result: dict) -> None:
    groups = result["l120_groups"]
    for row in result["recommendation"]["caps"]:
        feasible = [
            group for group in groups if group["per_rank_rss_gib_median"] <= row["cap_gib_per_rank"]
        ]
        expected = min(
            feasible,
            key=lambda group: (group["ad_step_s_median"], group["per_rank_rss_gib_median"]),
        )
        assert row["fastest_measured"] == expected["key"]
        _close(row["fastest_measured_ad_step_s"], expected["ad_step_s_median"])
        _close(row["fastest_measured_per_rank_rss_gib"], expected["per_rank_rss_gib_median"])


def test_verdict_is_all_pass(result: dict) -> None:
    assert result["verdict"]["pass"] is True
    assert result["verdict"]["passed"] == result["verdict"]["total"] == 8
    assert all(result["verdict"]["checks"].values())


def test_independent_verifier_accepts_result(result: dict) -> None:
    assert TOOL.verify_results(result, REPO_ROOT) == []


def test_independent_verifier_detects_metric_tamper(result: dict) -> None:
    tampered = copy.deepcopy(result)
    tampered["l120_records"][0]["ad_step_s"] += 1.0
    errors = TOOL.verify_results(tampered, REPO_ROOT)
    assert any("l120_records[0].ad_step_s" in error for error in errors)


def test_independent_verifier_detects_source_hash_tamper(result: dict) -> None:
    tampered = copy.deepcopy(result)
    source = next(iter(tampered["source_sha256"]))
    tampered["source_sha256"][source] = "0" * 64
    errors = TOOL.verify_results(tampered, REPO_ROOT)
    assert any(f"source_sha256.{source}" in error for error in errors)


def test_markdown_contains_generated_key_numbers(result: dict) -> None:
    markdown = TOOL.render_markdown(result)
    assert str(result["l120_record_count"]) in markdown
    assert f"{result['calibration_summary']['max_gradient_relative_l2']:.9g}" in markdown
    assert result["recommendation"]["fastest_measured"] in markdown
    assert "Independent review is pending." in markdown


def test_json_has_no_nonfinite_numbers(result: dict) -> None:
    json.dumps(result, allow_nan=False)


def test_cli_check_exits_zero() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--check",
            "--results",
            str(RESULTS_PATH),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload == {"pass": True, "errors": []}
