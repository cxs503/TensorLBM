"""Regression tests for the independent SUBOFF saved-bytes transfer audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools/theme-adapp-1229-2143-29_suboff_saved_bytes_audit.py"
RESULT_PATH = (
    ROOT
    / "docs/theme-adapp-1229-2143-29/theme-adapp-1229-2143-29_results.json"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_adapp_1229_2143_29_audit", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()


@pytest.fixture(scope="module")
def result() -> dict:
    return json.loads(RESULT_PATH.read_text(encoding="utf-8"))


def test_schema_and_task_key(result: dict) -> None:
    assert result["schema"] == tool.SCHEMA
    assert result["task_key"] == tool.TASK_KEY
    assert result["verdict"] == "PASS"


def test_source_hashes_match_repository(result: dict) -> None:
    assert result["source_sha256"] == tool._source_hashes(ROOT)


def test_archived_l120_records_and_groups_recompute_exactly(result: dict) -> None:
    summary = result["archived_ledger_audit"]
    assert summary["record_count"] == 20
    assert summary["group_count"] == 15
    assert summary["record_max_abs_difference"] == 0.0
    assert summary["group_max_abs_difference"] == 0.0
    assert summary["periodic_case_count"] == 4
    assert summary["periodic_model_max_abs_difference"] == 0.0


def test_all_archived_groups_are_float32_state(result: dict) -> None:
    assert result["archived_ledger_audit"]["all_archived_groups_state_dtype_float32"] is True


def test_periodic_numerical_calibration_is_reproduced(result: dict) -> None:
    rows = result["periodic_numerical_rerun"]
    assert len(rows) == 4
    assert all(row["saved_bytes_equal"] for row in rows)
    assert all(row["loss_bitwise_equal"] for row in rows)
    assert all(row["forward_bitwise_equal"] for row in rows)
    assert all(row["archived_saved_bytes_match"] for row in rows)
    assert all(row["archived_loss_match"] for row in rows)
    assert max(row["archived_gradient_max_abs_difference"] for row in rows) <= 1.0e-12


def test_periodic_to_suboff_transfer_is_falsified_in_all_cases(result: dict) -> None:
    audit = result["transfer_audit"]
    assert audit["case_count"] == 9
    assert audit["all_cases_exceed_limit"] is True
    assert audit["min_actual_over_periodic_ratio"] == pytest.approx(6.153310421452439)
    assert audit["max_actual_over_periodic_ratio"] == pytest.approx(10.555077086332405)
    assert all(case["periodic_relative_underestimate"] > 0.15 for case in audit["cases"])


def test_suboff_per_step_model_quality(result: dict) -> None:
    model = result["suboff_per_step_saved_bytes_model"]
    assert model["r2"] >= 0.99
    assert model["bytes_per_cell_per_step"] == pytest.approx(825.2559494959355)
    assert len(model["points"]) == 3


def test_suboff_full_model_quality(result: dict) -> None:
    model = result["suboff_full_saved_bytes_model"]
    assert model["r2"] >= 0.99
    assert model["rank"] == 4
    assert model["one_time_bytes_per_cell"] == pytest.approx(1761.0)


def test_split_bf16_drag_gradients_pass_exact_and_fd_gates(result: dict) -> None:
    audit = result["gradient_audit"]
    assert audit["all_pass"] is True
    assert audit["limit"] == 1.0e-3
    assert len(audit["cases"]) == 2
    for case in audit["cases"]:
        assert case["split_vs_exact_relative_l2"] <= 1.0e-3
        assert case["exact_vs_fd_relative_l2"] <= 1.0e-3
        assert case["loss_bitwise_equal"] is True
        assert case["all_finite"] is True


def test_fp32_state_rejects_mixed_bf16(result: dict) -> None:
    contract = result["fp32_bf16_contract"]
    assert contract["rejected"] is True
    assert contract["error_type"] == "ValueError"
    assert "FP64" in contract["message"]


def test_corrected_extrapolation_has_expected_scope_and_inflation(result: dict) -> None:
    rows = result["corrected_extrapolation"]
    assert len(rows) == 45
    assert all(row["split_bf16_supported"] is False for row in rows)
    factors = [row["growth_inflation_factor"] for row in rows]
    assert min(factors) == pytest.approx(5.049835192375502)
    assert max(factors) == pytest.approx(5.05048283062619)


def test_valid_result_passes_verifier(result: dict) -> None:
    assert tool.verify_result(ROOT, result) == []


def test_verifier_rejects_saved_byte_tampering(result: dict) -> None:
    mutated = copy.deepcopy(result)
    mutated["suboff_saved_bytes"][0]["saved_bytes"] += 1
    assert "transfer audit mismatch" in tool.verify_result(ROOT, mutated)


def test_verifier_rejects_gradient_tampering(result: dict) -> None:
    mutated = copy.deepcopy(result)
    mutated["gradient_audit"]["cases"][0]["split_vs_exact_relative_l2"] = 1.0
    assert "split-BF16 gradient metric mismatch" in tool.verify_result(ROOT, mutated)


def test_verifier_rejects_source_hash_tampering(result: dict) -> None:
    mutated = copy.deepcopy(result)
    mutated["source_sha256"][tool.L120_SOURCES[0]] = "0" * 64
    assert "source hash mismatch" in tool.verify_result(ROOT, mutated)


def test_verifier_rejects_verdict_tampering(result: dict) -> None:
    mutated = copy.deepcopy(result)
    mutated["verdict"] = "FAIL"
    assert "verdict is not PASS" in tool.verify_result(ROOT, mutated)


def test_verifier_rejects_extrapolation_tampering(result: dict) -> None:
    mutated = copy.deepcopy(result)
    mutated["corrected_extrapolation"][0]["corrected_estimated_per_rank_rss_gib"] += 1.0
    assert "corrected extrapolation mismatch" in tool.verify_result(ROOT, mutated)


def test_fit_linear_recovers_synthetic_coefficients() -> None:
    rows = []
    for cells in (1000, 2000, 4000):
        for steps in (2, 4, 8):
            saved = steps * (13.0 + 0.25 * cells) + 0.5 * cells + 7.0
            rows.append({"cells": cells, "steps": steps, "saved_bytes": saved})
    model = tool.fit_linear(rows)
    assert model["fixed_bytes_per_step"] == pytest.approx(13.0)
    assert model["bytes_per_cell_per_step"] == pytest.approx(0.25)
    assert model["one_time_bytes_per_cell"] == pytest.approx(0.5)
    assert model["one_time_bytes_constant"] == pytest.approx(7.0)
    assert model["r2"] == pytest.approx(1.0)


def test_relative_l2_zero_reference_contract() -> None:
    assert tool.relative_l2([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert tool.relative_l2([1.0, 0.0], [0.0, 0.0]) == float("inf")
