"""Regression and tamper-detection tests for the BF16 MRT/cumulant audit."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.theme_adapp_1229_1835_85_bf16_vjp_mrt_cumulant import (
    ACCUMULATION_DELTA_LIMIT,
    REVIEW_STATUS,
    ROLLOUT_GRADIENT_LIMIT,
    SCHEMA,
    SCENARIOS,
    TASK_KEY,
    Scenario,
    _BF16BackwardMode,
    _relative_l2,
    evaluate_scenario,
    render_markdown,
    run_matrix_probe,
    run_operator_probe,
    verify_payload,
)

EVIDENCE = ROOT / "docs/theme_adapp_1229_1835_85/results.json"
SMALL_MRT = Scenario("small_mrt", "mrt", steps=2, grid=(4, 4, 4))
SMALL_CUMULANT = Scenario(
    "small_cumulant_closures", "cumulant", closures=True, steps=2, grid=(4, 4, 4)
)
SMALL_BGK = Scenario("small_bgk_weight", "bgk", solid="weight", steps=2, grid=(4, 4, 4))


@pytest.fixture(scope="module")
def payload():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_archived_evidence_records_the_falsified_hypothesis(payload):
    assert payload["schema"] == SCHEMA
    assert payload["task_key"] == TASK_KEY
    assert payload["summary"] == {
        "scenarios": 9,
        "directions": 36,
        "passed_scenarios": 0,
        "failed_scenarios": 9,
        "passed_directions": 20,
        "failed_directions": 16,
        "triple_passed_directions": 29,
        "triple_failed_directions": 7,
        "split_gemm_only_passed_directions": 32,
        "triple_gemm_only_passed_directions": 36,
    }
    assert payload["verdict"] == {"pass": False, "review_status": REVIEW_STATUS}


def test_verify_payload_accepts_the_honest_fail(payload):
    summary = verify_payload(payload)
    assert summary["failed_directions"] == 16
    assert summary["triple_gemm_only_passed_directions"] == 36


def test_matrix_and_operator_bounds_pass(payload):
    assert payload["matrix"]["pass"] is True
    assert payload["operator"]["pass"] is True
    assert len(payload["matrix"]["cases"]) == 3
    for row in payload["matrix"]["cases"]:
        assert row["pass"] is True
        for item in row["variants"].values():
            assert item["within_bound"] is True
            assert item["finite"] is True
            assert item["forward_bitwise_equal"] is True
    for row in payload["operator"]["rows"].values():
        assert row["within_bound"] is True
        assert row["fp32_roundtrip_within_limit"] is True


def test_verify_payload_rejects_tampered_metric(payload):
    tampered = copy.deepcopy(payload)
    row = tampered["rollout"]["rows"][0]
    item = next(value for value in row["directions"].values() if value["pass"])
    item["split_bf16_fp64_relative_l2"] = 1.0e-2
    with pytest.raises(ValueError, match="direction verdict mismatch"):
        verify_payload(tampered)


def test_verify_payload_rejects_tampered_summary(payload):
    tampered = copy.deepcopy(payload)
    tampered["summary"]["failed_directions"] -= 1
    with pytest.raises(ValueError, match="summary does not match"):
        verify_payload(tampered)


def test_verify_payload_rejects_overstated_verdict(payload):
    tampered = copy.deepcopy(payload)
    tampered["verdict"]["pass"] = True
    with pytest.raises(ValueError, match="verdict does not match"):
        verify_payload(tampered)


def test_verify_payload_rejects_schema_tamper(payload):
    tampered = copy.deepcopy(payload)
    tampered["schema"] = "wrong/v0"
    with pytest.raises(ValueError, match="unexpected schema"):
        verify_payload(tampered)


def test_verify_payload_rejects_threshold_tamper(payload):
    tampered = copy.deepcopy(payload)
    tampered["config"]["rollout_gradient_limit"] = 1.0
    with pytest.raises(ValueError, match="thresholds or configuration"):
        verify_payload(tampered)


def test_verify_payload_rejects_deleted_row(payload):
    tampered = copy.deepcopy(payload)
    tampered["rollout"]["rows"].pop()
    with pytest.raises(ValueError, match="row coverage or order"):
        verify_payload(tampered)


def test_verify_payload_rejects_task_key_tamper(payload):
    tampered = copy.deepcopy(payload)
    tampered["task_key"] = "another_task"
    with pytest.raises(ValueError, match="unexpected task key"):
        verify_payload(tampered)



def test_verify_payload_rejects_relaxed_matrix_bound(payload):
    tampered = copy.deepcopy(payload)
    tampered["matrix"]["cases"][0]["variants"]["split_bf16_fp64"]["normalized_bound"] = 1.0
    with pytest.raises(ValueError, match="matrix bound does not match"):
        verify_payload(tampered)


def test_verify_payload_rejects_nonfinite_diagnostic(payload):
    tampered = copy.deepcopy(payload)
    tampered["rollout"]["rows"][0]["diagnostics"]["reference"]["final_finite"] = False
    with pytest.raises(ValueError, match="nonfinite rollout diagnostic"):
        verify_payload(tampered)

def test_report_is_generated_from_evidence_and_stays_bounded(payload):
    markdown = render_markdown(payload)
    assert "failed: 16" in markdown
    assert "36/36" in markdown
    assert "pending independent review" in markdown
    assert "does not validate a physical flow" in markdown
    assert markdown.count("| bgk_periodic |") == 2
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_verifier_does_not_mutate_input(payload):
    original = copy.deepcopy(payload)
    verify_payload(payload)
    assert payload == original


def test_small_mrt_periodic_case_is_finite_and_recovers_with_gemm_only_triple():
    row = evaluate_scenario(SMALL_MRT)
    assert row["loss_bitwise_equal"] is True
    assert row["final_state_bitwise_equal"] is True
    assert set(row["directions"]) == {"state", "tau", "rate1", "rate2"}
    for item in row["directions"].values():
        assert item["finite"] is True
        assert item["triple_gemm_only_within_limit"] is True


def test_small_cumulant_closure_case_is_finite_and_recovers_with_gemm_only_triple():
    row = evaluate_scenario(SMALL_CUMULANT)
    assert row["loss_bitwise_equal"] is True
    assert row["final_state_bitwise_equal"] is True
    assert set(row["directions"]) == {"state", "tau", "rate1", "rate2", "inlet"}
    for item in row["directions"].values():
        assert item["finite"] is True
        assert item["triple_gemm_only_within_limit"] is True


def test_small_bgk_weight_case_exposes_a_sensitive_parameter_direction():
    row = evaluate_scenario(SMALL_BGK)
    tau = row["directions"]["tau"]
    assert tau["finite"] is True
    assert tau["pass"] is False
    assert tau["triple_gemm_only_within_limit"] is True
    assert row["diagnostics"]["split_bf16_fp64"]["matmul_calls"] > 0
    assert row["diagnostics"]["split_bf16_fp64"]["gradient_hook_calls"] > 0


def test_gemm_only_mode_does_not_quantize_non_matrix_gradients():
    mode = _BF16BackwardMode(accumulation="fp64", terms=2, quantize_non_matmul=False)
    a = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
    x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    with mode:
        y = a @ x
        z = y.square().sum()
    torch.autograd.grad(z, (a, x))
    assert mode.matmul_calls == 1
    assert mode.hook_calls == 0


def test_negative_control_one_percent_gradient_tamper_exceeds_limit():
    reference = torch.ones(64, dtype=torch.float64)
    tampered = reference + 1.0e-2
    assert _relative_l2(tampered, reference) > ROLLOUT_GRADIENT_LIMIT


def test_matrix_probe_small_n_passes():
    result = run_matrix_probe(n=64)
    assert result["pass"] is True
    assert [row["name"] for row in result["cases"]] == [
        "bgk_moment_P",
        "bgk_packed_M",
        "mrt_relaxation",
    ]


def test_operator_probe_passes():
    result = run_operator_probe()
    assert result["pass"] is True
    assert result["samples"] == 4096
    assert set(result["rows"]) == {"terms_1", "terms_2", "terms_3"}


def test_invalid_scenario_is_rejected():
    with pytest.raises(ValueError, match="unknown collision"):
        Scenario("bad", "not_a_collision")
    with pytest.raises(ValueError, match="grid dimensions"):
        Scenario("bad", "bgk", grid=(2, 4, 4))


def test_invalid_mode_configuration_is_rejected():
    with pytest.raises(ValueError, match="accumulation"):
        _BF16BackwardMode(accumulation="fp16", terms=2)
    with pytest.raises(ValueError, match="terms"):
        _BF16BackwardMode(accumulation="fp64", terms=0)


def test_predeclared_limits_are_not_relaxed(payload):
    config = payload["config"]
    assert config["rollout_gradient_limit"] == ROLLOUT_GRADIENT_LIMIT == 5.0e-3
    assert config["accumulation_delta_limit"] == ACCUMULATION_DELTA_LIMIT == 1.0e-5
    assert [scenario.name for scenario in SCENARIOS] == [
        row["scenario"] for row in payload["rollout"]["rows"]
    ]
