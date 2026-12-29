"""Contract, numerical, and tamper-detection tests for the second-order MRT/cumulant gate."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.theme_adapp_1229_1804_58_second_order_mrt_cumulant import (
    GRAD_CHAIN_LIMIT,
    HVP_CHAIN_LIMIT,
    HVP_FD_LIMIT,
    SCALAR_SECOND_LIMIT,
    SCENARIOS,
    Scenario,
    evaluate_case,
    render_markdown,
    verify_payload,
)

EVIDENCE = ROOT / "docs/theme_adapp_1229_1804_58/results.json"
SMALL = Scenario("small_periodic", 1, grid=(4, 4, 4))
SMALL_HARD = Scenario("small_hard", 2, solid="hard", grid=(4, 4, 4))
SMALL_SOFT = Scenario("small_soft", 2, solid="geometry", grid=(4, 4, 4))
SMALL_CLOSURES = Scenario("small_closures", 2, closures=True, grid=(4, 4, 4))
SMALL_WEIGHT = Scenario("small_weight", 2, solid="weight", grid=(4, 4, 4))


@pytest.fixture(
    scope="module",
    params=[
        (SMALL, "mrt", "tau"),
        (SMALL, "cumulant", "tau"),
        (SMALL, "mrt", "rate1"),
        (SMALL, "cumulant", "rate2"),
        (SMALL_HARD, "mrt", "state"),
        (SMALL_SOFT, "cumulant", "geometry"),
        (SMALL_CLOSURES, "mrt", "inlet"),
        (SMALL_WEIGHT, "cumulant", "weight"),
    ],
    ids=[
        "periodic-mrt-tau",
        "periodic-cumulant-tau",
        "periodic-mrt-rate",
        "periodic-cumulant-rate",
        "hard-mrt-state",
        "soft-cumulant-geometry",
        "closures-mrt-inlet",
        "weight-cumulant-field",
    ],
)
def numerical_case(request):
    scenario, collision, kind = request.param
    return evaluate_case(scenario, collision, kind)


def test_second_order_numerical_case(numerical_case):
    """Every selected direction must satisfy all four predeclared numerical gates."""
    metrics = numerical_case["metrics"]
    assert numerical_case["pass"] is True
    assert metrics["hvp_fd_rel_l2"] <= HVP_FD_LIMIT
    assert metrics["hvp_chain_rel_l2"] <= HVP_CHAIN_LIMIT
    assert metrics["grad_chain_rel_l2"] <= GRAD_CHAIN_LIMIT
    assert metrics["scalar_second_rel"] <= SCALAR_SECOND_LIMIT


def test_archived_evidence_has_expected_coverage():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert payload["summary"]["cases"] == 54
    assert payload["summary"]["passed"] == 54
    assert payload["summary"]["failed"] == 0
    assert payload["verdict"]["pass"] is True
    assert payload["verdict"]["review_status"] == "pending_independent_review"
    assert {row["collision"] for row in payload["rows"]} == {"mrt", "cumulant"}
    assert {row["scenario"] for row in payload["rows"]} == {s.name for s in SCENARIOS}


def test_verify_payload_accepts_archived_evidence():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    summary = verify_payload(payload)
    assert summary["all_pass"] is True
    assert summary["cases"] == 54


def test_verify_payload_rejects_tampered_metric():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["rows"][0]["metrics"]["hvp_fd_rel_l2"] = 1.0
    with pytest.raises(ValueError, match="row verdict mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_summary():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["summary"]["passed"] -= 1
    with pytest.raises(ValueError, match="summary does not match"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_verdict():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["verdict"]["pass"] = False
    with pytest.raises(ValueError, match="verdict does not match"):
        verify_payload(payload)


def test_verify_payload_rejects_schema_tamper():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["schema"] = "wrong/v0"
    with pytest.raises(ValueError, match="unexpected schema"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_threshold():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["thresholds"]["hvp_fd_rel_l2"] = 1.0
    with pytest.raises(ValueError, match="thresholds do not match"):
        verify_payload(payload)


def test_verify_payload_rejects_deleted_row_even_with_summary_rewritten():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["rows"].pop()
    payload["summary"]["cases"] = 53
    payload["summary"]["passed"] = 53
    with pytest.raises(ValueError, match="row coverage or order"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_task_key():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    payload["task_key"] = "another_task"
    with pytest.raises(ValueError, match="unexpected task key"):
        verify_payload(payload)


def test_invalid_parameter_kind_is_rejected():
    with pytest.raises(ValueError, match="not a parameter"):
        evaluate_case(SMALL, "mrt", "weight")


def test_unknown_collision_is_rejected():
    with pytest.raises(ValueError, match="unknown collision"):
        evaluate_case(SMALL, "not_a_collision", "tau")


def test_scenario_parameter_contract():
    assert SMALL.kinds == ("tau", "rate1", "rate2", "state")
    assert SMALL_SOFT.kinds[-1] == "geometry"
    assert SMALL_CLOSURES.kinds[-1] == "inlet"
    assert SMALL_WEIGHT.kinds[-1] == "weight"


def test_report_is_generated_from_evidence_and_stays_bounded():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    markdown = render_markdown(payload)
    assert "54; passed: 54; failed: 0" in markdown
    assert "pending independent review" in markdown
    assert "does not validate a physical flow" in markdown
    assert markdown.count("| periodic_1 |") == 8
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_verifier_does_not_mutate_input():
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    original = copy.deepcopy(payload)
    verify_payload(payload)
    assert payload == original
