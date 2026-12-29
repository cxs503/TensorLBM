"""Contract tests for the forward/reverse AD duality evidence gate."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.theme_adapp_1229_2004_61_forward_reverse_duality import (  # noqa: E402
    CASE_BUILDERS,
    CASE_NAMES,
    FD_STEP,
    JVP_FD_LIMIT,
    JVP_VJP_LIMIT,
    MIN_NORM,
    SCHEMA,
    TASK_KEY,
    evaluate_case,
    main,
    render_markdown,
    verify_payload,
)

EVIDENCE = ROOT / "docs/theme-adapp-1229-2004-61/theme_adapp_1229_2004_61_results.json"


@pytest.fixture(scope="module")
def archived() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("builder", CASE_BUILDERS, ids=CASE_NAMES)
def test_numerical_case_passes_all_predeclared_gates(builder) -> None:
    row = evaluate_case(builder())
    assert row["pass"] is True
    assert row["jvp_vjp_rel"] <= JVP_VJP_LIMIT
    assert row["jvp_fd_rel"] <= JVP_FD_LIMIT
    assert row["jvp_norm"] > MIN_NORM
    assert row["vjp_norm"] > MIN_NORM
    assert row["fd_step"] == FD_STEP


def test_archived_evidence_has_expected_coverage(archived: dict) -> None:
    assert archived["schema"] == SCHEMA
    assert archived["task_key"] == TASK_KEY
    assert [row["name"] for row in archived["rows"]] == list(CASE_NAMES)
    assert archived["summary"]["cases"] == 10
    assert archived["summary"]["passed"] == 10
    assert archived["summary"]["failed"] == 0
    assert archived["summary"]["all_pass"] is True
    assert archived["verdict"] == {
        "pass": True,
        "review_status": "pending_independent_review",
    }
    assert archived["summary"]["max_jvp_vjp_rel"] <= JVP_VJP_LIMIT
    assert archived["summary"]["max_jvp_fd_rel"] <= JVP_FD_LIMIT


def test_soft_weight_tangents_preserve_the_band_topology() -> None:
    for index in (4, 5):
        problem = CASE_BUILDERS[index]()
        weight = problem.inputs[1]
        tangent = problem.tangents[1]
        assert torch.count_nonzero(tangent[weight >= 1.0]) == 0
        assert torch.count_nonzero(tangent[weight < 1.0]) > 0


def test_zero_tangent_has_zero_jvp() -> None:
    problem = CASE_BUILDERS[0]()
    zeros = tuple(torch.zeros_like(value) for value in problem.inputs)
    _, tangent = torch.autograd.functional.jvp(
        problem.fn, problem.inputs, zeros, create_graph=False, strict=True
    )
    outputs = tangent if isinstance(tangent, tuple) else (tangent,)
    assert all(torch.count_nonzero(value) == 0 for value in outputs)


def test_verify_payload_accepts_archived_evidence(archived: dict) -> None:
    summary = verify_payload(archived)
    assert summary["all_pass"] is True
    assert summary["cases"] == 10
    assert summary["passed"] == 10


def test_archived_hashes_match_fresh_evaluation(archived: dict) -> None:
    for builder, row in zip(CASE_BUILDERS, archived["rows"], strict=True):
        fresh = evaluate_case(builder())
        assert fresh["input_sha256"] == row["input_sha256"]
        assert fresh["tangent_sha256"] == row["tangent_sha256"]
        assert fresh["cotangent_sha256"] == row["cotangent_sha256"]


def test_verify_payload_rejects_tampered_config(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["config"]["grid"] = [6, 6, 6]
    with pytest.raises(ValueError, match="config grid mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_input_spec(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][0]["input_spec"][0]["shape"][1] = 6
    with pytest.raises(ValueError, match="input spec mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_output_spec(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][4]["output_spec"].pop()
    with pytest.raises(ValueError, match="output spec mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_non_object_row(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][0] = "not an object"
    with pytest.raises(ValueError, match="rows must be objects"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_metric(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][0]["jvp_vjp_rel"] = 1.0
    with pytest.raises(ValueError, match="jvp-vjp"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_fd_loss(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][0]["loss_plus"] += 1.0
    with pytest.raises(ValueError, match="fd"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_summary(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["summary"]["passed"] -= 1
    with pytest.raises(ValueError, match="summary passed mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_verdict(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["verdict"]["pass"] = False
    with pytest.raises(ValueError, match="verdict does not match"):
        verify_payload(payload)


def test_verify_payload_rejects_schema_tamper(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["schema"] = "wrong/v0"
    with pytest.raises(ValueError, match="unexpected schema"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_threshold(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["thresholds"]["jvp_vjp_rel"] = 1.0
    with pytest.raises(ValueError, match="thresholds do not match"):
        verify_payload(payload)


def test_verify_payload_rejects_deleted_row_even_with_summary_rewritten(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"].pop()
    payload["summary"]["cases"] = 9
    payload["summary"]["passed"] = 9
    with pytest.raises(ValueError, match="row count mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_task_key(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["task_key"] = "another_task"
    with pytest.raises(ValueError, match="unexpected task key"):
        verify_payload(payload)


def test_verify_payload_rejects_tampered_hash(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    payload["rows"][0]["input_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="invalid input_sha256"):
        verify_payload(payload)


def test_report_is_generated_from_evidence_and_stays_bounded(archived: dict) -> None:
    markdown = render_markdown(archived)
    assert "Cases: 10; passed: 10; failed: 0" in markdown
    assert "Independent review is pending" in markdown
    assert "not a physical-flow validation" in markdown
    assert markdown.count("| periodic_bgk_split |") == 1
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_cli_check_returns_zero_for_archived_evidence(capsys) -> None:
    assert main(["--check", str(EVIDENCE)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["all_pass"] is True


def test_verifier_does_not_mutate_input(archived: dict) -> None:
    payload = copy.deepcopy(archived)
    original = copy.deepcopy(payload)
    verify_payload(payload)
    assert payload == original
