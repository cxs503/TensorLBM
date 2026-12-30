"""Regression and tamper-detection tests for the force-objective AD/FD gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme_adapp_1229_2348_23_force_gradient.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_2348_23_force_gradient", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)

EVIDENCE = ROOT / "docs" / "theme_adapp_1229_2348_23" / "results.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_archived_evidence_is_complete_and_green(payload: dict) -> None:
    summary = audit.verify_payload(payload)
    assert summary == {
        "directions": 20,
        "passed_directions": 20,
        "failed_directions": 0,
        "rollouts": 4,
        "passed_rollouts": 4,
        "failed_rollouts": 0,
        "max_force_history_rel": 0.0,
        "max_gradient_chain_rel": 4.1231927290767537e-16,
        "max_ad_fd_rel": 1.5952759514912526e-08,
        "all_finite": True,
        "all_nonzero": True,
        "pass": True,
    }
    assert payload["verdict"] == {
        "pass": True,
        "review_status": "pending_independent_review",
    }


@pytest.mark.parametrize("row", audit.EXPECTED_ROWS)
def test_each_declared_direction_passes(payload: dict, row: tuple[str, str, str]) -> None:
    scenario, collision, direction = row
    selected = next(
        item
        for item in payload["rows"]
        if item["scenario"] == scenario
        and item["collision"] == collision
        and item["direction"] == direction
    )
    assert selected["pass"] is True
    assert selected["finite"] is True
    assert selected["nonzero"] is True
    assert abs(selected["gemm_gradient"]) > audit.NONZERO_LIMIT
    assert selected["gradient_chain_rel"] <= audit.GRADIENT_REL_LIMIT
    assert all(
        value <= audit.AD_FD_REL_LIMIT for value in selected["ad_fd_rel"].values()
    )


@pytest.mark.parametrize(
    ("scenario", "collision"),
    [(scenario.name, collision) for scenario, collision, _ in audit.CASE_SPECS],
)
def test_each_force_history_matches_eager(
    payload: dict, scenario: str, collision: str
) -> None:
    selected = next(
        item
        for item in payload["rollouts"]
        if item["scenario"] == scenario and item["collision"] == collision
    )
    assert selected["pass"] is True
    assert selected["force_history_max_rel"] <= audit.FORCE_REL_LIMIT
    assert len(selected["force_history_gemm"]) == audit.STEPS
    assert len(selected["force_history_eager"]) == audit.STEPS


def test_negative_controls_are_real(payload: dict) -> None:
    assert payload["negative_controls"] == {
        "force_history_delta": 1.0e-3,
        "force_history_detected": True,
        "gradient_delta": 1.0e-3,
        "gradient_detected": True,
    }


def test_verify_rejects_tampered_gradient(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["gemm_gradient"] += 1.0e-3
    with pytest.raises(ValueError, match="row gradient_chain_rel mismatch"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_fd_value(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["fd"]["h1e-04"] += 1.0e-3
    with pytest.raises(ValueError, match="row ad_fd_rel mismatch"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_force_history(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rollouts"][0]["force_history_gemm"][0] += 1.0e-3
    with pytest.raises(ValueError, match="rollout force_history_max_rel mismatch"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_summary(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["passed_directions"] -= 1
    with pytest.raises(ValueError, match="summary does not match"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_verdict(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["verdict"]["pass"] = False
    with pytest.raises(ValueError, match="verdict does not match"):
        audit.verify_payload(tampered)


def test_verify_rejects_schema_tamper(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["schema"] = "wrong/v0"
    with pytest.raises(ValueError, match="unexpected schema"):
        audit.verify_payload(tampered)


def test_verify_rejects_threshold_tamper(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["config"]["thresholds"]["ad_fd_rel"] = 1.0
    with pytest.raises(ValueError, match="thresholds do not match"):
        audit.verify_payload(tampered)


def test_verify_rejects_deleted_row_even_with_summary_rewritten(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"].pop()
    tampered["summary"]["directions"] = 19
    tampered["summary"]["passed_directions"] = 19
    with pytest.raises(ValueError, match="row coverage or order"):
        audit.verify_payload(tampered)


def test_verify_rejects_reordered_rows(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0], tampered["rows"][1] = tampered["rows"][1], tampered["rows"][0]
    with pytest.raises(ValueError, match="row coverage or order"):
        audit.verify_payload(tampered)


def test_verify_rejects_duplicate_row(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][1] = copy.deepcopy(tampered["rows"][0])
    with pytest.raises(ValueError, match="row coverage or order"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_input_hash(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["config"]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="input hash does not match"):
        audit.verify_payload(tampered)


def test_verify_rejects_tampered_source_commit(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["source_commit"] = "xyz"
    with pytest.raises(ValueError, match="unexpected source commit"):
        audit.verify_payload(tampered)


def test_verify_rejects_missing_fd_step(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    del tampered["rows"][0]["fd"]["h1e-05"]
    with pytest.raises(ValueError, match="FD coverage mismatch"):
        audit.verify_payload(tampered)


def test_verify_rejects_nonfinite_metric(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["gemm_gradient"] = float("nan")
    with pytest.raises(ValueError, match="row gemm_gradient mismatch"):
        audit.verify_payload(tampered)


def test_verifier_does_not_mutate_input(payload: dict) -> None:
    original = copy.deepcopy(payload)
    audit.verify_payload(payload)
    assert payload == original


def test_render_markdown_is_generated_from_evidence(payload: dict) -> None:
    markdown = audit.render_markdown(payload)
    assert "directions: 20; passed: 20; failed: 0" in markdown
    assert "maximum AD/FD relative difference: 1.595e-08" in markdown
    assert "pending_independent_review" in markdown
    assert "does not establish grid convergence" in markdown
    assert markdown.count("| periodic | mrt |") == 7
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_cli_check_accepts_archived_evidence(payload: dict, capsys) -> None:
    rc = audit.main(["--check", "--output", str(EVIDENCE)])
    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out)["pass"] is True
    assert captured.err == ""


def test_cli_generation_roundtrip_and_check(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    rc = audit.main(
        [
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--git-sha",
            "a" * 40,
        ]
    )
    assert rc == 0
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert audit.verify_payload(generated)["pass"] is True
    assert generated["source_commit"] == "a" * 40
    assert markdown.read_text(encoding="utf-8").startswith("# MRT/cumulant")
    assert audit.main(["--check", "--output", str(output)]) == 0


def test_cli_check_rejects_tampered_report(tmp_path: Path, payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["gemm_gradient"] += 1.0e-3
    output = tmp_path / "tampered.json"
    output.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="row gradient_chain_rel mismatch"):
        audit.main(["--check", "--output", str(output)])


def test_expected_row_coverage_is_unique_and_complete() -> None:
    assert len(audit.EXPECTED_ROWS) == 20
    assert len(set(audit.EXPECTED_ROWS)) == 20
    assert {direction for _, _, direction in audit.EXPECTED_ROWS} == {
        "tau",
        "s_e",
        "s_eps",
        "s_q",
        "s_pi",
        "omega_b",
        "omega_even",
        "radius",
        "inlet",
    }


def test_predeclared_thresholds_are_not_relaxed() -> None:
    assert audit.FORCE_REL_LIMIT == 1.0e-12
    assert audit.GRADIENT_REL_LIMIT == 1.0e-9
    assert audit.AD_FD_REL_LIMIT == 1.0e-6
    assert audit.FD_STEPS == (1.0e-4, 1.0e-5)
