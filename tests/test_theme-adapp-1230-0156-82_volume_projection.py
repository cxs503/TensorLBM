"""Regression and independent-reference tests for the volume-band projection."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorlbm.suboff_shape_opt import project_volume

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-0156-82_volume_projection_audit.py"
SPEC = importlib.util.spec_from_file_location("volume_projection_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(scope="module")
def fixed_payload() -> dict:
    return AUDIT.run_audit("fixed")


@pytest.fixture(scope="module")
def baseline_payload() -> dict:
    return AUDIT.run_audit("baseline")


def test_fixed_summary_meets_predeclared_gates(fixed_payload: dict) -> None:
    summary = fixed_payload["summary"]
    assert summary["passed"] is True
    assert summary["legacy_defect_cases"] == 8
    assert summary["fixed_feasible_pass"] == summary["fixed_feasible_total"] == 208
    assert summary["max_fixed_residual"] <= AUDIT.BAND_RTOL
    assert summary["reference_max_coord_diff"] <= AUDIT.REFERENCE_ATOL
    assert summary["controls_pass"] == summary["controls_total"] == 8


def test_baseline_reproduces_predeclared_defects(baseline_payload: dict) -> None:
    summary = baseline_payload["summary"]
    assert summary["defect_reproduced"] is True
    assert summary["legacy_defect_cases"] == 8
    assert summary["fixed_feasible_pass"] < summary["fixed_feasible_total"]
    assert summary["max_fixed_residual"] > 1.0e-3


def test_random_inventory_is_complete_and_deterministic(fixed_payload: dict) -> None:
    rows = fixed_payload["feasible_cases"]
    assert len(rows) == 208
    assert [row["name"] for row in rows[8:]] == [
        f"random_{i:03d}" for i in range(AUDIT.RANDOM_CASES)
    ]
    assert AUDIT._random_feasible_cases(10) == AUDIT._random_feasible_cases(10)


def test_every_feasible_case_respects_box_and_band(fixed_payload: dict) -> None:
    for row in fixed_payload["feasible_cases"]:
        assert row["box_ok"] is True, row["name"]
        assert row["band_ok"] is True, row["name"]
        assert row["residual"] <= AUDIT.BAND_RTOL, row["name"]


def test_every_feasible_case_matches_independent_reference(fixed_payload: dict) -> None:
    for row in fixed_payload["feasible_cases"]:
        assert row["reference_max_coord_diff"] <= AUDIT.REFERENCE_ATOL, row["name"]


@pytest.mark.parametrize("index", range(8))
def test_deterministic_counterexample_has_exact_boundary_projection(fixed_payload: dict, index: int) -> None:
    row = fixed_payload["feasible_cases"][index]
    assert row["legacy"]["residual"] > 1.0e-3
    assert row["volume"] == pytest.approx(0.99 if index < 6 else 1.01, abs=1.0e-12)


@pytest.mark.parametrize("index", range(8))
def test_control_semantics(fixed_payload: dict, index: int) -> None:
    row = fixed_payload["controls"][index]
    assert row["matches_expected"] is True, row["name"]


def test_lower_active_box_face_counterexample() -> None:
    case = AUDIT.deterministic_cases()[0]
    actual = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
    assert actual == pytest.approx({"a": 1.2, "b": 1.105}, abs=1.0e-12)
    assert AUDIT._volume(actual, case["gv"]) == pytest.approx(0.99, abs=1.0e-12)


def test_upper_active_box_face_counterexample() -> None:
    case = AUDIT.deterministic_cases()[6]
    actual = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
    assert actual == pytest.approx({"a": 0.8, "b": 0.895}, abs=1.0e-12)
    assert AUDIT._volume(actual, case["gv"]) == pytest.approx(1.01, abs=1.0e-12)


def test_zero_gradient_returns_box_projection() -> None:
    case = AUDIT.control_cases()[0]
    assert project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"]) == {
        "a": 0.8,
        "b": 1.2,
    }


def test_inside_band_is_unchanged() -> None:
    case = AUDIT.control_cases()[1]
    assert project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"]) == case["x"]


def test_infeasible_upper_band_returns_box_projection() -> None:
    case = AUDIT.control_cases()[2]
    assert project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"]) == {
        "a": 1.15,
        "b": 1.15,
    }


def test_infeasible_lower_band_returns_box_projection() -> None:
    case = AUDIT.control_cases()[3]
    assert project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"]) == {
        "a": 0.85,
        "b": 0.85,
    }


def test_projection_does_not_mutate_inputs() -> None:
    case = copy.deepcopy(AUDIT.deterministic_cases()[0])
    before = copy.deepcopy(case)
    project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
    assert case == before


def test_serialization_is_deterministic(fixed_payload: dict) -> None:
    text = AUDIT.serialize(fixed_payload)
    assert text == AUDIT.serialize(json.loads(text))
    assert text.endswith("\n")


def test_verifier_accepts_fixed_evidence(fixed_payload: dict) -> None:
    assert AUDIT.verify_payload(fixed_payload, "fixed") == []


def test_verifier_rejects_summary_mutation(fixed_payload: dict) -> None:
    payload = copy.deepcopy(fixed_payload)
    payload["summary"]["passed"] = False
    assert "passed" in AUDIT.verify_payload(payload, "fixed")


def test_verifier_rejects_raw_row_mutation(fixed_payload: dict) -> None:
    payload = copy.deepcopy(fixed_payload)
    payload["feasible_cases"][0]["band_ok"] = False
    payload["summary"]["fixed_feasible_pass"] -= 1
    errors = AUDIT.verify_payload(payload, "fixed")
    assert "flags:lower_active_1" in errors
    assert "fixed_feasible_pass" in errors


def test_markdown_contains_key_numbers(fixed_payload: dict) -> None:
    text = AUDIT.render_markdown(fixed_payload)
    assert "208/208" in text
    assert "8/8" in text
    assert f"{fixed_payload['summary']['reference_max_coord_diff']:.3e}" in text
    assert "Overall: PASS" in text


def _run_cli(mode: str, output: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(TOOL_PATH), "--mode", mode, "--check", "--output", str(output)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_check_accepts_fixed_evidence(fixed_payload: dict, tmp_path: Path) -> None:
    path = tmp_path / "fixed.json"
    path.write_text(AUDIT.serialize(fixed_payload), encoding="utf-8")
    completed = _run_cli("fixed", path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["passed"] is True


def test_cli_check_accepts_baseline_defect_evidence(baseline_payload: dict, tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    path.write_text(AUDIT.serialize(baseline_payload), encoding="utf-8")
    completed = _run_cli("baseline", path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["passed"] is True


def test_cli_check_rejects_mutated_evidence(fixed_payload: dict, tmp_path: Path) -> None:
    payload = copy.deepcopy(fixed_payload)
    payload["summary"]["reference_max_coord_diff"] = 1.0
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    completed = _run_cli("fixed", path)
    assert completed.returncode == 1
    assert json.loads(completed.stdout)["passed"] is False
