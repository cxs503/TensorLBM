from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from tensorlbm.suboff_shape_opt import project_volume

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-0248-04_project_volume_contract_audit.py"
SPEC = importlib.util.spec_from_file_location("project_volume_contract_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)
REFERENCE = AUDIT._load_reference_tool()


@pytest.mark.parametrize(
    "case", AUDIT.invalid_cases(), ids=[case["name"] for case in AUDIT.invalid_cases()]
)
def test_invalid_inputs_fail_closed(case: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        project_volume(**copy.deepcopy(case["kwargs"]))


def test_historical_implementation_has_at_least_twelve_bad_accepts() -> None:
    rows = [AUDIT._measure_invalid(case) for case in AUDIT.invalid_cases()]
    assert sum(row["baseline_bad_accept"] for row in rows) >= 12
    assert all(row["repaired_contract_ok"] for row in rows)


def test_existing_208_feasible_cases_are_preserved() -> None:
    rows = AUDIT._measure_regression(REFERENCE)
    assert len(rows) == 208
    assert all(row["pass"] for row in rows)
    assert max(row["coord_diff"] for row in rows) <= AUDIT.COORD_ATOL
    assert max(row["residual"] for row in rows) <= AUDIT.BAND_ATOL


@pytest.mark.parametrize(
    "case", AUDIT.extreme_cases(), ids=[case["name"] for case in AUDIT.extreme_cases()]
)
def test_finite_extreme_scale_cases(case: dict) -> None:
    row = AUDIT._measure_extreme(case)
    assert row["finite"] is True
    assert row["box_ok"] is True
    assert row["semantic_ok"] is True
    assert row["pass"] is True


@pytest.mark.parametrize(
    "case", REFERENCE.control_cases(), ids=[case["name"] for case in REFERENCE.control_cases()]
)
def test_existing_control_semantics(case: dict) -> None:
    projected = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
    expected = REFERENCE._expected_control(case)
    assert max(abs(projected[name] - expected[name]) for name in projected) <= AUDIT.COORD_ATOL


def test_audit_payload_passes_all_predeclared_gates() -> None:
    payload = AUDIT.build_payload()
    assert payload["summary"]["passed"] is True
    assert payload["summary"]["baseline_bad_accepts"] >= 12
    assert payload["summary"]["repaired_contract_rejects"] == 23
    assert payload["summary"]["regression_pass"] == 208
    assert payload["summary"]["controls_pass"] == 8
    assert payload["summary"]["extremes_pass"] == 10


def test_verifier_accepts_real_payload() -> None:
    assert AUDIT.verify_payload(AUDIT.build_payload()) == []


def test_verifier_rejects_summary_mutation() -> None:
    payload = AUDIT.build_payload()
    payload["summary"]["regression_pass"] = 207
    assert "summary" in AUDIT.verify_payload(payload)


def test_verifier_rejects_raw_row_mutation() -> None:
    payload = AUDIT.build_payload()
    payload["invalid_cases"][0]["repaired_contract_ok"] = False
    assert "invalid_cases" in AUDIT.verify_payload(payload)


def test_serialization_is_deterministic_and_json_safe() -> None:
    payload = AUDIT.build_payload()
    text = AUDIT.serialize(payload)
    assert text == AUDIT.serialize(json.loads(text))
    assert text.endswith("\n")


def _run_cli(path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", "--output", str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_check_accepts_real_payload(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text(AUDIT.serialize(AUDIT.build_payload()), encoding="utf-8")
    completed = _run_cli(path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["passed"] is True


def test_cli_check_rejects_mutated_payload(tmp_path: Path) -> None:
    payload = AUDIT.build_payload()
    payload["extreme_cases"][0]["pass"] = False
    path = tmp_path / "mutated.json"
    path.write_text(AUDIT.serialize(payload), encoding="utf-8")
    completed = _run_cli(path)
    assert completed.returncode == 1
    assert json.loads(completed.stdout)["passed"] is False


def test_unrepresentable_feasible_band_fails_closed() -> None:
    ulp = math.ulp(1.0)
    x = {"a": 1.0 + 2.0 * ulp, "b": 1.0 + 2.0 * ulp}
    gv = {"a": 2.0e300, "b": -3.0e300}
    lo = {"a": 1.0 + ulp, "b": 1.0 + ulp}
    hi = {"a": 1.0 + 2.0 * ulp, "b": 1.0 + 2.0 * ulp}
    with pytest.raises(ValueError, match="absolute feasibility tolerance"):
        project_volume(x, gv, 0.1 * ulp * 3.0e300, lo, hi)


def test_random_finite_cases_never_return_silently_infeasible_points() -> None:
    rng = random.Random(20261230)
    for _ in range(250):
        names = [f"x{index}" for index in range(rng.randint(1, 5))]
        lo = {name: rng.uniform(-2.0, 0.8) for name in names}
        hi = {name: rng.uniform(1.2, 3.0) for name in names}
        x = {name: rng.uniform(lo[name] - 2.0, hi[name] + 2.0) for name in names}
        gv = {
            name: (1.0 if rng.random() < 0.5 else -1.0) * 10.0 ** rng.uniform(-100.0, 100.0)
            for name in names
        }
        tol = 10.0 ** rng.uniform(-12.0, -1.0)
        try:
            projected = project_volume(x, gv, tol, lo, hi)
        except ValueError:
            continue
        assert all(math.isfinite(value) for value in projected.values())
        assert all(lo[name] - 1.0e-12 <= projected[name] <= hi[name] + 1.0e-12 for name in names)
        displacement = math.fsum(gv[name] * (projected[name] - 1.0) for name in names)
        d_min = math.fsum(
            gv[name] * ((lo[name] if gv[name] >= 0.0 else hi[name]) - 1.0) for name in names
        )
        d_max = math.fsum(
            gv[name] * ((hi[name] if gv[name] >= 0.0 else lo[name]) - 1.0) for name in names
        )
        if not (d_min > tol or d_max < -tol):
            assert abs(displacement) <= tol + 1.0e-12


def test_unrepresentable_integer_is_normalized_to_value_error() -> None:
    kwargs = AUDIT._base()
    kwargs["x"] = {"a": 10**10000, "b": 1.0}
    with pytest.raises(ValueError, match="representable as a finite float"):
        project_volume(**kwargs)
