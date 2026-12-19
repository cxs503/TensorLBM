"""Regression fixtures for evidence acceptance, not computed flow results."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

CASE = Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-SPHERE-DRAG-SN-RE400"
SPEC = spec_from_file_location("re400_acceptance", CASE / "acceptance.py")
assert SPEC is not None and SPEC.loader is not None
GATE = module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def arm(diameter=16, **changes):
    data = {
        "D": diameter,
        "re_eff": 400.0,
        "Cd_ref": 0.6118966062415383,
        "Cd": 0.6118966062415383,
        "diverged": False,
    }
    data.update(changes)
    return data


@pytest.mark.parametrize("diameter", [16, 20])
def test_case_reference_and_valid_arm(diameter):
    ref, rel, ok = GATE.evaluate_arm(arm(diameter), diameter)
    assert ref == pytest.approx(0.6118966062415383, rel=1e-14)
    assert rel == pytest.approx(0.0, abs=1e-14)
    assert ok


@pytest.mark.parametrize(
    "changes",
    [
        {"D": 20},
        {"re_eff": 320.0},
        {"Cd_ref": 2.785, "Cd": 2.785},
        {"Cd_ref": 0.0},
        {"Cd_ref": float("nan")},
        {"Cd": float("inf")},
        {"Cd": float("nan")},
        {"Cd": True},
        {"diverged": "false"},
        {"re_eff": "400"},
    ],
)
def test_invalid_evidence_is_rejected(changes):
    with pytest.raises(ValueError):
        GATE.evaluate_arm(arm(**changes), 16)


@pytest.mark.parametrize("tol", [0.09, -0.01, float("nan"), float("inf")])
def test_tolerance_cannot_be_weakened(tol):
    with pytest.raises(ValueError):
        GATE.evaluate_arm(arm(), 16, tol)


@pytest.mark.parametrize(
    "factor,diverged,expected",
    [
        (1.079, False, True),
        (1.081, False, False),
        (0.919, False, False),
        (1.0, True, False),
    ],
)
def test_original_cd_gate(factor, diverged, expected):
    data = arm(Cd=0.6118966062415383 * factor, diverged=diverged)
    assert GATE.evaluate_arm(data, 16)[2] is expected
