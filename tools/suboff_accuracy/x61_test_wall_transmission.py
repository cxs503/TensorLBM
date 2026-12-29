#!/usr/bin/env python3
"""Tests for the X61 analytic laminar-channel audit of the production wall treatment.

Run with::

    PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x61_test_wall_transmission.py -q
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x61_wall_transmission", ROOT / "tools/suboff_accuracy/x61_wall_transmission.py"
)
assert SPEC is not None and SPEC.loader is not None
x61 = importlib.util.module_from_spec(SPEC)
sys.modules["x61_wall_transmission"] = x61  # dataclasses need the module in sys.modules
SPEC.loader.exec_module(x61)

DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------
# analytic anchors
# --------------------------------------------------------------------------


def test_effective_height_matches_wall_planes() -> None:
    ny = 17
    height = x61.effective_height(ny)
    assert height == ny - 2 * x61.PAD
    # the half-way planes sit at PAD-0.5 and ny-PAD-0.5
    assert (ny - x61.PAD - 0.5) - (x61.PAD - 0.5) == pytest.approx(height)


def test_analytic_profile_is_symmetric_and_zero_at_the_walls() -> None:
    ny = 17
    profile = x61.analytic_profile(ny, 3.3e-4, 0.1)
    fluid = profile[x61.fluid_slice(ny)]
    assert torch.allclose(fluid, fluid.flip(0), atol=1e-18)
    centre = fluid[len(fluid) // 2]
    assert centre.item() == pytest.approx(3.3e-4 * x61.effective_height(ny) ** 2 / 0.8, rel=1e-12)
    # the parabola vanishes at the half-way planes: the first fluid cell sits at
    # y' = 0.5 and carries (a/2nu) * 0.5 * (H - 0.5)
    height = x61.effective_height(ny)
    first = fluid[0].item()
    assert first == pytest.approx(3.3e-4 / 0.2 * 0.5 * (height - 0.5), rel=1e-12)
    assert first / centre.item() == pytest.approx(
        (0.5 * (height - 0.5)) / (height * height / 4.0), rel=1e-12
    )


def test_wall_stress_and_total_force_are_the_channel_force_balance() -> None:
    ny, nx, nz, a = 17, 4, 4, 3.3e-4
    height = x61.effective_height(ny)
    tau = x61.analytic_wall_stress(ny, a)
    assert tau == pytest.approx(a * height / 2.0, rel=0.0, abs=0.0)
    assert 2.0 * tau * nx * nz == pytest.approx(a * height * nx * nz, rel=1e-15)


# --------------------------------------------------------------------------
# link builders
# --------------------------------------------------------------------------


def test_periodic_links_cover_the_wrap_cells() -> None:
    nz, ny, nx = 4, 17, 4
    solid = x61.channel_solid(nz, ny, nx, DEVICE)
    periodic, q = x61.periodic_halfway_links(solid)
    assert periodic.shape == (19, nz, ny, nx)
    assert torch.allclose(q, torch.full_like(q, 0.5))
    # direction (+1,-1,0) at the last x cell of the first fluid row wraps to x = 0
    direction = None
    for i in range(1, 19):
        if [int(v) for v in x61.C[i].tolist()] == [1, -1, 0]:
            direction = i
    assert direction is not None
    assert bool(periodic[direction, 0, x61.PAD, nx - 1]) is True


def test_production_link_builder_drops_the_wrap_links() -> None:
    deficit = x61.link_deficit(4, 17, 4, DEVICE)
    assert deficit["production_links"] < deficit["periodic_links"]
    assert deficit["missing_links"] > 0
    assert deficit["missing_fraction"] == pytest.approx(
        deficit["missing_links"] / deficit["periodic_links"]
    )


def test_no_solid_means_no_links() -> None:
    solid = torch.zeros((4, 9, 4), dtype=torch.bool, device=DEVICE)
    periodic, _ = x61.periodic_halfway_links(solid)
    assert int(periodic.sum().item()) == 0


# --------------------------------------------------------------------------
# documented validation claims
# --------------------------------------------------------------------------


def test_ittc_1957_matches_the_closed_form() -> None:
    for reynolds in (1.0e6, 2.0e6, 1.1647e7):
        expected = 0.075 / (math.log10(reynolds) - 2.0) ** 2
        assert x61.ittc_1957_friction(reynolds) == pytest.approx(expected, rel=1e-15)
    with pytest.raises(ValueError):
        x61.ittc_1957_friction(10.0)


def test_documented_claims_are_flagged_as_physically_impossible() -> None:
    check = x61.docstring_claim_check()
    assert check["verdict"] == "CLAIMS_BELOW_FRICTION_LINE"
    assert check["rows"]["ct_total_range_low"]["physically_possible_total_resistance"] is False
    assert check["rows"]["ct_total_range_high"]["physically_possible_total_resistance"] is False
    # the 0.0040 claim coincides with the friction line to four digits
    assert abs(check["rows"]["ct_total_0.0040"]["claimed_C_T"] - check["ittc_1957_C_F"]) < 1e-4


# --------------------------------------------------------------------------
# evaluation logic (fail-closed)
# --------------------------------------------------------------------------


def _arm(name: str, **overrides: object) -> x61.ArmResult:
    base = dict(
        name=name,
        description="",
        link_treatment="bfl",
        bfl_wall_mode="stationary",
        dtype="float64",
        grid=[4, 17, 4],
        steps=10,
        nu_collision=0.1,
        nu_wall=0.1,
        tau=0.8,
        body_force=3.3e-4,
        height=11,
        u_center_measured=1.0,
        u_center_analytic=1.0,
        u_center_ratio=1.0,
        profile_rms_rel=0.0,
        force_actual=1.0,
        force_analytic=1.0,
        force_bfl=1.0,
        force_law=0.0,
        law_applied=False,
        accounting_gap_rel=0.0,
        transmission_k=None,
        tau_actual=1.0,
        tau_analytic=1.0,
        tau_actual_ratio=1.0,
        cv_observer_force=0.0,
        cv_observer_ratio=0.0,
        body_impulse=1.0,
        window_momentum_change_rel=0.0,
        y_plus_near=0.2,
        finite=True,
        notes=[],
    )
    base.update(overrides)
    return x61.ArmResult(**base)  # type: ignore[arg-type]


def test_invalid_harness_is_rejected() -> None:
    results = [
        _arm("control", u_center_ratio=1.05),
        _arm("slip_matched", transmission_k=1.0, law_applied=True, force_law=1.0),
    ]
    evaluation = x61.evaluate(results)
    assert evaluation["harness_valid"] is False
    assert evaluation["verdict"] == "INVALID_HARNESS"
    assert evaluation["gates"]["control_profile"]["pass"] is False


def test_momentum_identity_gate_is_fail_closed() -> None:
    results = [
        _arm("control", tau_actual_ratio=1.0 + 1.0e-3),
        _arm("slip_matched", transmission_k=1.0, law_applied=True, force_law=1.0),
    ]
    evaluation = x61.evaluate(results)
    assert evaluation["gates"]["control_momentum_identity"]["pass"] is False
    assert evaluation["verdict"] == "INVALID_HARNESS"


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1.0, "NO_DOUBLE_TRANSMISSION"),
        (1.10, "NO_DOUBLE_TRANSMISSION"),
        (1.80, "DOUBLE_TRANSMISSION"),
        (2.10, "DOUBLE_TRANSMISSION"),
        (0.75, "OUTSIDE_PREREGISTERED_BANDS"),
        (1.40, "OUTSIDE_PREREGISTERED_BANDS"),
    ],
)
def test_verdict_bands_follow_the_preregistration(k: float, expected: str) -> None:
    results = [
        _arm("control"),
        _arm("slip_matched", transmission_k=k, law_applied=True, force_law=1.0 / k),
    ]
    assert x61.evaluate(results)["verdict"] == expected


def test_null_gate_requires_momentum_conservation() -> None:
    results = [
        _arm("control"),
        _arm("null", link_treatment="none", force_actual=0.5),
        _arm("slip_matched", transmission_k=1.0, law_applied=True, force_law=1.0),
    ]
    evaluation = x61.evaluate(results)
    assert evaluation["gates"]["null_momentum_conservation"]["pass"] is False
    assert evaluation["verdict"] == "INVALID_HARNESS"


# --------------------------------------------------------------------------
# micro runs (container smoke, a few hundred steps on a tiny grid)
# --------------------------------------------------------------------------


def test_control_micro_run_closes_the_momentum_identity() -> None:
    result = x61.run_arm(
        x61.DEFAULT_ARMS[0],
        nx=4,
        ny=9,
        nz=4,
        steps=300,
        nu_collision=0.2,
        body_force=1.0e-3,
    )
    assert result.finite
    assert abs(result.tau_actual_ratio - 1.0) <= 1.0e-6
    assert result.law_applied is False
    assert result.transmission_k is not None  # the law is still reported as a diagnostic


def test_null_micro_run_conserves_momentum() -> None:
    null_arm = [arm for arm in x61.DEFAULT_ARMS if arm.name == "null"][0]
    result = x61.run_arm(
        null_arm,
        nx=4,
        ny=9,
        nz=4,
        steps=200,
        nu_collision=0.2,
        body_force=1.0e-3,
    )
    assert result.finite
    assert abs(result.force_actual / result.body_impulse) <= 1.0e-6


def test_slip_micro_run_reports_an_exact_total_force() -> None:
    slip = [arm for arm in x61.DEFAULT_ARMS if arm.name == "slip_matched"][0]
    result = x61.run_arm(
        slip,
        nx=4,
        ny=9,
        nz=4,
        steps=300,
        nu_collision=0.2,
        body_force=1.0e-3,
    )
    assert result.finite
    assert result.law_applied is True
    assert abs(result.accounting_gap_rel) <= 1.0e-9


# --------------------------------------------------------------------------
# evidence integrity
# --------------------------------------------------------------------------


def test_check_evidence_detects_a_tampered_ratio() -> None:
    evidence = {
        "arms": [_arm("control").as_dict()],
        "evaluation": x61.evaluate([_arm("control")]),
        "docstring_claim_check": x61.docstring_claim_check(),
    }
    assert x61.check_evidence(evidence) == []
    tampered = json.loads(json.dumps(evidence))
    tampered["arms"][0]["u_center_ratio"] = 1.5
    problems = x61.check_evidence(tampered)
    assert any("u_center_ratio" in problem for problem in problems)


def test_check_evidence_detects_a_tampered_verdict() -> None:
    evidence = {
        "arms": [_arm("control").as_dict()],
        "evaluation": x61.evaluate([_arm("control")]),
        "docstring_claim_check": x61.docstring_claim_check(),
    }
    tampered = json.loads(json.dumps(evidence))
    tampered["evaluation"]["verdict"] = "NO_DOUBLE_TRANSMISSION"
    assert any("verdict" in problem for problem in x61.check_evidence(tampered))


def test_no_resistance_coefficient_is_reported() -> None:
    keys = set(_arm("control").as_dict())
    assert not any("ct" == key.lower() or "c_t" in key.lower() for key in keys)


def test_findings_are_derived_from_the_numbers() -> None:
    arms = [
        _arm("control", u_center_ratio=0.99, tau_actual_ratio=1.0),
        _arm("slip_matched", transmission_k=0.75, law_applied=True, force_law=1.0 / 0.75),
        _arm("slip_split", u_center_ratio=12.0, tau_actual_ratio=0.6),
        _arm("cell_swap_only", link_treatment="cell_swap", u_center_ratio=1.14),
    ]
    evidence = x61.build_evidence(arms, settings=x61.default_settings(torch.float64))
    ids = {item["id"] for item in evidence["findings"]}
    assert {"F1", "F2", "F3", "F4", "F5", "F6", "F7"} <= ids
    by_id = {item["id"]: item for item in evidence["findings"]}
    assert by_id["F3"]["verdict"] == "FRICTION_ONLY_BIASED"
    assert by_id["F4"]["verdict"] == "WALL_MODEL_INACTIVE"
    assert by_id["F5"]["verdict"] == "LINKS_DROPPED"
