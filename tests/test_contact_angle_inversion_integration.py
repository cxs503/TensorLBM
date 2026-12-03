"""Integration: the main solver's wetting path routes target angles through
the Huang-2007 calibration inversion (L3 evidence for
XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION).

Fast (no LBM run): a synthetic monotone calibration curve stands in for the
sweep; the assertions bind ``WallStepper.wall_psi`` and
``sc_surface_tension.wall_fraction_from_contact_angle`` to
``tensorlbm.contact_angle_inversion.invert`` — i.e. they prove the solver-side
call sites really call the inversion module (not a copy of it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.contact_angle_inversion import CalibrationResult, invert  # noqa: E402
from tensorlbm.contact_line.engine import Channel, WallStepper  # noqa: E402
from tensorlbm.sc_surface_tension import wall_fraction_from_contact_angle  # noqa: E402

FW = [0.30, 0.40, 0.50, 0.60, 0.70]
COS = [0.8, 0.4, 0.0, -0.4, -0.8]  # strictly monotone decreasing


def _cal() -> CalibrationResult:
    cal = CalibrationResult(nx=64, ny=32, radius=8.0, steps=1, wall_rows=2,
                            psi_l=0.8587, psi_v=0.1475)
    cal.fw_values = list(FW)
    cal.cos_values = list(COS)
    cal.valid_range = (FW[0], FW[-1])
    return cal


def test_wall_stepper_theta_target_routes_through_invert():
    cal = _cal()
    ch = Channel(nx=64, ny=32, wall_rows=2, device="cpu")
    st = WallStepper(ch, theta_target=90.0, calibration=cal)
    expected = invert(cal, 90.0)
    assert expected == pytest.approx(0.50, abs=1e-9)
    # wall_psi must equal the inverted fraction times psi_l on every cell
    assert torch.allclose(st.wall_psi, torch.full_like(st.wall_psi, expected * st.psi_l))


def test_wall_stepper_theta_target_interpolates():
    cal = _cal()
    ch = Channel(nx=64, ny=32, wall_rows=2, device="cpu")
    st = WallStepper(ch, theta_target=60.0, calibration=cal)
    # cos(60)=0.5 lies between cos nodes 0.8 (fw 0.30) and 0.4 (fw 0.40)
    assert float(st.wall_psi[0, 0]) == pytest.approx(0.375 * st.psi_l, rel=1e-6)


def test_wall_stepper_theta_target_requires_calibration():
    ch = Channel(nx=64, ny=32, wall_rows=2, device="cpu")
    with pytest.raises(ValueError, match="calibration"):
        WallStepper(ch, theta_target=90.0)


def test_wall_stepper_out_of_range_raises():
    cal = _cal()
    ch = Channel(nx=64, ny=32, wall_rows=2, device="cpu")
    with pytest.raises(ValueError, match="outside calibration range"):
        WallStepper(ch, theta_target=5.0, calibration=cal)


def test_wall_fraction_from_contact_angle_matches_invert():
    cal = _cal()
    for theta in (60.0, 90.0, 120.0, 140.0):  # all inside cos range [-0.8, 0.8]
        assert wall_fraction_from_contact_angle(theta, cal) == pytest.approx(
            invert(cal, theta), abs=1e-12
        )


def test_wall_fraction_out_of_range_raises():
    cal = _cal()
    with pytest.raises(ValueError, match="outside calibration range"):
        wall_fraction_from_contact_angle(5.0, cal)


def test_default_wall_fraction_path_unchanged():
    ch = Channel(nx=64, ny=32, wall_rows=2, device="cpu")
    st = WallStepper(ch, wall_fraction=0.55)
    assert float(st.wall_psi[0, 0]) == pytest.approx(0.55 * st.psi_l, rel=1e-6)  # float32 storage
