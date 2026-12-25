"""Regression test: LBM-SPHERE-DRAG-SN-SWEEP domain must honor 1.6 % blockage.

Root cause of the R1 FAIL (mission 35084): the spec's literal "D=40 in 80^3
(blockage ~1.6 %)" is self-inconsistent — pi*R^2/L^2 = pi*20^2/80^2 = 19.6 %
blockage, whose 0.5 D lateral margin clamps the disturbed flow and
over-predicts Cd by 26–106 %.  The fix (m35105) honors the physically
meaningful 1.6 % blockage constraint with D=20, pad=3 → L=140, margin=3 D
(R1 ledger: 3 D margin → +2.8 %, 1.5 D → +21 %, 0.5 D → +26~106 %).

This test guards the domain computation: it must produce ~1.6 % blockage and
a 3 D lateral margin.  If someone reverts to the old 80^3 / D=40 config
(19.6 % blockage, 0.5 D margin), the test fails.

Run::

    python -m pytest tests/test_sphere_sn_sweep_domain.py -q
"""

from __future__ import annotations

import math

import pytest

from tensorlbm.general_sim import (
    CollisionModel,
    ForceMethod,
    GeneralSimConfig,
    GeneralSimEngine,
    GeometryConfig,
    GeometrySource,
    LatticeModel,
    OutputConfig,
    OutputFormat,
    PhysicsConfig,
    SolverConfig,
    WallTreatment,
)

# Spec-faithful parameters (from benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py)
D_LB = 20          # sphere diameter in lattice units
PAD = 3.0          # domain padding in D units (3.0 → 140^3, 1.6 % blockage, 3 D margin)
TARGET_BLOCKAGE = 0.016  # 1.6 % (spec constraint)
TARGET_MARGIN_D = 3.0    # 3 D lateral margin (R1 ledger: +2.8 % error)


def _make_engine(re: float = 100.0) -> GeneralSimEngine:
    """Build a GeneralSimEngine with the SN-sweep domain configuration."""
    cfg = GeneralSimConfig(
        name="test_sn_sweep_domain",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1.0,
            viscosity=1.0 / re,
            inlet_velocity=1.0,
            reference_length=1.0,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.BGK,
            resolution=D_LB,
            domain_padding=(PAD, PAD, PAD, PAD, PAD, PAD),
            max_steps=10,
            snapshot_interval=10**9,
            force_sample_interval=10,
            device="cpu",
            wall_treatment=WallTreatment.BOUNCE_BACK,
            u_lb=0.05,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=ForceMethod.BOTH,
            mem_variant="wet_node",
        ),
        output=OutputConfig(
            directory="/tmp/tensorlbm_test_sn_sweep_domain",
            formats=[OutputFormat.NPY],
            save_macroscopic=False,
            save_forces=True,
        ),
    )
    return GeneralSimEngine(cfg)


def test_domain_size_is_140_cubed():
    """The domain must be 140^3 for D=20, pad=3.0 (not 80^3)."""
    eng = _make_engine()
    info = eng.setup()
    nx, ny, nz = info["domain_lu"]
    # L = D + 2 * pad * D = 20 + 2 * 3 * 20 = 140
    expected_L = D_LB + 2 * PAD * D_LB
    assert nx == pytest.approx(expected_L, abs=1), f"nx={nx}, expected {expected_L}"
    assert ny == pytest.approx(expected_L, abs=1), f"ny={ny}, expected {expected_L}"
    assert nz == pytest.approx(expected_L, abs=1), f"nz={nz}, expected {expected_L}"


def test_blockage_is_1p6_percent():
    """The blockage must be ~1.6 % (spec constraint), not 19.6 % (old bug)."""
    eng = _make_engine()
    info = eng.setup()
    nx, ny, nz = info["domain_lu"]
    # Blockage = pi * R^2 / (ny * nz) where R = D/2 in lattice units
    R_lb = D_LB / 2.0
    blockage = math.pi * R_lb**2 / (ny * nz)
    assert blockage == pytest.approx(TARGET_BLOCKAGE, rel=0.15), (
        f"blockage={blockage:.4f}, expected ~{TARGET_BLOCKAGE} "
        f"(old bug gave 0.196 = 19.6 %)"
    )
    # Explicitly reject the old 80^3 / D=40 configuration (19.6 % blockage)
    assert blockage < 0.05, (
        f"blockage={blockage:.4f} is too high (old 80^3/D=40 bug gave 0.196)"
    )


def test_lateral_margin_is_3D():
    """The lateral margin must be 3 D (R1 ledger: +2.8 % error at 3 D)."""
    eng = _make_engine()
    info = eng.setup()
    nx, ny, nz = info["domain_lu"]
    # Margin = (L - D) / 2 in lattice units, normalized by D
    margin_lb = (ny - D_LB) / 2.0
    margin_D = margin_lb / D_LB
    assert margin_D == pytest.approx(TARGET_MARGIN_D, rel=0.1), (
        f"margin={margin_D:.2f} D, expected {TARGET_MARGIN_D} D "
        f"(old 80^3/D=40 gave 0.5 D → +26~106 % error)"
    )
    # Explicitly reject the old 0.5 D margin
    assert margin_D > 1.5, (
        f"margin={margin_D:.2f} D is too small (old 80^3/D=40 gave 0.5 D)"
    )


def test_reynolds_number_is_correct():
    """The effective Re must match the requested Re (regression guard)."""
    for re_v in (10.0, 100.0, 400.0):
        eng = _make_engine(re=re_v)
        info = eng.setup()
        assert info["Re"] == pytest.approx(re_v, rel=1e-9), (
            f"Re={info['Re']}, expected {re_v}"
        )
        # tau = 0.5 + 3 * nu_lb with nu_lb = u_lb * D / Re
        assert info["tau"] == pytest.approx(
            0.5 + 3.0 * info["nu_lb"], rel=1e-9
        )
