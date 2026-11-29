"""Tests for the MCMP verification surface (gap GAP-LBM-MCMP, p9148).

The full acceptance gates (J1-J5) are exercised by
``benchmarks/mcmp_verification_surface/run_surface.py`` (production protocol);
these unit tests pin the *measurement* functions on analytic/synthetic fields
and run a fast smoke of each gate so the surface cannot silently regress.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.mcmp_verification_surface import (  # noqa: E402
    J1_TOL,
    J2_TOL,
    J3_TOL,
    J4_TOL,
    bubble_radius,
    droplet_mass,
    measure_bubble,
    predict_bubble_radius,
    verify_bubble_equilibrium,
    verify_laplace_law,
    verify_rayleigh_taylor,
    verify_volume_conservation,
)
from tensorlbm.mcmp_verification import (  # noqa: E402
    init_static_droplet,
    simulate_static_droplet,
)
from tensorlbm.d2q9 import macroscopic  # noqa: E402

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Unit: bubble radius measurement
# ---------------------------------------------------------------------------


def test_bubble_radius_recovers_known_radius():
    """A synthetic tanh bubble of known radius must be recovered."""
    n = 96
    yy, xx = torch.meshgrid(
        torch.arange(n, dtype=torch.float32),
        torch.arange(n, dtype=torch.float32),
        indexing="ij",
    )
    r = torch.sqrt((xx - 47.5) ** 2 + (yy - 47.5) ** 2)
    # light phase (low rho1) inside, heavy phase (high rho1) outside
    rho1 = 0.137 + 0.745 * 0.5 * (1.0 + torch.tanh((r - 28.0) / 2.0))
    out = bubble_radius(rho1, rho_av=0.137 + 0.3725)
    assert out["radius"] == pytest.approx(28.0, abs=0.5)
    assert out["crossings"] == 4
    assert not out["guardrails"]


def test_bubble_radius_flags_dissolved_bubble():
    """A uniform heavy field has no bubble: radius must be None + a code."""
    out = bubble_radius(torch.full((32, 32), 0.9), rho_av=0.5)
    assert out["radius"] is None
    assert {g["code"] for g in out["guardrails"]} & {"centre_not_light", "no_crossing"}


def test_bubble_radius_flags_non_finite():
    out = bubble_radius(torch.full((16, 16), float("nan")), rho_av=0.5)
    assert out["radius"] is None
    assert {g["code"] for g in out["guardrails"]} == {"non_finite_field"}


# ---------------------------------------------------------------------------
# Unit: equilibrium-radius prediction
# ---------------------------------------------------------------------------


def test_predict_bubble_radius_roundtrip():
    """The predicted radius must reproduce the input composition."""
    n, R = 64, 20.0
    rho_light, rho_heavy = 0.134, 0.896
    # total mass of a sharp bubble
    m1 = rho_light * math.pi * R**2 + rho_heavy * (n**2 - math.pi * R**2)
    r_pred = predict_bubble_radius(n, rho_light, rho_heavy, mass1=m1)
    assert r_pred == pytest.approx(R, rel=1e-9)


def test_predict_bubble_radius_rejects_no_separation():
    with pytest.raises(ValueError):
        predict_bubble_radius(64, 0.5, 0.5, radius_init=10.0)


# ---------------------------------------------------------------------------
# Unit: volume conservation (J4)
# ---------------------------------------------------------------------------


def test_volume_conservation_smoke():
    """A short droplet run must conserve component-1 mass to < 1%."""
    f1, _ = init_static_droplet(64, 10.0, 0.92, 0.08, 0.14, 0.86)
    rho1_init, _, _ = macroscopic(f1)
    run = simulate_static_droplet(G_12=-2.5, n=64, radius_init=10.0, steps=500)
    vol = verify_volume_conservation(run, rho1_init)
    assert vol["rel_err"] < J4_TOL
    assert vol["pass"] is True


# ---------------------------------------------------------------------------
# Gate smoke: J1 Laplace law
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_laplace_law_smoke():
    """Two radii at n=64 must give a radius-independent sigma (smoke)."""
    lap = verify_laplace_law(G_12=-2.5, n=64, radii=[10.0, 14.0], steps=1500)
    assert lap["sigma"] > 0
    assert all(c["rel_err"] is not None for c in lap["per_case"])
    # smoke tolerance is loose (short run); the production gate is J1_TOL
    assert lap["max_rel_err"] < 0.10


# ---------------------------------------------------------------------------
# Gate smoke: J2 bubble equilibrium
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bubble_equilibrium_smoke():
    """A large bubble at n=64 must reach a radius close to the prediction."""
    bub = verify_bubble_equilibrium(G_12=-2.5, n=64, radii=[20.0], steps=1500)
    c = bub["cases"][0]
    assert c["radius"] is not None
    assert c["r_pred"] is not None
    assert c["rel_err"] < 0.06  # smoke tolerance (production gate: J2_TOL)


# ---------------------------------------------------------------------------
# Gate smoke: J3 Rayleigh-Taylor
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_rayleigh_taylor_smoke():
    """A short RT run must give a growth rate within 15% of the viscous theory."""
    rt = validate_rt_smoke()
    assert rt["rel_err"] < J3_TOL
    assert rt["pass"] is True


def validate_rt_smoke():
    return verify_rayleigh_taylor(lam=64, n_steps=1500)


# ---------------------------------------------------------------------------
# Gate smoke: full surface (J5)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_full_surface_writes_verdict(tmp_path):
    """The full surface must write a machine-readable verdict JSON."""
    from tensorlbm.mcmp_verification_surface import run_verification_surface

    verdict = run_verification_surface(
        out_dir=str(tmp_path),
        G_12=-2.5, n=64, radii=[10.0, 14.0], steps=1500,
        rt_lam=64, rt_steps=1500,
    )
    assert (tmp_path / "verdict.json").exists()
    assert set(verdict["gates"]) == {"J1_laplace", "J2_bubble", "J3_rt", "J4_volume"}
    for gate in ("J1_laplace", "J2_bubble", "J3_rt", "J4_volume"):
        assert "value" in verdict["gates"][gate]
        assert "tol" in verdict["gates"][gate]
        assert "pass" in verdict["gates"][gate]
