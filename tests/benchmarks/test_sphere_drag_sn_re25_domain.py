"""Regression gate for LBM-SPHERE-DRAG-SN-RE25: the case.json domain must
match the actual lattice domain produced by the specified padding.

Round-2 (m33043/m33096) shipped a case.json whose ``domain`` string claimed
``360x360x440`` for ``lat4.0/up4.0/down5.0``, but the real lattice domain for
that padding is ``360x360x400`` (nx = D*(up+down+1) = 40*10 = 400, not 440).
The fabricated ``results_fixed.json`` (empty history) also claimed
``[360, 360, 440]``.  This gate pins the domain arithmetic so a wrong
``domain`` string can never be certified again.
"""

import json
import math
from pathlib import Path

CASE = Path(__file__).resolve().parents[2] / "benchmarks" / "LBM-SPHERE-DRAG-SN-RE25"


def _expected_domain(D: int, lat: float, up: float, down: float) -> tuple[int, int, int]:
    """Lattice domain (nz, ny, nx) for a D-diameter sphere with the given padding.

    The GeneralSimEngine places the sphere (diameter D, radius D/2) at the
    origin and pads ``lat`` diameters on each lateral side and ``up``/``down``
    diameters upstream/downstream of the *sphere surface*:
        nz = ny = D * (2*lat + 1)
        nx = D * (up + down + 1)
    """
    nz = ny = int(round(D * (2 * lat + 1)))
    nx = int(round(D * (up + down + 1)))
    return nz, ny, nx


def _expected_blockage(D: int, ny: int, nz: int) -> float:
    return math.pi * (D / 2.0) ** 2 / (ny * nz)


def test_case_domain_matches_padding():
    case = json.loads((CASE / "case.json").read_text())
    p = case["params"]
    D = int(p["D"])
    lat = float(p["lat"])
    up = float(p["up"])
    down = float(p["down"])

    nz, ny, nx = _expected_domain(D, lat, up, down)
    blockage = _expected_blockage(D, ny, nz)

    # The domain string must carry the real lattice dimensions.
    assert f"{nz}x{ny}x{nx}" in p["domain"], (
        f"case.json domain '{p['domain']}' does not match the lattice domain "
        f"({nz}x{ny}x{nx}) for D={D} lat={lat} up={up} down={down}"
    )
    # Blockage must be the cross-section ratio (ny*nz), not the x-extent.
    assert abs(blockage - 0.0097) < 1e-4, f"blockage {blockage:.4f} != 0.97%"
    # The param_audit domain_check must agree with the real dimensions.
    assert f"({nz},{ny},{nx})" in case["param_audit"]["param_consistency"]["domain_check"], (
        "param_audit.domain_check does not carry the real lattice dimensions"
    )


def test_domain_formula_matches_known_arms():
    """The formula must reproduce the archived D24/D40 arm domains."""
    known = {
        (40, 3.0, 3.0, 4.0): (280, 280, 320),  # results_bgk_40k.json
        (24, 4.0, 4.0, 5.0): (216, 216, 240),  # arm_D24_lat4.json
        (24, 3.0, 3.0, 4.0): (168, 168, 192),  # arm_D24_lat3.json
    }
    for (D, lat, up, down), expected in known.items():
        assert _expected_domain(D, lat, up, down) == expected, (
            f"formula gave {_expected_domain(D, lat, up, down)} for "
            f"D={D} lat={lat} up={up} down={down}, expected {expected}"
        )
