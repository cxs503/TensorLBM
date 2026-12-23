"""Adjudicate the "seeded lattice-weight typo" claim of re-opened PR #3660.

Context
-------
PR #3660 (mission m33773, closed 2026-11-05) delivered a repository-root
``solver.py`` (39 lines) whose module docstring claims it is a "D2Q9
equilibrium helper with one seeded lattice-weight typo".  Its sibling PR
#3659 (m33772) delivered a byte-identical code body with the docstring
"corrected lattice weights"; the matured form of that sibling already lives
on main as ``src/tensorlbm/d2q9_equilibrium.py`` (landed via m34835/PR #3734,
round 3 m34849/PR #3735).

This test is the round-1 (m34872) acceptance test for the re-opened PR
#3660.  It loads the preserved original artifact by explicit path
(``development/evidence/m34872/solver.py``) and adjudicates the docstring
claim with an independent ``fractions.Fraction`` exact-rational reference
(no shared constants, no shared code path with the artifact):

* W-SUM      : sum_i w_i == 1                 (exact rational)
* W-1ST      : sum_i w_i c_i == 0             (exact rational, per axis)
* W-2ND      : sum_i w_i c_i c_j == (1/3) delta_ij (exact rational)
* C-DENSITY  : max |sum_i f_i - rho|          <= 1e-12
* C-MOMENTUM : max |sum_i f_i c_i - rho u|    <= 1e-12
* X-MATURED  : artifact output bit-identical to the matured main module
               ``src/tensorlbm/d2q9_equilibrium.py`` on the same states.

Verdict encoded by the test suite: if W-SUM/W-1ST/W-2ND hold exactly and
X-MATURED holds, the weight table is the standard D2Q9 set and the
"seeded lattice-weight typo" claim is FALSIFIED (the defect, if any, is in
the docstring claim itself, not in the weights).
"""

from __future__ import annotations

import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO / "development/evidence/m34872/solver.py"
MATURED_PATH = REPO / "src" / "tensorlbm" / "d2q9_equilibrium.py"

# ---------------------------------------------------------------------------
# Independent exact-rational reference (no shared constants with the
# artifact): standard D2Q9 directions and weights.
# ---------------------------------------------------------------------------
_REF_DIRECTIONS = (
    (0, 0),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
)
_REF_WEIGHTS = (
    Fraction(4, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 9),
    Fraction(1, 36),
    Fraction(1, 36),
    Fraction(1, 36),
    Fraction(1, 36),
)
_REF_CS2 = Fraction(1, 3)

# Fixed deterministic macroscopic states (rho, ux, uy): 3 x 3 x 3 = 27.
_STATES = [
    (rho, ux, uy)
    for rho in (0.5, 1.0, 2.0)
    for ux in (-0.1, 0.0, 0.1)
    for uy in (-0.1, 0.0, 0.1)
]

TOL_MOMENT = 1e-12


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def artifact():
    return _load_by_path("m34872_artifact", ARTIFACT_PATH)


@pytest.fixture(scope="module")
def matured():
    return _load_by_path("m34872_matured", MATURED_PATH)


# ---------------------------------------------------------------------------
# 0. The artifact is what we think it is (the claim under adjudication).
# ---------------------------------------------------------------------------
def test_artifact_carries_the_seeded_typo_claim(artifact):
    assert "seeded lattice-weight typo" in (artifact.__doc__ or "")
    assert len(artifact.DIRECTIONS) == 9
    assert len(artifact.WEIGHTS) == 9


def test_artifact_directions_are_the_standard_d2q9_set(artifact):
    assert tuple(artifact.DIRECTIONS) == _REF_DIRECTIONS


# ---------------------------------------------------------------------------
# 1. Weight-table adjudication with exact rationals.
# ---------------------------------------------------------------------------
def _recover_rationals(weights) -> list[Fraction]:
    """Recover the intended rational value of each float weight.

    ``Fraction(float)`` would return the exact binary expansion; the
    intended lattice weights have small denominators, so we recover them
    with a bounded denominator and then require the float to be the
    nearest double to that rational (distance < 1e-15).
    """
    out = []
    for w in weights:
        r = Fraction(w).limit_denominator(100)
        assert abs(w - float(r)) < 1e-15, f"weight {w!r} not a small-denominator rational"
        out.append(r)
    return out


def test_weight_table_sums_to_one_exactly(artifact):
    w = _recover_rationals(artifact.WEIGHTS)
    assert sum(w) == 1


def test_weight_table_first_moments_vanish_exactly(artifact):
    w = _recover_rationals(artifact.WEIGHTS)
    for axis in (0, 1):
        moment = sum(wi * c[axis] for wi, c in zip(w, _REF_DIRECTIONS))
        assert moment == 0


def test_weight_table_second_moments_are_cs2_delta_exactly(artifact):
    w = _recover_rationals(artifact.WEIGHTS)
    for i in (0, 1):
        for j in (0, 1):
            moment = sum(wi * c[i] * c[j] for wi, c in zip(w, _REF_DIRECTIONS))
            expected = _REF_CS2 if i == j else Fraction(0)
            assert moment == expected


def test_weight_table_matches_standard_d2q9_entrywise(artifact):
    w = _recover_rationals(artifact.WEIGHTS)
    assert w == list(_REF_WEIGHTS)


# ---------------------------------------------------------------------------
# 2. Equilibrium moment closure (float path, independent reference).
# ---------------------------------------------------------------------------
def _ref_equilibrium(rho: Fraction, ux: Fraction, uy: Fraction) -> list[Fraction]:
    u2 = ux * ux + uy * uy
    out = []
    for wi, (cx, cy) in zip(_REF_WEIGHTS, _REF_DIRECTIONS):
        cu = ux * cx + uy * cy
        out.append(wi * rho * (1 + 3 * cu + Fraction(9, 2) * cu * cu - Fraction(3, 2) * u2))
    return out


def test_equilibrium_density_moment(artifact):
    worst = 0.0
    for rho, ux, uy in _STATES:
        f = artifact.equilibrium(rho, ux, uy)
        worst = max(worst, abs(sum(f) - rho))
    assert worst <= TOL_MOMENT, f"C-DENSITY violated: {worst}"


def test_equilibrium_momentum_moment(artifact):
    worst = 0.0
    for rho, ux, uy in _STATES:
        f = artifact.equilibrium(rho, ux, uy)
        mx = sum(fi * c[0] for fi, c in zip(f, artifact.DIRECTIONS)) - rho * ux
        my = sum(fi * c[1] for fi, c in zip(f, artifact.DIRECTIONS)) - rho * uy
        worst = max(worst, abs(mx), abs(my))
    assert worst <= TOL_MOMENT, f"C-MOMENTUM violated: {worst}"


def test_equilibrium_matches_exact_rational_reference(artifact):
    worst = 0.0
    for rho, ux, uy in _STATES:
        f = artifact.equilibrium(rho, ux, uy)
        ref = _ref_equilibrium(Fraction(rho), Fraction(ux), Fraction(uy))
        worst = max(worst, max(abs(fi - float(rfi)) for fi, rfi in zip(f, ref)))
    assert worst <= TOL_MOMENT, f"C-DISTRIBUTION violated: {worst}"


# ---------------------------------------------------------------------------
# 3. Cross-validation against the matured main module (PR #3659 lineage).
# ---------------------------------------------------------------------------
def test_artifact_is_bit_identical_to_matured_main_module(artifact, matured):
    for rho, ux, uy in _STATES:
        fa = artifact.equilibrium(rho, ux, uy)
        fm = matured.equilibrium(rho, ux, uy)
        assert fa == fm, f"artifact diverges from matured module at {(rho, ux, uy)}"


def test_artifact_constants_match_matured_main_module(artifact, matured):
    assert tuple(artifact.DIRECTIONS) == tuple(matured.DIRECTIONS)
    assert list(artifact.WEIGHTS) == list(matured.WEIGHTS)


# ---------------------------------------------------------------------------
# 4. Verdict: the "seeded lattice-weight typo" claim is falsified.
# ---------------------------------------------------------------------------
def test_seeded_typo_claim_is_falsified(artifact):
    """The docstring claims a seeded weight typo; the exact-rational checks
    above prove the table is the standard D2Q9 set.  This test makes the
    verdict explicit and machine-checkable: if a future edit actually
    seeds a typo into the preserved artifact, this test must fail loudly
    (the artifact is frozen evidence, so it cannot change silently)."""
    w = _recover_rationals(artifact.WEIGHTS)
    assert sum(w) == 1
    assert w == list(_REF_WEIGHTS)
    # The only difference between the PR #3660 and PR #3659 artifacts is the
    # docstring; the code body is identical, so no weight typo exists.
    assert "corrected lattice weights" not in (artifact.__doc__ or "")
