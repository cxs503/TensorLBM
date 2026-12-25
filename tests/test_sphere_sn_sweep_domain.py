"""Regression test: LBM-SPHERE-DRAG-SN-SWEEP domain self-consistency.

Background (m35105, R2 fix)
---------------------------
The benchmark spec declares ``domain 80x80x80 (blockage ~1.6%)`` together
with ``D = 40``.  Those two numbers are mutually inconsistent: with D=40 in
an 80^3 box the area blockage is pi*R^2/L^2 = pi*20^2/80^2 = 19.6 %, and the
lateral Dirichlet free-stream faces sit only 0.5 D from the sphere surface.
That 0.5 D margin clamps the disturbed flow and over-predicts Cd by
26-106 % (R1 ledger: 3D margin -> +2.8 %, 1.5D -> +21 %, 0.5D -> +26~106 %).

The R2 fix resizes the case so the spec's *physically meaningful* constraint
(1.6 % blockage) is actually met with a wall-effect-safe margin:
D = 20, pad = 3  ->  L = 140, blockage = pi*10^2/140^2 = 1.6 %, margin = 3 D.

This test pins that invariant.  It parses the case's default ``--D`` /
``--pad`` from ``benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py`` and asserts:

  * the area blockage pi*R^2/L^2 is within [1.0 %, 2.5 %]  (spec ~1.6 %), and
  * the one-sided wall margin (L-D)/2 is at least 2 D.

On the pre-fix defaults (D=40, pad=0.5 -> L=80) both assertions fail
(blockage 19.6 %, margin 0.5 D); on the post-fix defaults (D=20, pad=3 ->
L=140) both pass (blockage 1.6 %, margin 3 D).
"""

from __future__ import annotations

import math
import os
import re

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUN_PY = os.path.join(
    _REPO_ROOT, "benchmarks", "LBM-SPHERE-DRAG-SN-SWEEP", "run.py"
)


def _default_arg(text: str, flag: str) -> float:
    """Extract the ``default=`` value of an argparse flag from run.py."""
    m = re.search(
        r'add_argument\(\s*"%s"[^)]*?default\s*=\s*([0-9.eE+-]+)' % re.escape(flag),
        text,
    )
    assert m is not None, f"could not find default for {flag!r} in run.py"
    return float(m.group(1))


def _case_geometry() -> tuple[int, float, int]:
    """Return (D, pad, L) for the case's default configuration."""
    with open(_RUN_PY) as fh:
        text = fh.read()
    D = int(_default_arg(text, "--D"))
    pad = _default_arg(text, "--pad")
    # domain_padding is applied in D units on each side: L = D*(1 + 2*pad)
    L = int(round(D * (1.0 + 2.0 * pad)))
    return D, pad, L


def test_blockage_matches_spec() -> None:
    """Area blockage pi*R^2/L^2 must be the spec's ~1.6 % (not 19.6 %)."""
    D, _pad, L = _case_geometry()
    R = D / 2.0
    blockage = math.pi * R**2 / (L * L)
    # spec: "blockage ~1.6 %" -> accept 1.0 % .. 2.5 %
    assert 0.010 <= blockage <= 0.025, (
        f"blockage {blockage:.4%} outside [1.0%, 2.5%]: "
        f"D={D}, L={L}. The spec's 1.6% blockage is not met "
        f"(pre-fix D=40/L=80 gives 19.6%)."
    )


def test_wall_margin_is_wall_effect_safe() -> None:
    """One-sided margin (L-D)/2 must be >= 2 D to keep the wall effect < ~8 %."""
    D, _pad, L = _case_geometry()
    margin = (L - D) / 2.0
    assert margin >= 2.0 * D, (
        f"wall margin {margin:.1f} lu < 2D ({2.0 * D:.1f} lu): "
        f"D={D}, L={L}. A 0.5D margin over-predicts Cd by 26-106% "
        f"(R1 ledger); need >= 2D."
    )


def test_domain_is_cubic_and_large_enough() -> None:
    """The domain must be a cube of side L = D*(1+2*pad) with L >= 5 D."""
    D, pad, L = _case_geometry()
    expected_L = int(round(D * (1.0 + 2.0 * pad)))
    assert L == expected_L
    assert L >= 5 * D, (
        f"domain side L={L} < 5D ({5 * D}): insufficient far-field extent "
        f"for a Schiller-Naumann drag benchmark."
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
