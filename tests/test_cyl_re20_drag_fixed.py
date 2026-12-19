"""Regression test for the LBM-2D-CYL-RE20 drag fix (R2).

The R1 runner (mission m33274) used ``interpolated_bounce_back`` (BFL) with
the *pre-collision* population as ``f_pre`` and the Ladd momentum-exchange sum
over *all* solid cells, which yielded ``Cd = 52.7`` at D=40 (vs the Norberg
1993 reference ``Cd = 2.05`` at Re=20).  Two defects were identified:

1. ``f_pre`` was captured one relaxation step out of phase (the BFL operator
   documents ``f_pre`` as the *post-collision* pre-streaming population).
2. The Ladd sum over *all* solid cells picks up the solid->solid ("interior")
   links, which do not cancel pairwise on a curved staircase body (the
   repo's own ``tensorlbm.momentum_exchange`` module documents a ~30 %
   estimator spread on the 2-D cylinder).

The R2 fix follows the *verified* ``tensorlbm.cylinder_st2d1`` (Schäfer-Turek
2D-1) convention: the solid cells are kept at their pre-collision populations
(frozen solid) and the Ladd momentum exchange is evaluated on the *surface*
cells only (``surface = solid & (fluid neighbour in any cardinal direction)``).

This test asserts that the fixed configuration returns a physically plausible
``Cd`` in ``[1, 5]`` at a small D.  The R1 configuration returned ``~-0.6``
(negative, unstable) at the same settings, so this range discriminates the fix.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load_runner():
    """Load ``benchmarks/LBM-2D-CYL-RE20/run.py`` as a module (hyphen dir)."""
    spec = importlib.util.spec_from_file_location(
        "cyl_re20_run", str(ROOT / "benchmarks" / "LBM-2D-CYL-RE20" / "run.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cyl_re20_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cyl_re20_drag_fixed(tmp_path: Path) -> None:
    """R2 fix (frozen solid + surface-only MEM) gives a plausible Cd in [1, 5]."""
    runner = _load_runner()
    result = runner.run(
        D=10,
        steps=500,
        out_dir=tmp_path / "cyl_re20",
        snapshot=False,
        checkpoint_every=0,
    )
    cd = result["cd_mean"]
    assert 1.0 < cd < 5.0, f"Cd={cd:.3f} out of [1, 5] (R1 gave 52.7 / -0.6)"
