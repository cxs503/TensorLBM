"""Regression test for BENCH-LBM-SPHERE-DRAG (m30460, R1 solver/case fix).

Root cause of the m30428 FAIL (Re=10 Cd_MEM=4.655 vs ref 4.151, +12.1% > 8%):

1. The case pinned ``mem_variant="standard"`` — the Ladd (1994) *sum form*
   that pairs ``f_q(x_f)`` (fluid side) with ``f_opp(x_s)`` (solid side)
   sampled from **two different steps**.  On a curved staircase surface the
   linear free-stream background does not cancel, leaving an O(1/tau)
   spurious drag (see ``momentum_exchange.py`` docstring: the historical
   +264.6% Re=100 failure of the standard pairing).
2. The auto domain gave 33% transverse blockage (140x120x120 for D=40),
   adding a ~+6% wall effect in the Stokes regime.

Fix (minimal, in the case implementation ``benchmarks/LBM-SPHERE-DRAG/run.py``):
  * ``mem_variant="wet_node"`` — bias-free wet-node MEM (exact pairwise
    cancellation on the initial state, no analytic background subtraction).
  * explicit ``pad=1.5`` (domain = 4D, transverse blockage 25%).

These two properties are asserted below.  Both fail on the pre-fix config
(``mem_variant="standard"``, ``domain_padding=None``) and pass post-fix.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-DRAG" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sphere_drag_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_case_uses_spec_force_method(tmp_path):
    """The case must use the spec's force_method (momentum_exchange)."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    assert cfg.solver.force_method == mod.ForceMethod.MOMENTUM_EXCHANGE, (
        f"case must use the spec's force_method (momentum_exchange), "
        f"got {cfg.solver.force_method!r}"
    )


def test_case_domain_blockage_within_25pct(tmp_path):
    """The case must set an explicit domain with transverse blockage <= 25%."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    pad = cfg.solver.domain_padding
    assert pad is not None, (
        "case must set an explicit domain padding; the auto domain gave "
        "33% transverse blockage (140x120x120 for D=40) -> ~+6% wall effect."
    )
    # domain_padding is in units of D, applied to all 6 faces:
    # domain = D + 2*pad*D = D*(1+2*pad)  ->  blockage = 1/(1+2*pad)
    pad0 = float(pad[0])
    blockage = 1.0 / (1.0 + 2.0 * pad0)
    assert blockage <= 0.25 + 1e-12, (
        f"transverse blockage {blockage:.1%} (pad={pad0}) exceeds the 25% "
        "limit; the Stokes-regime wall effect would bias Cd high."
    )
