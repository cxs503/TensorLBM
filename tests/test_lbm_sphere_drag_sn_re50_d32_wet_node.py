"""Regression test for BENCH-LBM-SPHERE-DRAG-SN-RE50-D32 (m33654, R2 solver/case fix).

Root cause of the m33579 FAIL (Re=50 Cd_MEM=4.071 vs ref 1.538, +164.7% > 8%):

The case pinned ``mem_variant="standard"`` — the Ladd (1994) *sum form*
``F = Σ_links (f_q(x_f) + f_opp(x_s)) · c_q`` that pairs the fluid-side
population ``f_q(x_f)`` with the solid-side population ``f_opp(x_s)``
sampled from **two different steps**.  On a curved staircase surface the
linear free-stream background does not cancel, leaving an O(1/tau) spurious
drag (see ``momentum_exchange.py`` docstring: the historical +264.6%
Re=100 failure of the standard pairing; the wet-node docstring: "+43.6 Cd
on a D40 sphere at t=0").

The spurious background is a fixed offset (independent of Re), so its
*relative* impact grows as the true drag shrinks with Re: at Re=10/D=40
the same standard pairing reads +0.03% (the offset is small vs the large
Stokes drag), but at Re=50/D=32 it reads +164.7% (the offset dominates the
much smaller Re=50 drag).  The flow field itself is correct (verified:
inlet u=0.05, effective Re=48.97≈50, tau=0.596, domain 128^3, D=32).

Fix (minimal, in the case implementation
``benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/run.py``):
  * ``mem_variant="wet_node"`` — bias-free wet-node MEM (exact pairwise
    cancellation on the initial state, no analytic background subtraction;
    measures the momentum carried by the populations that have just
    streamed onto the solid node, ``f_q(x_s)`` post-streaming).

This property is asserted below.  It fails on the pre-fix config
(``mem_variant="standard"``) and passes post-fix.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-DRAG-SN-RE50-D32" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sn_re50_d32_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_case_uses_wet_node_mem(tmp_path):
    """The case must use the wet-node Ladd (1994) momentum exchange as the
    primary drag observable.

    Pre-fix (m33579) the run.py pinned ``mem_variant="standard"`` — the
    Ladd sum form that pairs ``f_q(x_f)`` (fluid side) with ``f_opp(x_s)``
    (solid side) sampled from two different steps, leaving the linear
    free-stream background uncancelled on the curved staircase surface
    (the historical +264.6% Re=100 failure).  At Re=50/D=32 that spurious
    offset reads +164.7% vs the Schiller-Naumann reference.  Post-fix it
    must use ``mem_variant="wet_node"`` (the complete fluid->solid link
    set, bias-free).
    """
    mod = _load_run_module()
    cfg = mod.build_config(re=50.0, d_cells=32, steps=10, out_dir=tmp_path)
    assert cfg.solver.mem_variant == "wet_node", (
        f"case must use mem_variant='wet_node' (bias-free wet-node MEM); "
        f"the pre-fix 'standard' Ladd sum form leaves the linear free-stream "
        f"background uncancelled on the curved staircase surface "
        f"(+164.7% at Re=50/D=32).  Got {cfg.solver.mem_variant!r}."
    )


def test_case_uses_spec_force_method(tmp_path):
    """The case must use the spec's force_method (momentum_exchange)."""
    mod = _load_run_module()
    cfg = mod.build_config(re=50.0, d_cells=32, steps=10, out_dir=tmp_path)
    assert cfg.solver.force_method == mod.ForceMethod.MOMENTUM_EXCHANGE, (
        f"case must use the spec's force_method (momentum_exchange), "
        f"got {cfg.solver.force_method!r}"
    )


def test_case_domain_blockage_within_25pct(tmp_path):
    """The case must set an explicit domain with transverse blockage <= 25%."""
    mod = _load_run_module()
    cfg = mod.build_config(re=50.0, d_cells=32, steps=10, out_dir=tmp_path)
    pad = cfg.solver.domain_padding
    assert pad is not None, (
        "case must set an explicit domain padding; the auto domain gave "
        "33% transverse blockage -> wall effect."
    )
    pad0 = float(pad[0])
    blockage = 1.0 / (1.0 + 2.0 * pad0)
    assert blockage <= 0.25 + 1e-12, (
        f"transverse blockage {blockage:.3f} > 25%; use pad>=1.5."
    )
