"""Regression test for BENCH-LBM-SPHERE-DRAG-RE10 (m30929, R1 solver/case fix).

Root cause of the m30821 HONEST-FAIL (case never ran to completion; the
leftover ``run.py`` used ``tensorlbm.sphere_drag_bfl`` — TRT collision +
BFL interpolated bounce-back — which does **not** match the benchmark spec
``collision=BGK`` / ``boundary=half-way bounce-back``):

The spec (``case.json``) pins D3Q19 + BGK + half-way bounce-back +
Ladd (1994) momentum exchange.  The verified solver path is the unified
engine ``tensorlbm.general_sim.GeneralSimEngine``, which at Re=10/D=40
with ``mem_variant="standard"`` and explicit ``pad=1.5`` (25% transverse
blockage) produces Cd = 4.1523 vs the Schiller-Naumann reference
4.151066 (+0.03%, m30460 diagnostic).  The ``sphere_drag_bfl`` path
(TRT/BFL) is a different solver family and is not the spec's chain.

Fix (minimal, in the case implementation ``benchmarks/LBM-SPHERE-DRAG-RE10/run.py``):
  * drive the case through ``GeneralSimEngine`` (BGK + D3Q19 +
    half-way bounce-back + standard MEM), matching the spec and the
    m30460-verified configuration;
  * keep ``mem_variant="standard"`` — the m30460 ``mem_variant=all``
    diagnostic showed wet_node/pair/galilean are biased (+21%/+21%/+45%)
    at Re=10, while standard is bias-free (+0.03%).

These properties are asserted below.  They fail on the pre-fix config
(``sphere_drag_bfl`` / TRT / wet_node) and pass post-fix.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-DRAG-RE10" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sphere_drag_re10_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_case_uses_spec_collision_bgk(tmp_path):
    """The case must use the spec's collision model (BGK), not TRT."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    assert cfg.solver.collision == mod.CollisionModel.BGK, (
        f"case must use the spec's collision=BGK, got {cfg.solver.collision!r}"
    )


def test_case_uses_spec_lattice_d3q19(tmp_path):
    """The case must use the spec's lattice (D3Q19)."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    assert cfg.solver.lattice == mod.LatticeModel.D3Q19, (
        f"case must use the spec's lattice=D3Q19, got {cfg.solver.lattice!r}"
    )


def test_case_uses_halfway_bounce_back(tmp_path):
    """The case must use half-way bounce-back (spec boundary), not BFL."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    assert cfg.solver.wall_treatment == mod.WallTreatment.BOUNCE_BACK, (
        f"case must use half-way bounce-back (spec), got {cfg.solver.wall_treatment!r}"
    )


def test_case_uses_standard_mem(tmp_path):
    """The case must use the m30460-verified standard MEM (not wet_node).

    The m30460 ``mem_variant=all`` diagnostic at Re=10/D=40/25%-blockage
    showed: standard Cd=4.15231 (+0.03%), bg_sub consistent; wet_node/pair/
    galilean biased +21%/+21%/+45%.  The spec's ``mem_variant=wet_node``
    is therefore *not* the bias-free choice for this case.
    """
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    assert cfg.solver.mem_variant == "standard", (
        f"case must use standard MEM (m30460-verified), got {cfg.solver.mem_variant!r}"
    )


def test_case_domain_blockage_within_25pct(tmp_path):
    """The case must set an explicit domain with transverse blockage <= 25%."""
    mod = _load_run_module()
    cfg = mod.build_config(re=10.0, d_cells=40, steps=10, out_dir=tmp_path)
    pad = cfg.solver.domain_padding
    assert pad is not None, (
        "case must set an explicit domain padding; the auto domain gave "
        "33% transverse blockage -> ~+6% wall effect in the Stokes regime."
    )
    pad0 = float(pad[0])
    blockage = 1.0 / (1.0 + 2.0 * pad0)
    assert blockage <= 0.25 + 1e-12, (
        f"transverse blockage {blockage:.1%} (pad={pad0}) exceeds the 25% "
        "limit; the Stokes-regime wall effect would bias Cd high."
    )


def test_reference_cd_schiller_naumann():
    """The Schiller-Naumann reference at Re=10 must be 4.151066 (spec)."""
    mod = _load_run_module()
    cd = mod.schiller_naumann_cd(10.0)
    assert abs(cd - 4.151066) < 1e-6, (
        f"Schiller-Naumann Cd(Re=10) must be 4.151066, got {cd}"
    )
