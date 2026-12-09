"""Regression test for BENCH-LBM-SPHERE-DRAG-SN-LADDER (m30931, R2 solver/case fix).

Root cause of the m30774 FAIL (Re=10 Cd=5.026 vs ref 4.151, +21.1% > 8%):

The case pinned the BFL force ledger in the *laboratory* frame
(``bfl_force_ledger_sparse`` default ``force_frame="laboratory"``) — this is
the spec's PRIMARY caliber ("BFL per-link momentum ledger in the laboratory
frame = primary").  A later round-2 commit (703f378bc) *incorrectly* switched
the primary to ``force_frame="wall"``, claiming it "removes the
transparent-wall background bias".  That claim is falsified by the in-repo
diagnostics (runs/diag_frames_re10.json): on a D=20 Re=10 sphere the wall
frame reads Cd≈0.37 (-91% vs the Schiller-Naumann reference) while the
laboratory frame reads Cd≈6.8 — the wall frame is the BFL
interpolation-correction term (``frac·(f_bc_stat − f_streamed_unk)``), which
is ~10x smaller than the true momentum exchange and is NOT the drag
observable.  The verified Re=100 register (benchmarks/verified/sphere_re100,
Cd=1.122, +2.77%) is built on the laboratory frame.

Fix (minimal, in the case implementation ``benchmarks/LBM-SPHERE-DRAG-SN-LADDER/run.py``):
  * primary observable = ``bfl_force_ledger_sparse(..., force_frame="laboratory")``
    (restored to the spec's primary caliber)
  * ``force_frame="wall"`` kept as a cross-check (``cd_wall`` in the output),
    so the interpolation-correction term is visible in every run.

These two properties are asserted below.  Both fail on the pre-fix config
(``force_frame="wall"`` only, no ``cd_wall`` field) and pass post-fix.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-DRAG-SN-LADDER" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("ladder_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_arm_uses_lab_frame(tmp_path):
    """The case must use the BFL *laboratory* frame as the primary drag
    observable (the spec's declared primary caliber).

    Pre-fix (round-2 regression) the run.py called ``bfl_force_ledger_sparse``
    with ``force_frame="wall"`` as the primary — but the wall frame is the BFL
    interpolation-correction term (``frac·(f_bc_stat − f_streamed_unk)``),
    which is ~10x smaller than the true momentum exchange and reads -91% vs
    the Schiller-Naumann reference on a D=20 Re=10 sphere.  Post-fix it must
    call with ``force_frame="laboratory"`` (the spec's primary) and keep the
    wall frame as ``cd_wall``.
    """
    mod = _load_run_module()
    src = RUN_PY.read_text()
    assert 'force_frame="laboratory"' in src, (
        "run.py must call bfl_force_ledger_sparse with force_frame='laboratory' "
        "(the spec's PRIMARY caliber — the conservative momentum-exchange "
        "ledger); the wall frame is the interpolation-correction term and is "
        "NOT the drag observable."
    )
    # The PRIMARY observable (the "cd" field in the history) must be the
    # laboratory frame — the pre-fix (round-2 regression) run.py wrote
    # "cd" from the wall frame (force_wall), which is the ~10x-smaller
    # interpolation-correction term.
    assert '"cd": float(force_lab[0].item())' in src, (
        "run.py must record the PRIMARY drag (cd) from the laboratory frame "
        "(force_lab); the pre-fix run.py recorded cd from the wall frame "
        "(force_wall), which is NOT the drag observable."
    )
    assert '"cd_wall"' in src, (
        "run.py must keep the wall frame as a cross-check (cd_wall) so the "
        "interpolation-correction term is visible in every run."
    )


def test_lab_frame_is_primary(tmp_path):
    """On a tiny Re=10 D=20 case the laboratory-frame Cd (the primary) must
    be the physically meaningful drag (positive, O(1) in the Cd scale), while
    the wall-frame cross-check (``cd_wall``) is the much smaller
    interpolation-correction term.

    This is the discriminating signature of the R2 fix: the laboratory frame
    (``cd``) carries the full momentum-exchange ledger and converges toward
    the Schiller-Naumann reference from above (the 4D ladder box adds
    blockage), while the wall frame (``cd_wall``) is the BFL
    interpolation-correction term and is ~10x smaller.
    """
    mod = _load_run_module()
    meta = mod.run_arm(
        str(tmp_path / "tiny.json"),
        re=10.0,
        d=20,
        steps=20,
        domain="ladder",
        sample=10,
        window=100,
        flush=20,
    )
    cd_lab = meta["cd_window"]
    cd_wall = meta["cd_wall_window"]
    assert cd_wall is not None, "cd_wall_window must be present (wall-frame cross-check)"
    # The laboratory frame (primary) is the full momentum-exchange ledger:
    # it must be a positive drag and LARGER than the interpolation-correction
    # term (the wall frame), which is ~10x smaller.
    assert cd_lab > cd_wall, (
        f"laboratory-frame Cd ({cd_lab:.3f}) must be above the wall-frame "
        f"Cd ({cd_wall:.3f}); the wall frame is the BFL interpolation "
        "correction and is NOT the drag observable."
    )
    # sanity: both are finite and the lab frame is a positive drag
    assert 0.0 < cd_lab < 100.0, f"laboratory-frame Cd {cd_lab:.3f} out of physical range"
