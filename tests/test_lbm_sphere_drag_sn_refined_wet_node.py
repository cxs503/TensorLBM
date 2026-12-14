"""Regression test for BENCH-LBM-SPHERE-DRAG-SN-REFINED (m32119, R3 solver/case fix).

Root cause of the m32052 FAIL (Re=10 Cd=4.526 vs ref 4.151, +9.04% > 8%):

The case pinned the BFL per-link momentum ledger in the *laboratory* frame
(``bfl_force_ledger_sparse`` default ``force_frame="laboratory"``) as the
primary drag observable.  The R3 in-repo diagnostics
(``runs/diag_force_methods.json``, m32119) show that on a D=20 Re=10 sphere
(1.6% area blockage, the same 7D-lateral domain as the verified Re=100
register) the laboratory-frame BFL ledger reads Cd=4.526 (+9.04% vs the
Schiller-Naumann reference) while the *wet-node* Ladd (1994) momentum
exchange (``momentum_exchange_wet_node``, ``links="full"`` — the complete
fluid->solid link set including the staircase corner links) reads
Cd=4.165 (+0.33%) on the *same* flow field.  The wet-node estimator measures
the momentum carried by the populations that have just streamed onto the
solid node (``f_q(x_s)``, post-streaming pre-bounce-back) — the exact
per-step momentum handed to the wall — and is free of the spurious linear
free-stream background that the ``f_q(x_f)+f_opp(x_s)`` pairing of
``momentum_exchange_standard`` leaves uncancelled (the historical +264.6%
Re=100 failure).  The D-scaling diagnostic (``runs/diag_re10_resolution.json``)
confirms the Re=10 error is *not* a resolution effect: D=20 -> +9.56%,
D=24 -> +9.97% (the laboratory-frame bias is flat in D).

Fix (minimal, in the case implementation ``benchmarks/LBM-SPHERE-DRAG-SN-REFINED/run.py``):
  * primary observable = ``momentum_exchange_wet_node(f, solid, near)``
    (``links="full"`` — the complete fluid->solid link set)
  * the BFL laboratory-frame ledger kept as a cross-check (``cd_bfl_lab`` in
    the output), so the pre-fix bias is visible in every run.

These two properties are asserted below.  Both fail on the pre-fix config
(``bfl_force_ledger_sparse(..., force_frame="laboratory")`` as the primary,
no ``cd_bfl_lab`` cross-check) and pass post-fix.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-DRAG-SN-REFINED" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sn_refined_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_arm_uses_wet_node_mem(tmp_path):
    """The case must use the wet-node Ladd (1994) momentum exchange
    (``momentum_exchange_wet_node``, ``links="full"``) as the PRIMARY drag
    observable.

    Pre-fix (m32052) the run.py called ``bfl_force_ledger_sparse`` with
    ``force_frame="laboratory"`` as the primary — but the R3 diagnostics show
    that on a D=20 Re=10 sphere the laboratory-frame BFL ledger reads
    +9.04% vs the Schiller-Naumann reference (flat in D: D=20 -> +9.56%,
    D=24 -> +9.97%), while the wet-node MEM reads +0.33% on the same field.
    Post-fix it must call ``momentum_exchange_wet_node`` as the primary.
    """
    _load_run_module()
    src = RUN_PY.read_text()
    assert "momentum_exchange_wet_node" in src, (
        "run.py must call momentum_exchange_wet_node (the complete "
        "fluid->solid link set, including the staircase corner links) as the "
        "PRIMARY drag observable; the R3 diagnostics show it reads +0.33% vs "
        "Schiller-Naumann on a D=20 Re=10 sphere while the BFL laboratory "
        "frame reads +9.04%."
    )
    # The PRIMARY observable (the "cd" field in the history) must be the
    # wet-node MEM — the pre-fix run.py recorded "cd" from the BFL
    # laboratory-frame ledger (force3), which is the +9% biased caliber.
    assert '"cd": float(fwet[0])' in src, (
        "run.py must record the PRIMARY drag (cd) from the wet-node MEM "
        "(fwet); the pre-fix run.py recorded cd from the BFL laboratory "
        "frame (force3), which is the +9% biased caliber."
    )
    assert '"cd_bfl_lab"' in src, (
        "run.py must keep the BFL laboratory-frame ledger as a cross-check "
        "(cd_bfl_lab) so the pre-fix bias is visible in every run."
    )


def test_wet_node_is_primary(tmp_path):
    """On a tiny Re=10 D=20 case the wet-node MEM Cd (the primary) must be
    the physically meaningful drag (positive, O(1) in the Cd scale), while
    the BFL laboratory-frame cross-check (``cd_bfl_lab``) is present and
    larger (the pre-fix +9% bias).

    This is the discriminating signature of the R3 fix: the wet-node MEM
    measures the exact per-step momentum handed to the wall (the populations
    that have just streamed onto the solid node), while the BFL laboratory
    frame carries the +9% laboratory-frame bias on the same field.
    """
    mod = _load_run_module()
    meta, _hist = mod.run_arm(
        Re=10,
        D=20,
        steps=20,
        lat=3.0,
        up=3.0,
        down=4.0,
        nu=0.08,
        ulb=0.04,
        sample=10,
        window_frac=1.0,
        verbose=False,
    )
    cd_wet = meta["cd_window"]
    cd_bfl = meta["cd_bfl_lab_window"]
    assert cd_bfl is not None, "cd_bfl_lab_window must be present (BFL lab-frame cross-check)"
    # The wet-node MEM (primary) is the exact per-step momentum exchange: it
    # must be a positive drag and LOWER than the BFL laboratory frame (which
    # carries the +9% bias on the same field).
    assert 0.0 < cd_wet < cd_bfl, (
        f"wet-node Cd ({cd_wet:.3f}) must be a positive drag below the BFL "
        f"laboratory-frame Cd ({cd_bfl:.3f}); the BFL lab frame carries the "
        "+9% bias and is NOT the primary drag observable."
    )
    # sanity: both are finite and the wet-node Cd is a positive drag
    assert 0.0 < cd_wet < 100.0, f"wet-node Cd {cd_wet:.3f} out of physical range"


if __name__ == "__main__":
    import sys

    sys.exit(__import__("pytest").main([__file__, "-v"]))
