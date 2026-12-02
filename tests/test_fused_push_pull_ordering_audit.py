"""Non-degenerate verification of the fused push-pull kernel (mission m29563).

The pre-existing equivalence test (``test_fused_push_pull_xval.py::
test_agrees_with_repo_ab_reference``) compares the fused kernel against
``collide_bgk(stream(f))`` starting from an **equilibrium** state.  On an
equilibrium the collision operator is the identity (``C f_eq = f_eq``), so that
comparison cannot distinguish the upstream ordering (``C S``) from the textbook
ordering (``S C``) -- it is a tautology, not evidence.

These tests close that hole:

* the upstream fidelity is certified against the *independent* NumPy
  transliteration of the upstream CUDA kernel from a **non-equilibrium** state
  (bit-level agreement expected);
* the operator-ordering difference is shown to be **visible** on that state
  (so the comparison is not vacuous) and to shrink with the grid;
* the shipped evidence bundle is checked against the tree it claims to
  describe (every path exists, the benchmark block carries numbers, the
  maturity-gate judge applied to the bundle reaches L4).
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "verified" / "fused_push_pull_aa_pattern"))
sys.path.insert(0, str(REPO / "benchmarks" / "verified" / "fused_push_pull_aa_pattern" / "evidence" / "m17839"))

from oss_port import OSSFusedStepper  # noqa: E402

import ordering_audit  # noqa: E402
from tensorlbm.fused_push_pull import FusedPushPullStepper  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

EVID = REPO / "benchmarks" / "verified" / "fused_push_pull_aa_pattern" / "evidence" / "m29563"


# ---------------------------------------------------------------- upstream fidelity
def test_non_equilibrium_state_matches_upstream_cuda_port_bitwise():
    """Non-degenerate upstream fidelity: identical bits on a non-equilibrium state."""
    n, steps = 24, 40
    f0 = ordering_audit.non_equilibrium_ic(n)
    fu = ordering_audit.run_fused(f0, ordering_audit.TAU, steps)
    oss = ordering_audit.run_oss(f0, ordering_audit.TAU, steps)
    assert np.array_equal(fu.numpy(), oss), float(np.abs(fu.numpy() - oss).max())


def test_non_equilibrium_state_is_not_an_equilibrium():
    """Guard: the perturbation must actually leave the equilibrium subspace."""
    n = 24
    f0 = ordering_audit.non_equilibrium_ic(n)
    feq = ordering_audit.equilibrium_ic(n)
    assert float((f0 - feq).abs().max()) > 1e-6
    # the collision operator must not be the identity on it
    rho0, ux0, uy0 = ordering_audit.macroscopic(f0)
    post = collide_bgk(f0, ordering_audit.TAU)
    assert float((post - f0).abs().max()) > 1e-6


def test_equivalence_metric_is_a_tautology_only_on_an_equilibrium_state():
    """``run.py`` compares ``fused`` with ``C(ab)`` -- degenerate on an equilibrium.

    On an equilibrium state ``C f_eq = f_eq``, hence
    ``C (S C)^n f_eq = (C S)^n f_eq`` and the metric collapses to round-off no
    matter which operator ordering is used.  On a non-equilibrium state the same
    metric is a real number.  If this test fails, the shipped equivalence
    number is a tautology and proves nothing.
    """
    n, steps = 24, 60
    feq = ordering_audit.equilibrium_ic(n)
    fu_eq = ordering_audit.run_fused(feq, ordering_audit.TAU, steps)
    ab_eq = ordering_audit.run_ab(feq, ordering_audit.TAU, steps)
    degenerate = ordering_audit.rel_l2(fu_eq, collide_bgk(ab_eq, ordering_audit.TAU))
    assert degenerate < 1e-12, degenerate

    f0 = ordering_audit.non_equilibrium_ic(n)
    fu = ordering_audit.run_fused(f0, ordering_audit.TAU, steps)
    ab = ordering_audit.run_ab(f0, ordering_audit.TAU, steps)
    genuine = ordering_audit.rel_l2(fu, collide_bgk(ab, ordering_audit.TAU))
    assert genuine > ordering_audit.ORDERING_MIN_REL, genuine
    # the raw state difference is visible in both cases (the operators differ)
    assert ordering_audit.rel_l2(fu, ab) > ordering_audit.ORDERING_MIN_REL


def test_ordering_difference_shrinks_with_the_grid():
    """The two orderings are consistent discretisations: the gap must shrink."""
    coarse = ordering_audit.audit_grid(24, 60)
    fine = ordering_audit.audit_grid(32, 120)
    assert fine["ordering_state_rel_l2_vs_textbook_ab"] < coarse["ordering_state_rel_l2_vs_textbook_ab"]
    assert coarse["pass_fidelity"] and fine["pass_fidelity"]


def test_fused_kernel_is_the_upstream_ordering():
    """``fused == collide_bgk(stream(f))`` per step (upstream CS), not the AB (SC)."""
    n, steps = 16, 10
    f0 = ordering_audit.non_equilibrium_ic(n)
    fu = ordering_audit.run_fused(f0, ordering_audit.TAU, steps)
    cs = f0.clone()
    for _ in range(steps):
        cs = collide_bgk(stream(cs), ordering_audit.TAU)
    ab = ordering_audit.run_ab(f0, ordering_audit.TAU, steps)
    assert ordering_audit.rel_l2(fu, cs) < 1e-13
    assert ordering_audit.rel_l2(fu, ab) > ordering_audit.ORDERING_MIN_REL


def test_rough_field_fidelity_holds_and_ordering_gap_is_stated():
    """Rough (white-noise velocity) field: fidelity still bitwise, gap is large.

    The KB card ``cap:TensorLBM:m18111_XVAL-LBM-FUSED-KERNEL-TYPE-SELECTOR``
    records "C o S != S o C: 14.5 % on random non-equilibrium fields"; the
    audit must reproduce that worst case instead of only the benign one.
    """
    n = 32
    f_rough = ordering_audit.rough_ic(n)
    fu = ordering_audit.run_fused(f_rough, ordering_audit.TAU, 1)
    oss = ordering_audit.run_oss(f_rough, ordering_audit.TAU, 1)
    assert np.array_equal(fu.numpy(), oss)
    cs1 = collide_bgk(stream(f_rough), ordering_audit.TAU)
    ab1 = ordering_audit.run_ab(f_rough, ordering_audit.TAU, 1)
    gap = float((cs1 - ab1).abs().max() / f_rough.abs().max())
    assert gap > 0.05, gap  # O(10 %), near the 15 % owner gate


# ---------------------------------------------------------------- shipped evidence
def test_evidence_bundle_paths_exist_and_carry_numbers():
    ev_path = EVID / "evidence.json"
    if not ev_path.exists():
        pytest.skip("evidence bundle not built yet (run the m29563 entry point)")
    ev = json.loads(ev_path.read_text())
    for key in ("impl_files", "entry", "run_artifacts"):
        assert ev.get(key), key
        for p in ev[key]:
            assert (REPO / p).exists(), f"{key}: {p}"
    # integration_callers are grep needles, not paths: each must occur in a .py file
    assert ev.get("integration_callers")
    for needle in ev["integration_callers"]:
        hit = [
            f for f in REPO.rglob("*.py")
            if needle in f.read_text(errors="ignore")
        ]
        assert hit, f"integration_callers: {needle}"
    rows = ev["benchmark"]["rows"]
    assert rows
    for row in rows:
        assert isinstance(row["got"], (int, float)), row
        if row.get("passed") is not None:
            assert isinstance(row["passed"], bool)
    assert ev["repro_cmd"].startswith("python ")


def test_gate_selfcheck_reaches_l4():
    """The platform's own maturity-gate judge, applied to the shipped bundle."""
    sys.path.insert(0, str(EVID))
    try:
        import gate_selfcheck
    finally:
        sys.path.remove(str(EVID))
    ev_path = EVID / "evidence.json"
    if not ev_path.exists():
        pytest.skip("evidence bundle not built yet (run the m29563 entry point)")
    ev = json.loads(ev_path.read_text())
    level, reasons = gate_selfcheck.judge(4, ev, [REPO], REPO)
    assert level == 4, reasons


def test_gate_selfcheck_finds_the_repo_root_on_its_own():
    """The auditor's most likely command is the script with no arguments."""
    sys.path.insert(0, str(EVID))
    try:
        import gate_selfcheck
    finally:
        sys.path.remove(str(EVID))
    root = gate_selfcheck.find_repo_root(EVID)
    assert (root / "pyproject.toml").is_file(), root
    assert (root / "src" / "tensorlbm").is_dir(), root
    assert root == REPO


def test_shipped_ordering_audit_json_is_consistent_with_the_tree():
    path = REPO / "benchmarks" / "verified" / "fused_push_pull_aa_pattern" / "ordering_audit.json"
    if not path.exists():
        pytest.skip("ordering audit not built yet (run the m29563 entry point)")
    data = json.loads(path.read_text())
    assert data["anchor"] == "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN"
    for row in data["rows"]:
        assert row["pass_fidelity"], row
        assert row["fidelity_max_abs_vs_upstream_port"] <= ordering_audit.FIDELITY_ATOL, row
    for ctrl in data["controls"]:
        if ctrl["name"] != "reference_fidelity":
            assert ctrl["exceeds_fidelity_tolerance"], ctrl
    for row in data["rows"]:
        assert row["pass_rough_fidelity"], row
        assert row["pass_degeneracy_broken"], row
        assert row["rough_field_one_step_gap_rel_to_max_f"] > 0.05, row
