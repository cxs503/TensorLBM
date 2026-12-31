"""Regression tests for the independent audit of the 20-step GEMM-vs-eager gradient evidence.

Audited artifact (read-only): ``docs/evidence/adapp_1231_1021_17/`` and
``tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py``.

The audit script ``tools/theme_adapp_1231_1521_12_gemm_grad_audit.py`` holds the measurement code;
this module re-runs its cheap phases so the audit's factual statements stay executable:

* the six archived comparisons reproduce from an independent rollout;
* every arm turns red for a relative defect <= 1e-5 in the kernel only the GEMM chain resolves
  (predeclared sensitivity gate);
* the kernel-level VJPs agree with central differences (the independent check a shared-kernel
  identity comparison cannot provide);
* the single-step number quoted by the audited README is the same measurement as step 1 of the
  audited harness, and the 20-step growth is dominated by gradient conditioning, not by
  accumulated forward round-off.

Two characterisation tests pin the audit's main finding -- the cumulant arm of both audited
harnesses calls the *same* collision-kernel object in both chains, so a defect of that kernel is
invisible to the comparison.  They are guarded by ``skipif`` on that very condition: once the GEMM
path owns a distinct cumulant kernel they skip (and the audit report has to be updated), instead of
turning a fixed defect into a permanently red test.

All numbers are generated here; nothing is hard-coded except the predeclared gates and tolerances.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "tools/theme_adapp_1231_1521_12_gemm_grad_audit.py"
EVIDENCE_PATH = REPO_ROOT / "docs/evidence/adapp_1231_1521_12/audit_evidence.json"
SINGLE_STEP_ARCHIVED = REPO_ROOT / "docs/evidence/adapp_1231_1401_12/gemm_eager_grad_evidence.json"


def _load_audit():
    spec = importlib.util.spec_from_file_location("theme_adapp_1231_1521_12_audit", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = _load_audit()
F0 = audit.make_ic()
TOL = audit.TOL
REPRO_GATE = audit.REPRO_GATE


def test_archived_rows_reproduce_from_independent_rollout() -> None:
    """The six archived rel_err values reproduce within the predeclared 1e-9 gate."""
    payload = audit.phase_repro()
    for row in payload["rows"]:
        assert row["reproduced_within_gate"], (
            f"{row['collision']}: archived vs re-run differ: "
            f"tau {row['reproduction']['rel_err_tau']}, f0 {row['reproduction']['rel_err_f0']}"
        )
        assert row["run"]["instrumentation_ok"]
        # the archived rel_err must be the arithmetic result of the archived gradients
        assert row["archived_arithmetic"]["rel_err_tau_consistent"]


def test_every_arm_detects_a_gemm_only_kernel_defect() -> None:
    """Predeclared sensitivity gate: eps = 1e-5 in the GEMM-only kernel turns every arm red."""
    for coll in audit.COLLISIONS:
        red = audit.run_comparison(coll, F0, audit.STEPS, "gemm_only", audit.SENSITIVITY_GATE, False)
        assert (not red["pass_tau"]) and (not red["pass_f0"]), (
            f"{coll}: a {audit.SENSITIVITY_GATE} defect in the GEMM-only kernel was not detected "
            f"(rel_err_tau={red['rel_err_tau']:.3e}, rel_err_f0={red['rel_err_f0']:.3e})"
        )
        green = audit.run_comparison(coll, F0, audit.STEPS, "gemm_only", 1e-9, False)
        assert green["pass_tau"] and green["pass_f0"], (
            f"{coll}: the 1e-9 rung is expected to stay inside the contract "
            f"(rel_err_tau={green['rel_err_tau']:.3e}, rel_err_f0={green['rel_err_f0']:.3e})"
        )


def test_kernel_vjp_consistent_with_central_difference() -> None:
    """Kernel-level VJP vs 4th-order central differences along 8 random directions."""
    payload = audit.phase_fd()
    assert payload["n_dirs"] >= 8
    for row in payload["rows"]:
        assert row["consistent_with_fd_gate"], (
            f"{row['kernel']}: max directional rel err {row['max_rel_err_directional_fd4']:.3e}, "
            f"tau rel err {row['rel_err_tau_fd4']:.3e} (gate {audit.FD_GATE})"
        )


def test_cumulant_chain_vjp_matches_central_difference() -> None:
    """Rollout-level independent check for the arm that compares a function with itself.

    The full evidence uses 8 directions for all three operators; this regression test keeps the
    runtime small by using the first 4 directions of the same seeded draw for the cumulant chain.
    """
    payload = audit.phase_chain_fd(collisions=("cumulant",), n_dirs=4)
    row = payload["rows"][0]
    assert row["collision"] == "cumulant"
    assert row["consistent_with_fd_gate"], (
        f"cumulant 20-step chain: max directional rel err {row['max_rel_err_directional_fd4']:.3e}, "
        f"tau rel err {row['rel_err_tau_fd4']:.3e} (gate {audit.FD_GATE})"
    )


def test_step_sweep_reproduces_single_step_number_and_decomposes_growth() -> None:
    """Step 1 of the audited harness is the number the README quotes; growth is conditioning-led."""
    payload = audit.phase_steps()
    single = {r["collision"]: r for r in json.loads(SINGLE_STEP_ARCHIVED.read_text())}
    bgk = payload["summary"]["bgk"]
    quoted = single["bgk"]["rel_err"]
    assert abs(bgk["rel_err_tau_step1"] - quoted) <= REPRO_GATE * quoted, (
        f"step-1 bgk rel_err_tau {bgk['rel_err_tau_step1']:.6e} is not the quoted {quoted:.6e}"
    )
    assert bgk["growth_ratio_20_over_1"] > 1.0
    assert bgk["amplification_growth_20_over_1"] > bgk["forward_growth_20_over_1"], (
        "the 20-step growth should be dominated by gradient conditioning, not forward accumulation"
    )
    # the identity arm stays exactly zero at every step count
    for row in payload["rows"]:
        if row["collision"] == "cumulant":
            assert row["rel_err_tau"] == 0.0 and row["rel_err_f0"] == 0.0
            assert row["forward_bitwise_identical_steps"] == row["steps"]


_SHARED = {
    row["collision"]: row["multistep_harness_shares_kernel_object"]
    for row in audit.audited_harness_identity()["rows"]
}


@pytest.mark.skipif(
    not _SHARED.get("cumulant", False),
    reason="the GEMM path now resolves a distinct cumulant kernel; the audit finding is resolved "
    "and the audit report must be updated",
)
def test_cumulant_arm_of_both_harnesses_is_a_shared_kernel_comparison() -> None:
    """Finding F1: both audited harnesses hand the eager chain the GEMM chain's cumulant kernel."""
    identity = audit.audited_harness_identity()
    rows = {r["collision"]: r for r in identity["rows"]}
    assert rows["cumulant"]["multistep_harness_shares_kernel_object"]
    assert rows["cumulant"]["single_step_harness_shares_kernel_object"]
    assert rows["cumulant"]["single_step_archived_g_bitwise_equal"]
    assert rows["cumulant"]["single_step_archived_rel_err"] == 0.0
    # the arms that do compare two implementations must not share a kernel object
    for coll in ("bgk", "mrt"):
        assert not rows[coll]["multistep_harness_shares_kernel_object"]
        assert not rows[coll]["single_step_harness_shares_kernel_object"]


@pytest.mark.skipif(
    not _SHARED.get("cumulant", False),
    reason="the GEMM path now resolves a distinct cumulant kernel; the audit finding is resolved "
    "and the audit report must be updated",
)
def test_shared_kernel_defect_is_invisible_to_the_cumulant_arm() -> None:
    """Finding F1: a 1e-2 relative defect of the shared cumulant kernel leaves rel_err at 0."""
    r = audit.run_comparison("cumulant", F0, audit.STEPS, "shared", 1e-2, True)
    assert r["kernels_shared_object"]
    assert r["rel_err_tau"] == 0.0 and r["rel_err_f0"] == 0.0
    assert r["forward_digests_identical_all_steps"]
    assert r["forward_bitwise_identical_steps"] == audit.STEPS
    # the audited parameter-mismatch control type is nevertheless red for the same arm
    c = audit.run_comparison("cumulant", F0, audit.STEPS, "none", 0.0, False, tau_shift=1e-3)
    assert not c["pass_tau"]


def test_evidence_file_is_present_and_self_consistent() -> None:
    """The archived audit evidence exists and its summary rows agree with a fresh run."""
    payload = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    assert payload["audited_artifact"] == "docs/evidence/adapp_1231_1021_17"
    arms = {(a["collision"], a["mode"]): a for a in payload["sensitivity"]["arms"]}
    assert arms[("cumulant", "shared")]["identity_comparison"] is True
    for coll in audit.COLLISIONS:
        assert arms[(coll, "gemm_only")]["detects_gate"] is True
    assert all(row["consistent_with_fd_gate"] for row in payload["fd"]["rows"])
    assert all(row["consistent_with_fd_gate"] for row in payload["chain_fd"]["rows"])
    assert payload["chain_fd"]["n_dirs"] >= 8
    assert all(row["reproduced_within_gate"] for row in payload["repro"]["rows"])
