"""X296 tests — Q6 minimal fix proposal for X114-F1 (X10 dynamic-pressure omission).

Counterexample logic (protocol: tests must assert invariants, not just execute):
  * algebraic: for ANY raw force fx, old/corrected == q*L^2 exactly (<=1e-15),
    and the ratio scales with L^2 (the distinguishing signature of a missing
    dynamic-pressure factor, independent of fx/Re/steps);
  * committed evidence: all 6 X114 runs satisfy X10/correct == q*L^2 (<=1e-12);
  * end-to-end: one container micro-run (L=12, 60 steps) through the production
    path reproduces the identity on the same fx sequence (<=1e-12);
  * fix: the generated diff applies (git apply --check), the patched source
    compiles, the patched functions implement the corrected formulas (<=1e-12),
    and the working tree is restored bit-identically;
  * guards: non-finite / non-positive inputs are rejected.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x296_x10_dynamic_pressure_fix import (  # noqa: E402
    ANALYTICAL_AREA_RATIO,
    REPO_ROOT,
    X10_PATH,
    build_fix_diff,
    check_committed_x114_evidence,
    check_diff_applies,
    corrected_ct_analytical,
    corrected_ct_pidl,
    dynamic_pressure,
    rel_diff,
    run_micro_case,
    x10_ct_analytical_old,
    x10_ct_pidl_old,
)

U_IN = 0.06
RHO0 = 1.0
Q = 0.5 * RHO0 * U_IN * U_IN  # 0.0018
R_OVER_L = 0.058343056589365005  # X114 L=40 production value


def test_dynamic_pressure_value():
    assert dynamic_pressure(U_IN, RHO0) == pytest.approx(0.0018, rel=1e-15)
    assert dynamic_pressure(0.1, 2.0) == pytest.approx(0.01, rel=1e-15)


@pytest.mark.parametrize("L", [12.0, 20.0, 40.0, 60.0])
@pytest.mark.parametrize("fx", [1.0, -3.7, 123.456])
def test_identity_algebraic_scales_with_L2(L, fx):
    """old/corrected == q*L^2 for any raw force; the L^2 scaling is the
    distinguishing signature of the missing dynamic-pressure factor."""
    old_a = x10_ct_analytical_old(fx)
    new_a = corrected_ct_analytical(fx, L, U_IN, RHO0)
    assert rel_diff(old_a / new_a, Q * L * L) <= 1e-15
    old_p = x10_ct_pidl_old(fx, R_OVER_L)
    new_p = corrected_ct_pidl(fx, R_OVER_L, L, U_IN, RHO0)
    assert rel_diff(old_p / new_p, Q * L * L) <= 1e-15


def test_identity_independent_of_fx():
    """The ratio must not depend on the force value (normalization defect,
    not a physics effect)."""
    ratios = set()
    for fx in (1e-3, 1.0, -42.0):
        ratios.add(rel_diff(
            x10_ct_analytical_old(fx) / corrected_ct_analytical(fx, 40.0, U_IN, RHO0),
            Q * 1600.0,
        ))
    assert max(ratios) <= 1e-15


def test_committed_x114_evidence_identity():
    ev = check_committed_x114_evidence()
    assert ev["n_runs"] == 6
    assert ev["max_rel_diff_vs_qL2"] <= 1e-12
    # every row individually
    for row in ev["rows"]:
        assert row["rel_diff"] <= 1e-12


@pytest.fixture(scope="module")
def micro():
    out = run_micro_case()
    assert "error" not in out, out.get("error")
    return out


def test_micro_case_end_to_end(micro):
    assert micro["analytical"]["ratio_rel_diff"] <= 1e-12
    assert "ratio_rel_diff" in micro["pidl"]
    assert micro["pidl"]["ratio_rel_diff"] <= 1e-12
    assert micro["expected_ratio_qL2"] == pytest.approx(Q * 144.0, rel=1e-15)
    assert math.isfinite(micro["fx_mean_tail"])
    assert micro["stationary"].startswith("未定常")


def test_fix_diff_applies_and_semantics():
    diff = build_fix_diff()
    assert diff
    res = check_diff_applies(diff)
    assert res["git_apply_check_rc"] == 0
    assert res["temp_apply_rc"] == 0
    assert res["py_compile_rc"] == 0
    assert res["restored_identical"] is True
    sem = res["patched_semantics"]
    assert sem["analytical_rel_diff"] <= 1e-12
    assert sem["pidl_rel_diff"] <= 1e-12


def test_fix_diff_is_minimal():
    diff = build_fix_diff()
    added = [l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    # 6 replacement blocks: 2 signature/docstring rewrites, 1 param add,
    # 1 config param add, 1 q_dyn line + call rewrite, 1 call rewrite
    assert len(added) <= 20
    assert len(removed) <= 15


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_bad_dynamic_pressure_inputs(bad):
    with pytest.raises(ValueError):
        dynamic_pressure(bad, RHO0)
    with pytest.raises(ValueError):
        dynamic_pressure(U_IN, bad)


def test_rejects_bad_force_and_geometry():
    with pytest.raises(ValueError):
        corrected_ct_analytical(float("nan"), 12.0, U_IN, RHO0)
    with pytest.raises(ValueError):
        corrected_ct_analytical(1.0, 0.0, U_IN, RHO0)
    with pytest.raises(ValueError):
        corrected_ct_pidl(1.0, float("nan"), 12.0, U_IN, RHO0)
    with pytest.raises(ValueError):
        corrected_ct_pidl(1.0, R_OVER_L, -12.0, U_IN, RHO0)


def test_x10_file_present_and_unmodified_by_tests():
    assert X10_PATH.exists()
    src = X10_PATH.read_text(encoding="utf-8")
    # the defect is still live in the working tree (we never modify it)
    assert "def compute_ct_analytical(fx: float) -> float:" in src
    assert "return fx / ANALYTICAL_AREA_RATIO" in src
    assert ANALYTICAL_AREA_RATIO == 0.315764851302
