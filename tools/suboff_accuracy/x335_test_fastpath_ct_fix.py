"""X335 counter-example tests for the fast-path C_T normalisation repair (X327 defect).

Run (pytest):  PYTHONPATH=$PWD/src python -m pytest tools/suboff_accuracy/x335_test_fastpath_ct_fix.py -v
Run (standalone, no pytest needed):  PYTHONPATH=$PWD/src python tools/suboff_accuracy/x335_test_fastpath_ct_fix.py

Acceptance (predeclared in the claim):
  1. old/new C_T ratio == S_pidl/S_analytic == 1.160927945583803 (rel diff <= 1e-12).
  2. repaired C_T matches the independent analytic-basis reference (rel diff <= 1e-12).
  3. all fail-closed probes rejected with ValueError.
  4. differentiable variant: dC_T/dfx == 1/(0.5 rho u^2 S_analytic); normalisation
     contributes zero gradient w.r.t. r_over_l (area is a constant).
  5. zero solver steps, zero remote jobs (pure numeric identities).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x335_fastpath_ct_fix import (  # noqa: E402
    CORRECTION_RATIO_SUBOFF,
    R_OVER_L_SUBOFF,
    S_ANALYTIC_L2,
    S_PIDL_L2_SUBOFF,
    build_evidence,
    correct_ct,
    drag_coefficient,
    drag_coefficient_ad,
    drag_coefficient_old,
)

R = R_OVER_L_SUBOFF
L = 40.0
U = 0.06
RHO = 1.0
FX = 123.456

_BAD_POSITIVE = [float("nan"), float("inf"), -1.0, 0.0, True, "x", None, [1.0]]
_BAD_FX = [float("nan"), float("inf"), True, "x", None]


def test_old_over_new_ratio_matches_area_ratio():
    old = drag_coefficient_old(FX, R, L, U, RHO)
    new = drag_coefficient(FX, R, L, U, RHO)
    ratio = new / old
    expected = S_PIDL_L2_SUBOFF / S_ANALYTIC_L2
    assert abs(ratio - expected) / expected <= 1e-12
    # Frozen X327 number, reproduced to full double precision.
    assert abs(ratio - 1.160927945583803) / 1.160927945583803 <= 1e-12


def test_repaired_matches_independent_analytic_reference():
    new = drag_coefficient(FX, R, L, U, RHO)
    ref = FX / (0.5 * RHO * U * U * S_ANALYTIC_L2 * L * L)
    assert abs(new - ref) / abs(ref) <= 1e-12


def test_old_is_13_862_pct_low():
    old = drag_coefficient_old(FX, R, L, U, RHO)
    new = drag_coefficient(FX, R, L, U, RHO)
    rel = (old / new - 1.0) * 100.0
    assert abs(rel - (-13.862009799658672)) <= 1e-9


def test_ratio_is_L_independent():
    # Both areas scale as L^2, so the correction ratio must not depend on L.
    for l in (20.0, 40.0, 60.0, 120.0):
        old = drag_coefficient_old(FX, R, l, U, RHO)
        new = drag_coefficient(FX, R, l, U, RHO)
        assert abs(new / old - CORRECTION_RATIO_SUBOFF) / CORRECTION_RATIO_SUBOFF <= 1e-12


def test_correct_ct_consistent_with_repaired():
    old = drag_coefficient_old(FX, R, L, U, RHO)
    assert abs(correct_ct(old, R, L, U, RHO) / drag_coefficient(FX, R, L, U, RHO) - 1.0) <= 1e-12
    # Negative forces are legal (linear correction).
    assert abs(correct_ct(-1.0, R, L, U, RHO) - (-CORRECTION_RATIO_SUBOFF)) <= 1e-12


def test_fail_closed_positive_args_rejected():
    for arg in ("r_over_l", "L", "u_in", "rho0"):
        for bad in _BAD_POSITIVE:
            kwargs = {"r_over_l": R, "L": L, "u_in": U, "rho0": RHO}
            kwargs[arg] = bad
            for fn in (drag_coefficient, drag_coefficient_old):
                try:
                    fn(FX, **kwargs)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"{fn.__name__} accepted {arg}={bad!r}")


def test_fail_closed_fx_rejected():
    for bad in _BAD_FX:
        for fn in (drag_coefficient, drag_coefficient_old):
            try:
                fn(bad, R, L, U, RHO)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{fn.__name__} accepted fx={bad!r}")
    # Negative fx is legal (either sign of the force).
    assert math.isfinite(drag_coefficient(-FX, R, L, U, RHO))


def test_ad_gradient_wrt_fx():
    torch = _torch_or_skip()
    fx = torch.tensor(FX, dtype=torch.float64, requires_grad=True)
    ct = drag_coefficient_ad(fx, L=L, u_in=U, rho0=RHO)
    (g,) = torch.autograd.grad(ct, fx)
    expected = 1.0 / (0.5 * RHO * U * U * S_ANALYTIC_L2 * L * L)
    assert abs(float(g) - expected) / expected <= 1e-12


def test_ad_normalisation_has_no_r_over_l_gradient():
    torch = _torch_or_skip()
    # fx requires grad so ct has a grad_fn; the analytic area is a constant, so r_over_l
    # must be UNUSED by the normalisation (gradient None / 0).
    fx = torch.tensor(FX, dtype=torch.float64, requires_grad=True)
    r = torch.tensor(R, dtype=torch.float64, requires_grad=True)
    ct = drag_coefficient_ad(fx, r_over_l=r, L=L, u_in=U, rho0=RHO)
    g_fx, g_r = torch.autograd.grad(ct, [fx, r], allow_unused=True)
    assert g_r is None or float(g_r) == 0.0
    assert math.isfinite(float(g_fx))


def test_ad_graph_preserved_with_tensor_force():
    torch = _torch_or_skip()
    # Force that depends on r_over_l (toy geometry): total gradient must be finite and
    # equal to d(fx)/dr / (0.5 rho u^2 S_analytic).
    r = torch.tensor(R, dtype=torch.float64, requires_grad=True)
    fx = 100.0 * r  # toy: force proportional to half-width
    ct = drag_coefficient_ad(fx, r_over_l=r, L=L, u_in=U, rho0=RHO)
    (g,) = torch.autograd.grad(ct, r)
    expected = 100.0 / (0.5 * RHO * U * U * S_ANALYTIC_L2 * L * L)
    assert abs(float(g) - expected) / expected <= 1e-12


def test_zero_solver_steps_metadata():
    ev = build_evidence()
    assert ev["solver_steps"] == 0
    assert ev["remote_jobs"] == 0
    assert ev["new_over_old_rel_diff"] <= 1e-12
    assert ev["new_vs_reference_rel_diff"] <= 1e-12


def _torch_or_skip():
    try:
        import torch
    except Exception:
        print("SKIP (torch unavailable)")
        return None
    return torch


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    passed = failed = skipped = 0
    for n, f in fns:
        try:
            r = f()
            if r is None:
                passed += 1
                print("PASS", n)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", n, "->", repr(e)[:140])
    print(f"SUMMARY passed={passed} failed={failed} total={len(fns)}")
    sys.exit(1 if failed else 0)
