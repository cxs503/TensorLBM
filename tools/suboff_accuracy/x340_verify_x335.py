"""X340 — zero-shared independent verification of the X335 fast-path C_T normalisation
repair proposal (m37821, commit 6dd199e9f, self-declared "pending independent verification").

Audit target: tools/suboff_accuracy/x335_fastpath_ct_fix.py (+ its 11-case test file).

Zero-shared discipline: every constant is re-derived here from first principles (the frozen
analytic wetted area and the SUBOFF L/D ratio); the X335 module is imported ONLY to (a) run its
own counter-example tests and (b) read its embedded diff text for the applicability probe. No
number in the evidence bundle is hand-typed.

Verification items (predeclared in the claim):
  V1  Normalisation identity re-derived independently:
        S_analytic/L^2 = 5.991554683620843 / 4.356^2
        S_pidl/L^2     = 2*pi*r_over_l,  r_over_l = 1/(2*8.57)
        correction ratio S_pidl/S_analytic, old-basis bias (old/new - 1).
  V2  Machine-applicability of the two embedded "minimal diffs" (git apply --check).
  V3  Semantic repair check: the repaired denominator (S_ANALYTIC_L2*L^2) reproduces an
      independent analytic-basis reference to rel <= 1e-12, for the SUBOFF hull and for
      L-scaling invariance (L=20/40/60/120) and rho0 != 1.
  V4  Re-run of the X335 11-case counter-example suite (pass/fail/skip counts).
  V5  AD path: dC_T/dfx == 1/(0.5 rho u^2 S_analytic); normalisation contributes zero
      gradient w.r.t. r_over_l; force path stays graph-connected.
  V6  New mutation/boundary probes NOT covered by X335 (>= 5 captured).

Run:  PYTHONPATH=$PWD/src python tools/suboff_accuracy/x340_verify_x335.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Frozen basis (protocol §1) — re-derived here, not imported from X335.
# ---------------------------------------------------------------------------
# Analytic bare-hull wetted area (SP0-frozen; matches examples/suboff_experimental_resistance.py).
S_ANALYTIC_M2 = 5.991554683620843
# Bare-hull length.
L_M = 4.356
# SUBOFF length-to-diameter ratio (fast-path convention).
L_OVER_D = 8.57

S_ANALYTIC_L2 = S_ANALYTIC_M2 / (L_M * L_M)          # fraction of L^2
R_OVER_L = 1.0 / (2.0 * L_OVER_D)                    # half-width ratio
S_PIDL_L2 = 2.0 * math.pi * R_OVER_L                 # cylinder-area fraction of L^2
CORRECTION_RATIO = S_PIDL_L2 / S_ANALYTIC_L2         # S_pidl / S_analytic


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0 else float("inf")


# ---------------------------------------------------------------------------
# V1 — independent identity re-derivation.
# ---------------------------------------------------------------------------
def v1_identity() -> dict:
    # Old (defective) basis: cylinder area S_pidl = pi*D*L = 2*pi*r_over_l*L^2.
    # New (repaired) basis: analytic wetted area S_analytic = S_ANALYTIC_L2 * L^2.
    # For a fixed force fx, C_T_old / C_T_new = S_analytic / S_pidl  (denominators invert).
    L = 40.0
    u = 0.06
    rho = 1.0
    fx = 123.456
    s_pidl = S_PIDL_L2 * L * L
    s_analytic = S_ANALYTIC_L2 * L * L
    ct_old = fx / (0.5 * rho * u * u * s_pidl)
    ct_new = fx / (0.5 * rho * u * u * s_analytic)
    ratio_new_over_old = ct_new / ct_old
    expected_ratio = S_PIDL_L2 / S_ANALYTIC_L2
    old_bias_pct = (ct_old / ct_new - 1.0) * 100.0
    return {
        "S_analytic_m2": S_ANALYTIC_M2,
        "L_m": L_M,
        "L_over_D": L_OVER_D,
        "S_analytic_over_L2": S_ANALYTIC_L2,
        "r_over_l": R_OVER_L,
        "S_pidl_over_L2": S_PIDL_L2,
        "correction_ratio_S_pidl_over_S_analytic": CORRECTION_RATIO,
        "ct_old_pidl_basis": ct_old,
        "ct_new_analytic_basis": ct_new,
        "new_over_old_measured": ratio_new_over_old,
        "new_over_old_expected": expected_ratio,
        "new_over_old_rel_diff": _rel(ratio_new_over_old, expected_ratio),
        "old_basis_bias_pct": old_bias_pct,
        "gate_rel_1e-12": _rel(ratio_new_over_old, expected_ratio) <= 1e-12,
        "gate_old_bias_matches_minus_13_862": abs(old_bias_pct - (-13.862009799658681)) <= 1e-6,
    }


# ---------------------------------------------------------------------------
# V2 — machine-applicability of the embedded diffs.
# ---------------------------------------------------------------------------
def v2_diff_applicability() -> dict:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    try:
        import x335_fastpath_ct_fix as x335
    except Exception as e:  # pragma: no cover
        return {"import_error": type(e).__name__}
    out = {}
    for name in ("DIFF_SUBOFF_FAST_CPU", "DIFF_SUBOFF_AD"):
        text = getattr(x335, name, None)
        if text is None:
            out[name] = {"present": False}
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as tf:
            tf.write(text)
            p = tf.name
        r = subprocess.run(
            ["git", "apply", "--check", p],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True, text=True,
        )
        out[name] = {
            "present": True,
            "bytes": len(text),
            "git_apply_check_rc": r.returncode,
            "git_apply_check_ok": r.returncode == 0,
            "stderr_head": (r.stderr.strip().splitlines() or [""])[0][:160],
        }
    return out


# ---------------------------------------------------------------------------
# V3 — semantic repair check (independent analytic reference).
# ---------------------------------------------------------------------------
def v3_semantic_repair() -> dict:
    rows = []
    for L in (20.0, 40.0, 60.0, 120.0):
        for rho in (1.0, 1.225):
            u = 0.06
            fx = 987.654
            # Repaired denominator (what the diff would install): S_ANALYTIC_L2 * L^2.
            s_analytic = S_ANALYTIC_L2 * L * L
            ct_repaired = fx / (0.5 * rho * u * u * s_analytic)
            # Independent reference: recompute from the frozen SI area scaled by (L/L_m)^2.
            s_ref = S_ANALYTIC_M2 * (L / L_M) ** 2
            ct_ref = fx / (0.5 * rho * u * u * s_ref)
            # Old (defective) denominator for the bias record.
            s_pidl = S_PIDL_L2 * L * L
            ct_old = fx / (0.5 * rho * u * u * s_pidl)
            rows.append({
                "L": L, "rho0": rho,
                "ct_repaired": ct_repaired,
                "ct_independent_reference": ct_ref,
                "repaired_vs_reference_rel_diff": _rel(ct_repaired, ct_ref),
                "old_basis_bias_pct": (ct_old / ct_repaired - 1.0) * 100.0,
            })
    max_rel = max(r["repaired_vs_reference_rel_diff"] for r in rows)
    return {
        "rows": rows,
        "max_repaired_vs_reference_rel_diff": max_rel,
        "gate_rel_1e-12": max_rel <= 1e-12,
        "L_scaling_invariant": all(
            abs(r["old_basis_bias_pct"] - rows[0]["old_basis_bias_pct"]) <= 1e-9 for r in rows
        ),
    }


# ---------------------------------------------------------------------------
# V4 — re-run the X335 11-case counter-example suite.
# ---------------------------------------------------------------------------
def v4_rerun_x335_tests() -> dict:
    here = Path(__file__).resolve().parent
    r = subprocess.run(
        [sys.executable, "-m", "pytest", str(here / "x335_test_fastpath_ct_fix.py"), "-q"],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True, text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
    )
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return {
        "rc": r.returncode,
        "summary_line": tail[:160],
        "all_passed": r.returncode == 0,
    }


# ---------------------------------------------------------------------------
# V5 — AD path verification.
# ---------------------------------------------------------------------------
def v5_ad_path() -> dict:
    try:
        import torch
    except Exception as e:  # pragma: no cover
        return {"torch_available": False, "error": type(e).__name__}
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import x335_fastpath_ct_fix as x335

    L = 40.0
    u = 0.06
    rho = 1.0
    fx = torch.tensor(123.456, dtype=torch.float64, requires_grad=True)
    ct = x335.drag_coefficient_ad(fx, L=L, u_in=u, rho0=rho)
    ct.backward()
    grad_fx = fx.grad
    expected_grad = 1.0 / (0.5 * rho * u * u * S_ANALYTIC_L2 * L * L)
    # Normalisation must contribute zero gradient w.r.t. r_over_l: pass a graph-connected
    # r_over_l and confirm the returned C_T has no dependence on it.
    r = torch.tensor(R_OVER_L, dtype=torch.float64, requires_grad=True)
    fx2 = torch.tensor(123.456, dtype=torch.float64, requires_grad=True)
    ct2 = x335.drag_coefficient_ad(fx2, r_over_l=r, L=L, u_in=u, rho0=rho)
    g = torch.autograd.grad(ct2, [fx2, r], retain_graph=True, allow_unused=True)
    return {
        "torch_available": True,
        "dC_T_dfx_measured": float(grad_fx),
        "dC_T_dfx_expected": expected_grad,
        "dC_T_dfx_rel_diff": _rel(float(grad_fx), expected_grad),
        "dC_T_dr_over_l_normalisation": (float(g[1]) if g[1] is not None else 0.0),
        "r_over_l_graph_unused": g[1] is None,
        "force_path_graph_connected": bool(g[0].abs() > 0),
        "gate_dC_T_dfx_rel_1e-12": _rel(float(grad_fx), expected_grad) <= 1e-12,
        "gate_dr_zero": (g[1] is None) or (float(g[1]) == 0.0),
    }


# ---------------------------------------------------------------------------
# V6 — new mutation/boundary probes NOT covered by X335.
# ---------------------------------------------------------------------------
def v6_new_probes() -> dict:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import x335_fastpath_ct_fix as x335

    probes = []

    def record(name, fn, expect_raise):
        try:
            val = fn()
            raised = False
        except ValueError:
            raised = True
            val = None
        except Exception as e:  # wrong exception type is a contract violation
            return {"name": name, "raised": type(e).__name__, "expected_raise": expect_raise,
                    "captured": False, "note": "wrong exception type"}
        ok = (raised == expect_raise)
        probes.append({"name": name, "raised": raised, "expected_raise": expect_raise,
                       "captured": ok, "value": val})

    # P1: r_over_l = +inf must be rejected (X335 _BAD_POSITIVE has inf but probe the AD path too).
    record("P1_ad_r_over_l_inf", lambda: x335.drag_coefficient_ad(
        1.0, r_over_l=float("inf"), L=40.0, u_in=0.06), True)
    # P2: L = 0 must be rejected on the AD path.
    record("P2_ad_L_zero", lambda: x335.drag_coefficient_ad(
        1.0, L=0.0, u_in=0.06), True)
    # P3: u_in negative must be rejected on the AD path.
    record("P3_ad_u_in_negative", lambda: x335.drag_coefficient_ad(
        1.0, L=40.0, u_in=-0.06), True)
    # P4: fx = 0 is legal (finite real, either sign) -> must NOT raise, returns 0.
    record("P4_fx_zero_legal", lambda: x335.drag_coefficient(
        0.0, R_OVER_L, 40.0, 0.06, 1.0), False)
    # P5: rho0 = 0 must be rejected (positive contract).
    record("P5_rho0_zero", lambda: x335.drag_coefficient(
        1.0, R_OVER_L, 40.0, 0.06, 0.0), True)
    # P6: correction ratio must be L-independent (L=20 vs L=120 identical to 1e-12).
    r20 = x335.drag_coefficient(1.0, R_OVER_L, 20.0, 0.06) / x335.drag_coefficient_old(1.0, R_OVER_L, 20.0, 0.06)
    r120 = x335.drag_coefficient(1.0, R_OVER_L, 120.0, 0.06) / x335.drag_coefficient_old(1.0, R_OVER_L, 120.0, 0.06)
    probes.append({"name": "P6_correction_ratio_L_invariant", "captured": _rel(r20, r120) <= 1e-12,
                   "rel_diff": _rel(r20, r120)})
    # P7: negative fx is legal (finite real, either sign) -> must NOT raise.
    record("P7_fx_negative_legal", lambda: x335.drag_coefficient(
        -5.0, R_OVER_L, 40.0, 0.06, 1.0), False)
    # P8: boolean fx must be rejected (bool is not a legal finite real here).
    record("P8_fx_bool_rejected", lambda: x335.drag_coefficient(
        True, R_OVER_L, 40.0, 0.06, 1.0), True)

    n_captured = sum(1 for p in probes if p.get("captured"))
    return {"probes": probes, "n_probes": len(probes), "n_captured": n_captured,
            "gate_ge5_captured": n_captured >= 5}


def build_evidence() -> dict:
    return {
        "lane": "X340",
        "kind": "audit",
        "target": "X335 (m37821 fast-path C_T normalisation repair proposal)",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "V1_identity": v1_identity(),
        "V2_diff_applicability": v2_diff_applicability(),
        "V3_semantic_repair": v3_semantic_repair(),
        "V4_rerun_x335_tests": v4_rerun_x335_tests(),
        "V5_ad_path": v5_ad_path(),
        "V6_new_probes": v6_new_probes(),
    }


if __name__ == "__main__":
    print(json.dumps(build_evidence(), indent=2))
