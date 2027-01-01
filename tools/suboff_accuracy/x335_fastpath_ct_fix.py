"""X335 — Q6-style repair proposal for the fast-path C_T normalisation defect (X327).

X327 (audit, target = the four production fast-path modules) established that the whole
fast-path C_T normalisation family normalises on the *cylinder* area

    S_pidl = pi * D * L = 2 * pi * r_over_l * L^2

instead of the SP0-frozen analytic bare-hull wetted area

    S_analytic = S_ANALYTIC_L2 * L^2,   S_ANALYTIC_L2 = 0.31576485088492634
               (= 5.991554683620843 m^2 at L = 4.356 m).

Consequence: every fast-path C_T is systematically low by the factor
S_analytic / S_pidl = 0.8613799020034133 (i.e. -13.862 %); the closed-form correction
ratio is S_pidl / S_analytic = 1.160927945583803 for the SUBOFF hull
(r_over_l = 1 / (2 * 8.57)).

X327 shipped a *post-hoc* correction tool (``correct_ct``).  This module is the missing
*source-level* repair: a repaired ``drag_coefficient`` on the analytic wetted-area basis
with the identical fail-closed contract, a differentiable variant for the AD path, and the
minimal diff for the two defining modules (``suboff_fast_cpu`` / ``suboff_ad``).  No
existing file is modified; the coordinator decides the merge path.

Frozen basis (protocol §1): the C_T definition must match
``examples/suboff_experimental_resistance.py`` / ``LBM-SUBOFF-BENCH`` (analytic bare-hull
wetted area).  Only total force is used; no pressure/friction decomposition is claimed.
"""

from __future__ import annotations

import math

# SP0-frozen analytic bare-hull wetted area, expressed as a fraction of L^2 (dimensionless,
# identical in SI and lattice units).  = 5.991554683620843 m^2 / 4.356^2.
S_ANALYTIC_L2 = 0.31576485088492634

# SUBOFF bare-hull half-width ratio used by the fast path (L/D = 8.57).
R_OVER_L_SUBOFF = 1.0 / (2.0 * 8.57)

# Cylinder-area fraction of L^2 for the SUBOFF hull: 2 * pi * r_over_l.
S_PIDL_L2_SUBOFF = 2.0 * math.pi * R_OVER_L_SUBOFF  # 0.3665802396254134

# Closed-form correction ratio S_pidl / S_analytic for the SUBOFF hull.
CORRECTION_RATIO_SUBOFF = S_PIDL_L2_SUBOFF / S_ANALYTIC_L2  # 1.160927945583803


def _require_finite_real(name: str, value) -> float:
    """Fail-closed: ``value`` must be a finite real (either sign legal)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real, got {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


def _require_positive_real(name: str, value) -> float:
    """Fail-closed: ``value`` must be a finite positive real."""
    v = _require_finite_real(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return v


def drag_coefficient_old(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Current production normalisation (cylinder area S = 2*pi*r_over_l*L^2).

    Faithful copy of ``tensorlbm.suboff_fast_cpu.drag_coefficient`` (the defective basis),
    kept here so the counter-example test is self-contained and does not import the
    production module.
    """
    num = _require_finite_real("fx", fx)
    r = _require_positive_real("r_over_l", r_over_l)
    length = _require_positive_real("L", L)
    u = _require_positive_real("u_in", u_in)
    rho = _require_positive_real("rho0", rho0)
    return num / (0.5 * rho * u * u * math.pi * 2.0 * r * length * length)


def drag_coefficient(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Repaired normalisation on the SP0-frozen analytic wetted-area basis.

    ``C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic)`` with ``S_analytic = S_ANALYTIC_L2 * L^2``.
    The area no longer depends on ``r_over_l``; ``r_over_l`` is still validated (it remains a
    legal geometric parameter) but no longer enters the denominator.  Fail-closed contract is
    identical to production: ``fx`` a finite real (either sign), ``r_over_l``/``L``/``u_in``/
    ``rho0`` finite positive reals; booleans and non-numeric values raise ``ValueError``.
    """
    num = _require_finite_real("fx", fx)
    _require_positive_real("r_over_l", r_over_l)
    length = _require_positive_real("L", L)
    u = _require_positive_real("u_in", u_in)
    rho = _require_positive_real("rho0", rho0)
    s_analytic = S_ANALYTIC_L2 * length * length
    return num / (0.5 * rho * u * u * s_analytic)


def correct_ct(ct_pidl: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Map a cylinder-basis C_T to the analytic basis (post-hoc, consistent with X327).

    ``C_T_analytic = C_T_pidl * (2*pi*r_over_l / S_ANALYTIC_L2)``; the ratio is independent of
    ``L`` (both areas scale as L^2).  Fail-closed: ``ct_pidl`` any finite real; the geometry
    scalars finite positive reals.
    """
    ct = _require_finite_real("ct_pidl", ct_pidl)
    r = _require_positive_real("r_over_l", r_over_l)
    _require_positive_real("L", L)
    _require_positive_real("u_in", u_in)
    _require_positive_real("rho0", rho0)
    return ct * (2.0 * math.pi * r / S_ANALYTIC_L2)


def drag_coefficient_ad(fx, *, r_over_l=None, L: float, u_in: float, rho0: float = 1.0):
    """Differentiable repaired normalisation for the AD path (``suboff_ad``).

    ``fx`` may be a torch tensor (graph-connected); the analytic area is a detached Python
    float constant, so the normalisation contributes no gradient with respect to ``r_over_l``
    (the total dC_T/dr_over_l then comes only from the force, as it physically should).
    ``r_over_l`` is validated on its detached value when supplied.
    """
    _validate_ad_scalar("fx", fx, positive=False)
    if r_over_l is not None:
        _validate_ad_scalar("r_over_l", r_over_l, positive=True)
    _validate_ad_scalar("L", L, positive=True)
    _validate_ad_scalar("u_in", u_in, positive=True)
    _validate_ad_scalar("rho0", rho0, positive=True)
    s_analytic = S_ANALYTIC_L2 * float(L) * float(L)
    return fx / (0.5 * float(rho0) * float(u_in) ** 2 * s_analytic)


def _validate_ad_scalar(name: str, value, *, positive: bool) -> None:
    """Fail-closed validation that reads detached values only and preserves the graph."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch is expected in this environment
        torch = None
    if torch is not None and torch.is_tensor(value):
        v = float(value.detach())
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite real, got {type(value).__name__}")
        v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and v <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")


# ---------------------------------------------------------------------------
# Minimal source-level repair diff (proposal only; no existing file is modified).
# ---------------------------------------------------------------------------

DIFF_SUBOFF_FAST_CPU = """\
--- a/src/tensorlbm/suboff_fast_cpu.py
+++ b/src/tensorlbm/suboff_fast_cpu.py
@@ module-level constants (add near the other module constants) @@
+# SP0-frozen analytic bare-hull wetted area as a fraction of L^2
+# (= 5.991554683620843 m^2 / 4.356^2).  Replaces the cylinder area pi*D*L.
+S_ANALYTIC_L2 = 0.31576485088492634
@@ def drag_coefficient @@
 def drag_coefficient(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
-    \"\"\"``Cd = fx / (0.5 rho u_in^2 S_wetted)``, ``S_wetted = pi D L`` with ``D = 2 r_over_l L`` (bare hull).
+    \"\"\"``Cd = fx / (0.5 rho u_in^2 S_wetted)``, ``S_wetted = S_ANALYTIC_L2 * L^2``
+    (SP0-frozen analytic bare-hull wetted area; the cylinder area pi*D*L is NOT the wetted area).
     ...
     num = _require_finite_real("fx", fx)
     r = _require_positive_real("r_over_l", r_over_l)
     length = _require_positive_real("L", L)
     u = _require_positive_real("u_in", u_in)
     rho = _require_positive_real("rho0", rho0)
-    return num / (0.5 * rho * u * u * math.pi * 2.0 * r * length * length)
+    return num / (0.5 * rho * u * u * S_ANALYTIC_L2 * length * length)
"""

DIFF_SUBOFF_AD = """\
--- a/src/tensorlbm/suboff_ad.py
+++ b/src/tensorlbm/suboff_ad.py
@@ module-level constants (add near the other module constants) @@
+# SP0-frozen analytic bare-hull wetted area as a fraction of L^2
+# (= 5.991554683620843 m^2 / 4.356^2).  Replaces the cylinder area pi*D*L.
+S_ANALYTIC_L2 = 0.31576485088492634
@@ class SuboffAdConfig, def drag_coefficient @@
     def drag_coefficient(
         self, fx: torch.Tensor | float, *, r_over_l: torch.Tensor | float | None = None
     ) -> torch.Tensor | float:
-        \"\"\"``Cd = fx / (0.5 rho0 u_in^2 pi D L)`` with ``D = 2 r_over_l L`` (bare hull).
+        \"\"\"``Cd = fx / (0.5 rho0 u_in^2 S_wetted)``, ``S_wetted = S_ANALYTIC_L2 * L^2``
+        (SP0-frozen analytic bare-hull wetted area).  The area no longer depends on r_over_l.
         ...
         r = self.r_over_l if r_over_l is None else r_over_l
         _validate_drag_scalar("fx", fx, positive=False)
         _validate_drag_scalar("r_over_l", r, positive=True)
         _validate_drag_scalar("L", self.L, positive=True)
         _validate_drag_scalar("u_in", self.u_in, positive=True)
         _validate_drag_scalar("rho0", self.rho0, positive=True)
-        return fx / (0.5 * self.rho0 * self.u_in**2 * math.pi * 2.0 * r * self.L * self.L)
+        return fx / (0.5 * self.rho0 * self.u_in**2 * S_ANALYTIC_L2 * self.L * self.L)
"""


def build_evidence() -> dict:
    """Deterministic, zero-solver-step evidence bundle (all numbers computed, none hand-typed)."""
    r = R_OVER_L_SUBOFF
    L = 40.0
    u = 0.06
    rho = 1.0
    fx = 123.456
    old = drag_coefficient_old(fx, r, L, u, rho)
    new = drag_coefficient(fx, r, L, u, rho)
    ratio = new / old
    expected_ratio = S_PIDL_L2_SUBOFF / S_ANALYTIC_L2
    # Independent analytic-basis reference (recomputed from the frozen constant, not from old/new).
    s_analytic = S_ANALYTIC_L2 * L * L
    ref = fx / (0.5 * rho * u * u * s_analytic)
    return {
        "lane": "X335",
        "kind": "audit",
        "target": "X327",
        "solver_steps": 0,
        "remote_jobs": 0,
        "S_ANALYTIC_L2": S_ANALYTIC_L2,
        "S_pidl_L2_suboff": S_PIDL_L2_SUBOFF,
        "correction_ratio_suboff": CORRECTION_RATIO_SUBOFF,
        "fx": fx,
        "r_over_l": r,
        "L": L,
        "u_in": u,
        "rho0": rho,
        "ct_old_pidl": old,
        "ct_new_analytic": new,
        "ct_independent_reference": ref,
        "new_over_old": ratio,
        "expected_new_over_old": expected_ratio,
        "new_over_old_rel_diff": abs(ratio - expected_ratio) / expected_ratio,
        "new_vs_reference_rel_diff": abs(new - ref) / abs(ref),
        "rel_err_pct_old_vs_analytic": (old / ref - 1.0) * 100.0,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(build_evidence(), indent=2))
