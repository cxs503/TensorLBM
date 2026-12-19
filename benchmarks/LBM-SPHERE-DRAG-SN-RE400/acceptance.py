"""Fail-closed input contract for the fixed Re=400 grid-sensitivity pair."""

from __future__ import annotations

import math

TARGET_RE = 400.0
REL_TOL = 0.08


def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def _number(arm: dict, key: str) -> float:
    value = arm.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid numeric evidence: {key}")
    return float(value)


def evaluate_arm(arm: dict, diameter: int, rel_tol: float = REL_TOL) -> tuple[float, float, bool]:
    """Return independent reference, relative error and bounded acceptance.

    The numeric metadata tolerances only allow floating-point roundoff; the
    existing scientific Cd gate is unchanged. Invalid input is not a result.
    """
    if diameter not in (16, 20) or _number(arm, "D") != diameter:
        raise ValueError("incorrect arm diameter")
    if not math.isclose(_number(arm, "re_eff"), TARGET_RE, rel_tol=1e-12):
        raise ValueError("arm is not at Re=400")
    ref = cd_ref_schiller_naumann(TARGET_RE)
    if not math.isclose(_number(arm, "Cd_ref"), ref, rel_tol=1e-12):
        raise ValueError("embedded reference disagrees with Cd(400)")
    if not isinstance(arm.get("diverged"), bool):
        raise ValueError("diverged must be a boolean")
    if not math.isfinite(rel_tol) or not 0 <= rel_tol <= REL_TOL:
        raise ValueError("tolerance exceeds the case contract or is invalid")
    rel = (_number(arm, "Cd") - ref) / ref
    return ref, rel, abs(rel) <= rel_tol and not arm["diverged"]
