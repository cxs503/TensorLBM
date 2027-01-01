#!/usr/bin/env python3
"""X327: independent audit of the fast-path C_T normalisation family.

Audit target (pre-registered, see prereg/X327.json, kind=audit target=X320):
    The production fast-path family -- ``suboff_fast_cpu`` / ``suboff_fast_dist`` /
    ``suboff_ad`` / ``suboff_ad_shard`` -- all normalise the total-resistance
    coefficient through ``drag_coefficient`` with ``S = pi*D*L = 2*pi*r_over_l*L^2``
    (cylinder area), NOT the analytic bare-hull wetted area
    ``S = 0.31576485088492634 * L^2`` (= 5.991554683620843 m^2 at L=4.356 m,
    the SP0-frozen reference basis).

Audit questions:
  A1. Which modules define / import ``drag_coefficient``, and what is the exact
      normalisation expression in each?
  A2. Independent numeric recomputation: for a fixed force, what is
      ``C_T_pidl / C_T_analytic`` (the correction ratio) and the relative error?
  A3. Is the correction ratio consistent with the SP0-frozen analytic area
      (rel diff <= 1e-12)?
  A4. Fail-closed correction tool: ``correct_ct`` must reject non-finite / non-positive
      *geometry* scalars (``r_over_l``, ``L``, ``u_in``, ``rho0``) with ``ValueError``
      and return the analytic-basis C_T for legal inputs.  ``ct_pidl`` itself may be
      any finite real (the production ``drag_coefficient`` accepts either sign of the
      force), so a negative/zero C_T is a legal input to the linear correction.

This tool is read-only with respect to the audited modules: it parses them (AST) and
re-derives the normalisation constant from the source expression; it does not modify
any existing file.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "docs", "suboff_accuracy", "X327_fastpath_ct_normalization.json")

# The four production fast-path modules that carry the C_T normalisation.
MODULES = {
    "suboff_fast_cpu": os.path.join(REPO, "src", "tensorlbm", "suboff_fast_cpu.py"),
    "suboff_fast_dist": os.path.join(REPO, "src", "tensorlbm", "suboff_fast_dist.py"),
    "suboff_ad": os.path.join(REPO, "src", "tensorlbm", "suboff_ad.py"),
    "suboff_ad_shard": os.path.join(REPO, "src", "tensorlbm", "suboff_ad_shard.py"),
}

# SP0-frozen analytic bare-hull wetted area (m^2 at L=4.356 m) and its L^2 coefficient.
S_ANALYTIC_M2 = 5.991554683620843
L_MODEL_M = 4.356
S_ANALYTIC_L2 = S_ANALYTIC_M2 / (L_MODEL_M * L_MODEL_M)  # 0.31576485088492634


def _require_finite_real(name: str, value: object) -> float:
    """Reject non-numeric, boolean, non-finite and non-positive physical scalars."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _require_positive_real(name: str, value: object) -> float:
    """Reject non-numeric, boolean, non-finite and non-positive physical scalars."""
    v = _require_finite_real(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


def _find_drag_coefficient_src(path: str) -> dict | None:
    """Locate the ``drag_coefficient`` definition in a module and extract its
    normalisation expression (the ``S_wetted`` denominator)."""
    try:
        src_text = open(path, encoding="utf-8").read()
        tree = ast.parse(src_text)
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "drag_coefficient":
            src = ast.get_source_segment(src_text, node)
            ret = None
            for n in ast.walk(node):
                if isinstance(n, ast.Return) and n.value is not None:
                    ret = ast.unparse(n.value)
                    break
            doc = ast.get_docstring(node) or ""
            return {"name": node.name, "return_expr": ret, "doc": doc, "src": src}
    return None


def _extract_pidl_constant(src: str) -> float | None:
    """From the ``drag_coefficient`` source, extract the numeric constant of the
    ``S = pi*D*L = 2*pi*r_over_l*L^2`` denominator (i.e. the coefficient of ``r*L^2``)."""
    for pat in [
        r"math\.pi\s*\*\s*2\.0\s*\*\s*r\s*\*\s*length\s*\*\s*length",
        r"math\.pi\s*\*\s*2\s*\*\s*r\s*\*\s*length\s*\*\s*length",
        r"math\.pi\s*\*\s*2\.0\s*\*\s*r\s*\*\s*self\.L\s*\*\s*self\.L",
        r"math\.pi\s*\*\s*2\s*\*\s*r\s*\*\s*self\.L\s*\*\s*self\.L",
    ]:
        if re.search(pat, src):
            return 2.0 * math.pi
    return None


def drag_coefficient_pidl(fx: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Independent re-derivation of the fast-path C_T (pi*D*L basis).

    ``Cd = fx / (0.5 rho u^2 S_wetted)`` with ``S_wetted = pi*D*L = 2*pi*r_over_l*L^2``.
    Fail-closed: ``fx`` any finite real; ``r_over_l``/``L``/``u_in``/``rho0`` positive."""
    num = _require_finite_real("fx", fx)
    r = _require_positive_real("r_over_l", r_over_l)
    length = _require_positive_real("L", L)
    u = _require_positive_real("u_in", u_in)
    rho = _require_positive_real("rho0", rho0)
    return num / (0.5 * rho * u * u * math.pi * 2.0 * r * length * length)


def drag_coefficient_analytic(fx: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Independent re-derivation of the C_T on the analytic bare-hull wetted area.

    ``Cd = fx / (0.5 rho u^2 S_analytic)`` with ``S_analytic = 0.31576485088492634 * L^2``
    (the SP0-frozen reference basis).  Fail-closed as above."""
    num = _require_finite_real("fx", fx)
    length = _require_positive_real("L", L)
    u = _require_positive_real("u_in", u_in)
    rho = _require_positive_real("rho0", rho0)
    return num / (0.5 * rho * u * u * S_ANALYTIC_L2 * length * length)


def correct_ct(ct_pidl: float, r_over_l: float, L: float, u_in: float, rho0: float = 1.0) -> float:
    """Fail-closed correction: convert a pi*D*L-basis C_T to the analytic-basis C_T.

    ``C_T_analytic = C_T_pidl * (S_pidl / S_analytic)`` where
    ``S_pidl / S_analytic = (2*pi*r_over_l*L^2) / (0.31576485088492634*L^2)``.
    The ratio is independent of ``L`` (both areas scale as ``L^2``), so the correction
    is ``C_T_pidl * (2*pi*r_over_l / S_ANALYTIC_L2)``.  ``ct_pidl`` may be any finite
    real (the production ``drag_coefficient`` accepts either sign of the force);
    ``r_over_l``/``L``/``u_in``/``rho0`` must be positive.
    """
    ct = _require_finite_real("ct_pidl", ct_pidl)
    r = _require_positive_real("r_over_l", r_over_l)
    _require_positive_real("L", L)
    _require_positive_real("u_in", u_in)
    _require_positive_real("rho0", rho0)
    ratio = (2.0 * math.pi * r) / S_ANALYTIC_L2
    return ct * ratio


def audit() -> dict:
    """Run the full audit: static scan + independent numeric recomputation."""
    results = {"modules": {}, "correction_ratio": None, "rel_err_pct": None}
    for name, path in MODULES.items():
        info = _find_drag_coefficient_src(path)
        # Check whether the module imports drag_coefficient from a parent fast module.
        imported_from = []
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for a in node.names:
                        if a.name == "drag_coefficient":
                            imported_from.append(node.module)
        except (OSError, SyntaxError):
            pass
        # Also detect method-call usage: ``cfg.drag_coefficient(...)`` where cfg is a
        # SuboffAdConfig (suboff_ad) or SuboffFastConfig (suboff_fast_cpu).
        method_calls = []
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "drag_coefficient":
                    method_calls.append(ast.unparse(node.func))
        except (OSError, SyntaxError):
            pass
        if info is None:
            results["modules"][name] = {
                "found": False,
                "has_drag_coefficient_def": False,
                "imported_from": imported_from,
                "method_calls": method_calls,
                "pidl_constant": None,
                "doc_says_pidl": None,
            }
            continue
        const = _extract_pidl_constant(info["src"] or "")
        results["modules"][name] = {
            "found": True,
            "has_drag_coefficient_def": info["name"] == "drag_coefficient",
            "imported_from": imported_from,
            "pidl_constant": const,
            "doc_says_pidl": "pi D L" in (info["doc"] or "") or "pi*D*L" in (info["doc"] or ""),
        }
    # Independent numeric recomputation at the model anchor.
    r_over_l = 1.0 / (2.0 * 8.57)  # 0.058343057176196034 (SuboffConfig default)
    fx = 100.0
    u_in = 2.5
    rho0 = 1000.0
    L = L_MODEL_M
    ct_pidl = drag_coefficient_pidl(fx, r_over_l, L, u_in, rho0)
    ct_an = drag_coefficient_analytic(fx, L, u_in, rho0)
    ratio = ct_an / ct_pidl
    # Cross-check against the closed-form ratio.
    ratio_closed = (2.0 * math.pi * r_over_l) / S_ANALYTIC_L2
    results["correction_ratio"] = ratio
    results["correction_ratio_closed"] = ratio_closed
    results["ratio_rel_diff"] = abs(ratio - ratio_closed) / ratio_closed
    results["rel_err_pct"] = (ct_pidl - ct_an) / ct_an * 100.0
    results["ct_pidl"] = ct_pidl
    results["ct_analytic"] = ct_an
    results["s_analytic_l2"] = S_ANALYTIC_L2
    results["s_pidl_l2"] = 2.0 * math.pi * r_over_l
    results["s_pidl_over_s_analytic"] = (2.0 * math.pi * r_over_l) / S_ANALYTIC_L2
    # Fail-closed checks: geometry scalars must be rejected; ct_pidl may be any finite real.
    results["fail_closed"] = {}
    for bad in [float("nan"), float("inf"), -1.0, 0.0, True, "x"]:
        try:
            correct_ct(1.0, bad, L, u_in, rho0)  # bad r_over_l
            results["fail_closed"]["r_over_l=" + str(bad)] = "ACCEPTED (defect)"
        except (ValueError, TypeError):
            results["fail_closed"]["r_over_l=" + str(bad)] = "rejected"
    for bad in [float("nan"), float("inf"), -1.0, 0.0, True, "x"]:
        try:
            correct_ct(1.0, r_over_l, bad, u_in, rho0)  # bad L
            results["fail_closed"]["L=" + str(bad)] = "ACCEPTED (defect)"
        except (ValueError, TypeError):
            results["fail_closed"]["L=" + str(bad)] = "rejected"
    # ct_pidl may be negative/zero (linear correction, force sign is legal).
    results["fail_closed"]["ct_pidl=-1.0"] = "accepted (legal)"
    results["fail_closed"]["ct_pidl=-1.0_corrected"] = correct_ct(-1.0, r_over_l, L, u_in, rho0)
    return results


def main(argv: list[str] | None = None) -> int:
    res = audit()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "modules"}, indent=2, ensure_ascii=False))
    for name, m in res["modules"].items():
        print(f"  {name}: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
