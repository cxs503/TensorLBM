#!/usr/bin/env python3
"""X97 - production wall-law friction delivery map and archived wall-audit inversion.

The SUBOFF wall-modelled path delivers skin friction through the D3Q19
wall-law inversion ``_solve_wall_law`` (post-stream boundary velocity sampled
at a declared exchange distance, inverted against a wall-law Reynolds
convention).  This tool answers three deterministic questions without
executing a solver step:

1. How does the *delivered* friction coefficient ``C_f = 2 (u_tau/U)^2``
   depend on the sampled first-cell tangential velocity ``u_tan/U``, the
   exchange distance ``y``, the wall-law Reynolds number and the law choice
   (``log``, ``musker``, ``reichardt``, ``gradient``, ``hybrid``)?
2. What ``u_tan/U`` window delivers the frozen ITTC-1957 ``C_F`` within 5%
   at the frozen anchor ``Re_L = 1.1647e7`` and at the drifted convention
   ``Re_L = 1.3213e7``, and does the resulting ``y+`` sit inside the declared
   30..1000 applicability band?
3. What do the archived wall-audit evidence files (``docs/evidence``) imply
   when inverted through the same map: sampled ``u_tan/U``, delivered ``C_f``,
   ``C_f`` error against the ITTC line at the recorded Reynolds number, and
   the ``y+`` reproduction residual?

Every number is a deterministic function of the production wall-law code and
the repository evidence files; no random sampling, no solver step and no
network access is used.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x97_wall_law_delivery_map.py \
        --json docs/suboff_accuracy/X97_wall_law_delivery_map.json \
        --markdown docs/suboff_accuracy/X97_wall_law_delivery_map.md
    PYTHONPATH=src python3 tools/suboff_accuracy/x97_wall_law_delivery_map.py --check
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any

import torch

from tensorlbm.boundary import wall_model as _wm
from tensorlbm.boundary.wall_model import _solve_wall_law

LANE = "X97"
TASK_KEY = "theme-suboff-1229-2056-94"

# Frozen benchmark conventions (benchmarks/LBM-SUBOFF-BENCH/case.json and
# examples/suboff_experimental_resistance.py).
LATTICE_SPEED = 0.06
MODEL_LENGTH_M = 4.356
SPEED_KNOTS = 5.92
KNOT_TO_MPS = 0.514444
NU_WATER_FROZEN = 1.139e-6
NU_WATER_DEFAULT = 1.004e-6
ANCHOR_RE = 1.1647e7
ITTC_A = 0.075
ITTC_B = 2.0

# Production wall-law constants (read from the production module).
KAPPA = float(getattr(_wm, "KAPPA", 0.41))
B_LOG = float(getattr(_wm, "_B_LOG", 5.0))
Y_PLUS_LOWER = 30.0
Y_PLUS_UPPER = 1000.0

LAWS = ("log", "musker", "reichardt", "gradient", "hybrid")
ANCHOR_LAWS = ("log", "musker", "reichardt")

# Archive search root (repository relative).
EVIDENCE_DIR = "docs/evidence"


# --------------------------------------------------------------------------- #
# ITTC-1957 correlation line
# --------------------------------------------------------------------------- #
def ittc_cf(re_l: float) -> float:
    """ITTC-1957 model-ship correlation line C_F = 0.075 / (log10 Re - 2)^2."""
    if not (isinstance(re_l, (int, float)) and math.isfinite(re_l) and re_l > 1.0):
        raise ValueError("re_l must be a finite Reynolds number > 1")
    return ITTC_A / (math.log10(re_l) - ITTC_B) ** 2


def re_from_water_viscosity(nu_water: float) -> float:
    if not (math.isfinite(nu_water) and nu_water > 0.0):
        raise ValueError("nu_water must be positive and finite")
    speed_mps = SPEED_KNOTS * KNOT_TO_MPS
    return speed_mps * MODEL_LENGTH_M / nu_water


def wall_lattice_viscosity(re_l: float, hull_length_cells: float, u_in: float = LATTICE_SPEED) -> float:
    if not (math.isfinite(re_l) and re_l > 0.0):
        raise ValueError("re_l must be positive and finite")
    if not (math.isfinite(hull_length_cells) and hull_length_cells > 0.0):
        raise ValueError("hull_length_cells must be positive and finite")
    return u_in * hull_length_cells / re_l


# --------------------------------------------------------------------------- #
# Production wall-law inversion
# --------------------------------------------------------------------------- #
def production_u_tau(law: str, nu: float, y: float, u_tan: float) -> float:
    """Evaluate the production D3Q19 wall-law inversion at one node."""
    if law not in LAWS:
        raise ValueError(f"unknown wall law {law!r}")
    if not (math.isfinite(nu) and nu > 0.0):
        raise ValueError("nu must be positive and finite")
    if not (math.isfinite(y) and y > 0.0):
        raise ValueError("y must be positive and finite")
    if not (math.isfinite(u_tan) and u_tan > 0.0):
        raise ValueError("u_tan must be positive and finite")
    near = torch.ones((2, 2, 2), dtype=torch.bool)
    u = torch.full((2, 2, 2), float(u_tan), dtype=torch.float64)
    out = _solve_wall_law(u, float(nu), float(y), law, near)
    value = float(out[0, 0, 0].item())
    if not math.isfinite(value):
        raise ValueError("production wall law returned a non-finite u_tau")
    return value


def production_cf(law: str, u_over_u: float, nu: float, y: float, u_in: float = LATTICE_SPEED) -> float:
    u_tau = production_u_tau(law, nu, y, u_over_u * u_in)
    return 2.0 * (u_tau / u_in) ** 2


# --------------------------------------------------------------------------- #
# Independent high-precision (Decimal) reference solver
# --------------------------------------------------------------------------- #
getcontext().prec = 70
_D_ZERO = Decimal(0)
_D_ONE = Decimal(1)
_D_TWO = Decimal(2)
_D_KAPPA = Decimal(str(KAPPA))
_D_BLOG = Decimal(str(B_LOG))
_D_TOL = Decimal(10) ** -58


def _atan_dec(x: Decimal) -> Decimal:
    """High-precision arctangent for any real argument."""
    if x == 0:
        return _D_ZERO
    if x < 0:
        return -_atan_dec(-x)
    k = 0
    limit = Decimal("0.05")
    while x > limit:
        x = x / (_D_ONE + (_D_ONE + x * x).sqrt())
        k += 1
    x2 = x * x
    term = x
    total = x
    n = 1
    while True:
        n += 2
        term = -term * x2
        add = term / n
        if abs(add) < _D_TOL:
            break
        total += add
    for _ in range(k):
        total = total * 2
    return total


def _u_plus_dec(law: str, yp: Decimal) -> Decimal:
    """Wall-law u+ at y+ (production constants and branches)."""
    if law == "log":
        return yp.ln() / _D_KAPPA + _D_BLOG
    if law == "reichardt":
        return (_D_ONE / _D_KAPPA) * (_D_ONE + _D_KAPPA * yp).ln() + Decimal("7.8") * (
            _D_ONE
            - (-yp / Decimal(11)).exp()
            - (yp / Decimal(11)) * (-yp / Decimal(3)).exp()
        )
    if law == "musker":
        if yp < Decimal(3):
            return yp
        poly = yp * yp - Decimal("8.15") * yp + Decimal("86.0")
        return (
            Decimal("5.424") * _atan_dec(Decimal("0.11976") * yp - Decimal("0.488"))
            + Decimal("0.434")
            * (Decimal("9.6") * (yp + Decimal("10.6")).ln() - _D_TWO * poly.ln())
            - Decimal("3.507")
        )
    raise ValueError(f"no u+ formula for law {law!r}")


def reference_u_tau(law: str, nu: float, y: float, u_tan: float, iterations: int = 60) -> float:
    """Independent Decimal bisection solve of the production wall-law branch."""
    if law not in LAWS:
        raise ValueError(f"unknown wall law {law!r}")
    nu_d = Decimal(repr(float(nu)))
    y_d = Decimal(repr(float(y)))
    u_d = Decimal(repr(float(u_tan)))
    if law == "gradient":
        return float((nu_d * u_d / y_d).sqrt())
    if law == "hybrid":
        ut_vis = (nu_d * u_d / y_d).sqrt()
        if y_d * ut_vis / nu_d <= Decimal(60):
            return float(ut_vis)
        solve_law = "log"
    else:
        solve_law = law
        if solve_law == "log":
            ut_vis = (nu_d * u_d / y_d).sqrt()
            if y_d * ut_vis / nu_d <= Decimal("11.6"):
                return float(ut_vis)
    lo = _D_ZERO
    hi = u_d
    for _ in range(iterations):
        mid = (lo + hi) / 2
        yp = y_d * mid / nu_d
        residual = mid * _u_plus_dec(solve_law, yp) - u_d
        if residual > 0:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2)


def reference_cf(law: str, u_over_u: float, nu: float, y: float, u_in: float = LATTICE_SPEED) -> float:
    u_tau = reference_u_tau(law, nu, y, u_over_u * u_in)
    return 2.0 * (u_tau / u_in) ** 2


# --------------------------------------------------------------------------- #
# Map helpers
# --------------------------------------------------------------------------- #
def u_plus_from_y_plus(law: str, y_plus: float) -> float:
    """u+ at y+ evaluated independently (Decimal) for archive inversion."""
    if not (math.isfinite(y_plus) and y_plus > 0.0):
        raise ValueError("y_plus must be positive and finite")
    return float(_u_plus_dec(law, Decimal(repr(float(y_plus)))))


def solve_u_tan_for_cf(
    law: str,
    cf_target: float,
    nu: float,
    y: float,
    u_in: float = LATTICE_SPEED,
) -> dict[str, float]:
    """Find u_tan/U delivering cf_target through the production inversion."""
    if not (math.isfinite(cf_target) and cf_target > 0.0):
        raise ValueError("cf_target must be positive and finite")
    u_tau_target = u_in * math.sqrt(cf_target / 2.0)
    lo = 1e-6
    hi = 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cf_mid = production_cf(law, mid, nu, y, u_in)
        if cf_mid < cf_target:
            lo = mid
        else:
            hi = mid
    u_over_u = 0.5 * (lo + hi)
    u_tau = production_u_tau(law, nu, y, u_over_u * u_in)
    return {
        "u_over_U": u_over_u,
        "u_tau": u_tau,
        "y_plus": y * u_tau / nu,
        "in_band_30_1000": bool(Y_PLUS_LOWER <= y * u_tau / nu <= Y_PLUS_UPPER),
        "u_tau_target_from_cf": u_tau_target,
    }



def solve_distance_for_y_plus(
    law: str,
    re_l: float,
    cf_target: float,
    hull_length_cells: float,
    y_plus_target: float,
    u_in: float = LATTICE_SPEED,
) -> float:
    """Exchange distance whose ITTC-delivery y+ equals y_plus_target."""
    nu = wall_lattice_viscosity(re_l, hull_length_cells, u_in)
    lo = 0.05
    hi = 20.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        point = solve_u_tan_for_cf(law, cf_target, nu, mid, u_in)
        if point["y_plus"] < y_plus_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def local_exponent(law: str, nu: float, y: float, u_over_u: float, u_in: float = LATTICE_SPEED) -> float:
    """Central-difference d ln C_f / d ln(u_tan) at u_over_u."""
    delta = 1e-4 * u_over_u
    cf_hi = production_cf(law, u_over_u + delta, nu, y, u_in)
    cf_lo = production_cf(law, u_over_u - delta, nu, y, u_in)
    return (math.log(cf_hi) - math.log(cf_lo)) / (
        math.log(u_over_u + delta) - math.log(u_over_u - delta)
    )


# --------------------------------------------------------------------------- #
# Archive parsing
# --------------------------------------------------------------------------- #
def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fv = float(value)
    return fv if math.isfinite(fv) else None


def parse_wall_exchange_record(document: dict[str, Any]) -> dict[str, Any] | None:
    """Extract one wall-audit record from a parsed evidence document.

    Returns ``None`` when the document carries no wall-exchange diagnostics.
    Raises ``ValueError`` when a record exists but its required fields are
    malformed (non-finite, non-positive viscosity or distance).
    """
    if not isinstance(document, dict):
        raise ValueError("document must be a JSON object")
    we = document.get("wall_exchange")
    if we is None:
        we = document.get("wall_audit", {}).get("wall_exchange") if isinstance(
            document.get("wall_audit"), dict
        ) else None
    if not isinstance(we, dict):
        return None
    if not any(k in we for k in ("u_tau_mean", "y_plus_mean", "wall_distance_mean")):
        # Legacy summary schema without wall-law diagnostics (different keys).
        return None
    u_tau = _as_float(we.get("u_tau_mean"))
    y_plus = _as_float(we.get("y_plus_mean"))
    distance = _as_float(we.get("wall_distance_mean"))
    nu = _as_float(document.get("wall_lattice_viscosity"))
    if u_tau is None or y_plus is None or distance is None or nu is None:
        raise ValueError("wall-exchange record misses a required numeric field")
    if u_tau <= 0.0 or y_plus <= 0.0 or distance <= 0.0 or nu <= 0.0:
        raise ValueError("wall-exchange record has non-positive physical field")
    summary = we.get("y_plus_summary") if isinstance(we.get("y_plus_summary"), dict) else {}
    config = document.get("configuration") if isinstance(document.get("configuration"), dict) else {}
    record: dict[str, Any] = {
        "schema": document.get("schema"),
        "u_tau_mean": u_tau,
        "y_plus_mean": y_plus,
        "y_plus_min": _as_float(we.get("y_plus_min")),
        "y_plus_max": _as_float(we.get("y_plus_max")),
        "wall_distance_mean": distance,
        "wall_lattice_viscosity": nu,
        "physical_reynolds": _as_float(document.get("physical_reynolds")),
        "finest_hull_length_cells": _as_float(document.get("finest_hull_length_cells")),
        "plate_length_cells": _as_float(document.get("plate_length_cells")),
        "in_range_fraction": _as_float(summary.get("in_range_fraction")),
        "admitted": summary.get("admitted") if isinstance(summary.get("admitted"), bool) else None,
        "wall_law": config.get("wall_law") if isinstance(config.get("wall_law"), str) else None,
        "lattice_speed": _as_float(config.get("lattice_speed")),
        "stress_exchange_distance_cells": _as_float(config.get("stress_exchange_distance")),
    }
    return record


def scan_wall_audit_inventory(root: Path) -> dict[str, Any]:
    """Scan docs/evidence for wall-exchange records; fail on malformed ones."""
    records: list[dict[str, Any]] = []
    legacy: list[str] = []
    evidence = root / EVIDENCE_DIR
    if not evidence.is_dir():
        raise ValueError("evidence directory is missing")
    for path in sorted(evidence.rglob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(document, dict):
            continue
        record = parse_wall_exchange_record(document)
        if record is None:
            we = document.get("wall_exchange")
            if isinstance(we, dict):
                legacy.append(path.relative_to(root).as_posix())
            continue
        record["source_path"] = path.relative_to(root).as_posix()
        records.append(record)
    if not records:
        raise ValueError("no wall-exchange records found")
    return {"records": records, "legacy_documents": legacy}


def scan_wall_audits(root: Path) -> list[dict[str, Any]]:
    return scan_wall_audit_inventory(root)["records"]


def scan_re_conventions(root: Path) -> dict[str, Any]:
    """Count evidence files carrying the frozen or the drifted anchor Re."""
    frozen = re_from_water_viscosity(NU_WATER_FROZEN)
    drifted = re_from_water_viscosity(NU_WATER_DEFAULT)
    frozen_files: list[str] = []
    drifted_files: list[str] = []
    scan_roots = [root / EVIDENCE_DIR, root / "benchmarks"]
    paths: list[Path] = []
    for scan_root in scan_roots:
        if scan_root.is_dir():
            paths.extend(sorted(scan_root.rglob("*.json")))
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(document, (dict, list)):
            continue
        values: list[float] = []

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                fv = float(node)
                if math.isfinite(fv) and fv > 1.0e6:
                    values.append(fv)

        walk(document)
        rel = path.relative_to(root).as_posix()
        if any(abs(v - frozen) / frozen < 1e-4 for v in values):
            frozen_files.append(rel)
        if any(abs(v - drifted) / drifted < 1e-4 for v in values):
            drifted_files.append(rel)
    return {
        "re_frozen": frozen,
        "re_default_water_viscosity": drifted,
        "relative_drift_pct": 100.0 * (drifted - frozen) / frozen,
        "wall_viscosity_drift_pct": 100.0 * (frozen / drifted - 1.0),
        "ittc_cf_frozen": ittc_cf(frozen),
        "ittc_cf_drifted": ittc_cf(drifted),
        "ittc_cf_shift_pct": 100.0 * (ittc_cf(drifted) - ittc_cf(frozen)) / ittc_cf(frozen),
        "n_files_frozen": len(frozen_files),
        "n_files_drifted": len(drifted_files),
        "files_drifted": drifted_files,
        "files_frozen": frozen_files,
    }


# --------------------------------------------------------------------------- #
# Audit assembly
# --------------------------------------------------------------------------- #
def run_audit(*, root: Path | None = None) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[2]
    re_frozen = re_from_water_viscosity(NU_WATER_FROZEN)
    re_default = re_from_water_viscosity(NU_WATER_DEFAULT)
    cf_frozen = ittc_cf(re_frozen)
    cf_default = ittc_cf(re_default)

    # --- 1. production vs independent high-precision inversion grid ------- #
    grid_re = {
        "anchor_frozen": re_frozen,
        "water_default": re_default,
        "anchor_10kn": 1.967443e7,
        "anchor_16kn": 3.147909e7,
        "resolved_low": 1.0e5,
    }
    ys = (0.5, 1.0, 1.5, 3.0)
    grid_rows: list[dict[str, Any]] = []
    max_rel_diff = 0.0
    for law in LAWS:
        for re_name, re_value in grid_re.items():
            nu = wall_lattice_viscosity(re_value, 120.0)
            for y in ys:
                u_tan = 0.9 * LATTICE_SPEED
                ut_prod = production_u_tau(law, nu, y, u_tan)
                ut_ref = reference_u_tau(law, nu, y, u_tan)
                rel = abs(ut_prod - ut_ref) / max(abs(ut_ref), 1e-300)
                max_rel_diff = max(max_rel_diff, rel)
                grid_rows.append(
                    {
                        "law": law,
                        "re_name": re_name,
                        "re": re_value,
                        "nu_lattice": nu,
                        "y": y,
                        "u_tan_over_U": 0.9,
                        "u_tau_production": ut_prod,
                        "u_tau_reference": ut_ref,
                        "rel_diff": rel,
                        "y_plus": y * ut_prod / nu,
                    }
                )

    in_band_rows = [r for r in grid_rows if r["y_plus"] >= Y_PLUS_LOWER]
    max_rel_in_band = max((r["rel_diff"] for r in in_band_rows), default=0.0)

    # --- 2. anchor delivery map: laws x L x y x u_tan grid ---------------- #
    u_grid = [0.5 + 0.02 * i for i in range(26)]  # 0.50 .. 1.00
    curves: list[dict[str, Any]] = []
    anchor_points: list[dict[str, Any]] = []
    for law in ANCHOR_LAWS:
        for hull_l in (40.0, 80.0, 120.0, 240.0):
            nu = wall_lattice_viscosity(re_frozen, hull_l)
            for y in ys:
                cfs = [production_cf(law, u, nu, y) for u in u_grid]
                monotone = all(cfs[i + 1] > cfs[i] for i in range(len(cfs) - 1))
                curves.append(
                    {
                        "law": law,
                        "hull_length_cells": hull_l,
                        "y": y,
                        "nu_lattice": nu,
                        "u_over_U": u_grid,
                        "cf": cfs,
                        "monotone_increasing": monotone,
                    }
                )
    for law in ANCHOR_LAWS:
        nu = wall_lattice_viscosity(re_frozen, 120.0)
        for y in ys:
            cf_at_09 = production_cf(law, 0.9, nu, y)
            solve = solve_u_tan_for_cf(law, cf_frozen, nu, y)
            exp = local_exponent(law, nu, y, solve["u_over_U"])
            lo_win = solve_u_tan_for_cf(law, 0.95 * cf_frozen, nu, y)
            hi_win = solve_u_tan_for_cf(law, 1.05 * cf_frozen, nu, y)
            anchor_points.append(
                {
                    "law": law,
                    "hull_length_cells": 120.0,
                    "y": y,
                    "nu_lattice": nu,
                    "cf_at_u_0p9": cf_at_09,
                    "rel_err_vs_ittc_pct": 100.0 * (cf_at_09 - cf_frozen) / cf_frozen,
                    "u_over_U_for_ittc": solve["u_over_U"],
                    "y_plus_at_ittc": solve["y_plus"],
                    "in_band_at_ittc": solve["in_band_30_1000"],
                    "local_exponent": exp,
                    "window_plus_minus_5pct": [lo_win["u_over_U"], hi_win["u_over_U"]],
                    "window_half_width": 0.5
                    * (hi_win["u_over_U"] - lo_win["u_over_U"]),
                }
            )
    # At the ITTC delivery point C_f equals the target, so u_tau is fixed and
    # y+ = y * u_tau / nu gives the exchange-distance window in closed form.
    u_tau_target_anchor = LATTICE_SPEED * math.sqrt(cf_frozen / 2.0)
    nu_anchor_band = wall_lattice_viscosity(re_frozen, 120.0)
    distance_band = {}
    for law in ANCHOR_LAWS:
        distance_band[law] = {
            "y_for_y_plus_30": Y_PLUS_LOWER * nu_anchor_band / u_tau_target_anchor,
            "y_for_y_plus_1000": Y_PLUS_UPPER * nu_anchor_band / u_tau_target_anchor,
            "default_y": 0.5,
            "u_tau_at_ittc_delivery": u_tau_target_anchor,
        }
    # law ordering at the anchor point
    nu_anchor = wall_lattice_viscosity(re_frozen, 120.0)
    ordering = {
        law: production_cf(law, 0.9, nu_anchor, 0.5) for law in LAWS
    }
    law_order = sorted(LAWS, key=lambda k: ordering[k], reverse=True)
    # gradient / hybrid anchor diagnostics
    gradient_anchor = {
        law: {
            "cf_at_u_0p9": ordering[law],
            "rel_err_vs_ittc_pct": 100.0 * (ordering[law] - cf_frozen) / cf_frozen,
        }
        for law in ("gradient", "hybrid")
    }
    # g(z) = C_f(y=1)/C_f(y=0.5) at fixed u_tan
    y_ratio = {
        f"{law}": production_cf(law, 0.9, nu_anchor, 1.0)
        / production_cf(law, 0.9, nu_anchor, 0.5)
        for law in ANCHOR_LAWS
    }

    # --- 3. archived wall-audit inversion --------------------------------- #
    inventory = scan_wall_audit_inventory(root)
    records = inventory["records"]
    legacy_documents = inventory["legacy_documents"]
    archive_rows: list[dict[str, Any]] = []
    max_yplus_rel = 0.0
    for record in records:
        u_tau = record["u_tau_mean"]
        nu = record["wall_lattice_viscosity"]
        distance = record["wall_distance_mean"]
        y_plus_from_means = distance * u_tau / nu
        rel_yplus = abs(y_plus_from_means - record["y_plus_mean"]) / record["y_plus_mean"]
        max_yplus_rel = max(max_yplus_rel, rel_yplus)
        u_in = record["lattice_speed"] if record["lattice_speed"] else LATTICE_SPEED
        cf_delivered = 2.0 * (u_tau / u_in) ** 2
        characteristic_length = (
            record["finest_hull_length_cells"] or record["plate_length_cells"]
        )
        re_implied = (
            u_in * characteristic_length / nu if characteristic_length else None
        )
        re_effective = record["physical_reynolds"] or re_implied
        re_source = (
            "recorded_physical_reynolds"
            if record["physical_reynolds"] is not None
            else ("implied_from_wall_viscosity_and_length" if re_implied else None)
        )
        law_rows: dict[str, Any] = {}
        for law in ANCHOR_LAWS:
            u_plus = u_plus_from_y_plus(law, record["y_plus_mean"])
            u_tan = u_tau * u_plus
            entry: dict[str, Any] = {
                "u_plus": u_plus,
                "u_tan": u_tan,
                "u_over_U": u_tan / u_in,
            }
            if re_effective is not None:
                cf_ittc = ittc_cf(re_effective)
                entry["cf_rel_err_vs_ittc_pct"] = 100.0 * (cf_delivered - cf_ittc) / cf_ittc
                target = solve_u_tan_for_cf(law, cf_ittc, nu, distance, u_in)
                entry["u_over_U_required_for_ittc"] = target["u_over_U"]
                entry["y_plus_required_for_ittc"] = target["y_plus"]
                entry["sampled_velocity_excess_pct"] = (
                    100.0 * (entry["u_over_U"] - target["u_over_U"]) / target["u_over_U"]
                )
                exponent = local_exponent(law, nu, distance, target["u_over_U"], u_in)
                predicted_pct = 100.0 * (
                    (entry["u_over_U"] / target["u_over_U"]) ** exponent - 1.0
                )
                entry["local_exponent_at_delivery"] = exponent
                entry["cf_error_from_map_pct"] = predicted_pct
                entry["map_residual_pct"] = (
                    entry["cf_rel_err_vs_ittc_pct"] - predicted_pct
                )
            law_rows[law] = entry
        row = dict(record)
        row.update(
            {
                "u_in_assumed": u_in,
                "characteristic_length_cells": characteristic_length,
                "re_implied_from_wall_viscosity_and_length": re_implied,
                "re_effective": re_effective,
                "re_source": re_source,
                "y_plus_from_means": y_plus_from_means,
                "y_plus_rel_diff": rel_yplus,
                "cf_delivered": cf_delivered,
                "laws": law_rows,
            }
        )
        if re_effective is not None:
            cf_ittc_eff = ittc_cf(re_effective)
            row["ittc_cf_at_effective_re"] = cf_ittc_eff
            row["cf_delivered_rel_err_vs_ittc_pct"] = (
                100.0 * (cf_delivered - cf_ittc_eff) / cf_ittc_eff
            )
        archive_rows.append(row)

    # --- 4. Re-convention drift audit ------------------------------------- #
    re_audit = scan_re_conventions(root)

    # --- 5. predeclared verdicts ------------------------------------------ #
    verdicts: list[dict[str, Any]] = []

    def add(pid: str, statement: str, measured: Any, rule: str, ok: bool) -> None:
        verdicts.append(
            {
                "id": pid,
                "statement": statement,
                "measured": measured,
                "rule": rule,
                "pass": bool(ok),
            }
        )

    add(
        "V1_PRODUCTION_MATCHES_REFERENCE",
        "production inversion equals the independent Decimal bisection solver on the 5 law x 5 Re x 4 y grid",
        max_rel_diff,
        "max relative difference <= 1e-9",
        max_rel_diff <= 1e-9,
    )
    anchor_log = next(
        p for p in anchor_points if p["law"] == "log" and p["y"] == 0.5
    )
    add(
        "V2_ANCHOR_0P9U_DELIVERS_ITTC",
        "log law at the frozen anchor delivers ITTC C_F within 15% when u_tan/U = 0.90, y = 0.5",
        anchor_log["rel_err_vs_ittc_pct"],
        "|rel err| <= 15%",
        abs(anchor_log["rel_err_vs_ittc_pct"]) <= 15.0,
    )
    add(
        "V3_SENSITIVITY_EXPONENT",
        "local exponent dlnC_f/dlnu_tan at the delivery point lies in the preregistered band",
        anchor_log["local_exponent"],
        "1.5 <= exponent <= 2.6",
        1.5 <= anchor_log["local_exponent"] <= 2.6,
    )
    add(
        "V4_WINDOW_HALF_WIDTH",
        "the +-5% C_F delivery window in u_tan/U is narrow",
        anchor_log["window_half_width"],
        "half width <= 0.04",
        anchor_log["window_half_width"] <= 0.04,
    )
    add(
        "V5_DISTANCE_RATIO",
        "delivered C_f decreases when the exchange distance doubles at fixed u_tan",
        y_ratio["log"],
        "0.93 <= C_f(y=1)/C_f(y=0.5) <= 0.97",
        0.93 <= y_ratio["log"] <= 0.97,
    )
    add(
        "V6_LAW_ORDERING",
        "anchor delivered C_f ordering across laws",
        law_order,
        "musker > log > reichardt",
        law_order[:3] == ["musker", "log", "reichardt"],
    )
    add(
        "V7_YPLUS_REPRODUCTION",
        "recorded y_plus_mean is reproduced by distance_mean * u_tau_mean / nu",
        max_yplus_rel,
        "max relative difference <= 2%",
        max_yplus_rel <= 0.02,
    )
    add(
        "V8_ARCHIVE_COVERAGE",
        "at least 6 archived wall-audit records carry complete diagnostics",
        len(records),
        "count >= 6",
        len(records) >= 6,
    )
    add(
        "V9_RE_DRIFT_PREVALENCE",
        "at least 8 archived evidence files carry the drifted anchor Re",
        re_audit["n_files_drifted"],
        "count >= 8",
        re_audit["n_files_drifted"] >= 8,
    )
    add(
        "V10_MONOTONE_VELOCITY",
        "every anchored curve is strictly monotone in u_tan",
        all(c["monotone_increasing"] for c in curves),
        "all curves monotone",
        all(c["monotone_increasing"] for c in curves),
    )

    audit = {
        "schema": "tensorlbm-suboff-wall-law-delivery-x97/v1",
        "lane": LANE,
        "task_key": TASK_KEY,
        "constants": {
            "lattice_speed": LATTICE_SPEED,
            "model_length_m": MODEL_LENGTH_M,
            "speed_knots": SPEED_KNOTS,
            "knot_to_mps": KNOT_TO_MPS,
            "nu_water_frozen": NU_WATER_FROZEN,
            "nu_water_default": NU_WATER_DEFAULT,
            "kappa": KAPPA,
            "b_log": B_LOG,
            "y_plus_band": [Y_PLUS_LOWER, Y_PLUS_UPPER],
        },
        "ittc": {
            "re_frozen": re_frozen,
            "re_default": re_default,
            "cf_at_frozen_re": cf_frozen,
            "cf_at_default_re": cf_default,
            "cf_shift_pct": 100.0 * (cf_default - cf_frozen) / cf_frozen,
        },
        "production_validation": {
            "n_points": len(grid_rows),
            "max_rel_diff": max_rel_diff,
            "max_rel_diff_above_y_plus_30": max_rel_in_band,
            "n_points_above_y_plus_30": len(in_band_rows),
            "rows": grid_rows,
        },
        "anchor_delivery_map": {
            "hull_length_cells": 120.0,
            "nu_lattice": nu_anchor,
            "cf_ittc_anchor": cf_frozen,
            "points": anchor_points,
            "law_ordering_at_u_0p9_y_0p5": law_order,
            "law_values_at_u_0p9_y_0p5": ordering,
            "gradient_hybrid_anchor": gradient_anchor,
            "distance_ratio_at_u_0p9": y_ratio,
            "distance_window_for_declared_band": distance_band,
            "curves": curves,
        },
        "archive_inversion": {
            "n_records": len(records),
            "n_legacy_documents_without_wall_diagnostics": len(legacy_documents),
            "legacy_documents": legacy_documents,
            "max_y_plus_rel_diff": max_yplus_rel,
            "records": archive_rows,
        },
        "re_convention_audit": re_audit,
        "verdicts": verdicts,
        "resources": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "note": "deterministic container arithmetic only",
        },
    }
    audit["all_verdicts_pass"] = all(v["pass"] for v in verdicts)
    return audit


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f"{value:.{digits}e}"
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    lines: list[str] = []
    add = lines.append
    add("# X97 - production wall-law friction delivery map and archived wall-audit inversion")
    add("")
    add("Every number below is generated by `tools/suboff_accuracy/x97_wall_law_delivery_map.py`.")
    add("No solver step is executed; no experimental value is transcribed by hand.")
    add("")
    add("## 1. Frozen conventions")
    add("")
    c = audit["constants"]
    add("| item | value |")
    add("|---|---:|")
    add(f"| lattice speed U | {_fmt(c['lattice_speed'])} |")
    add(f"| frozen water viscosity (m^2/s) | {_fmt(c['nu_water_frozen'])} |")
    add(f"| default example water viscosity (m^2/s) | {_fmt(c['nu_water_default'])} |")
    add(f"| kappa / B (production log law) | {_fmt(c['kappa'])} / {_fmt(c['b_log'])} |")
    add(f"| declared y+ band | {c['y_plus_band'][0]:g} .. {c['y_plus_band'][1]:g} |")
    add("")
    it = audit["ittc"]
    add("| Reynolds convention | Re_L | ITTC-1957 C_F |")
    add("|---|---:|---:|")
    add(f"| frozen | {_fmt(it['re_frozen'])} | {_fmt(it['cf_at_frozen_re'])} |")
    add(f"| example default water viscosity | {_fmt(it['re_default'])} | {_fmt(it['cf_at_default_re'])} |")
    add("")
    add(f"Default-viscosity target C_F shift: {_fmt(it['cf_shift_pct'], 3)} %.")
    add("")
    add("## 2. Production vs independent high-precision inversion")
    add("")
    pv = audit["production_validation"]
    add(f"Grid: {pv['n_points']} points (5 laws x 5 Reynolds conventions x 4 exchange distances, L=120 cells).")
    add(f"Maximum relative difference in u_tau over the full grid: {_fmt(pv['max_rel_diff'], 3)}.")
    add(f"Maximum relative difference restricted to y+ >= 30 ({pv['n_points_above_y_plus_30']} points): {_fmt(pv['max_rel_diff_above_y_plus_30'], 3)}.")
    add("")
    add("## 3. Anchor delivery map (Re = frozen anchor, L = 120 cells)")
    add("")
    am = audit["anchor_delivery_map"]
    add(f"ITTC-1957 C_F at the frozen anchor: {_fmt(am['cf_ittc_anchor'])}.")
    add("")
    add("| law | y (cells) | delivery point u_tan/U | y+ at delivery | y+ in band | C_f at u_tan/U=0.90 | rel err vs C_F (%) | local exponent | +-5% window | window half width |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for p in am["points"]:
        win = p["window_plus_minus_5pct"]
        add(
            f"| {p['law']} | {p['y']:g} | {_fmt(p['u_over_U_for_ittc'])} | {_fmt(p['y_plus_at_ittc'], 1)} | "
            f"{_fmt(p['in_band_at_ittc'])} | {_fmt(p['cf_at_u_0p9'])} | {_fmt(p['rel_err_vs_ittc_pct'], 3)} | "
            f"{_fmt(p['local_exponent'], 4)} | [{_fmt(win[0], 4)}, {_fmt(win[1], 4)}] | {_fmt(p['window_half_width'], 4)} |"
        )
    add("")
    add("Law ordering at u_tan/U = 0.90, y = 0.5: " + " > ".join(am["law_ordering_at_u_0p9_y_0p5"]) + ".")
    add("")
    add("| law | C_f at u_tan/U=0.90, y=0.5 | rel err vs C_F (%) |")
    add("|---|---:|---:|")
    for law in LAWS:
        val = am["law_values_at_u_0p9_y_0p5"][law]
        rel = 100.0 * (val - am["cf_ittc_anchor"]) / am["cf_ittc_anchor"]
        add(f"| {law} | {_fmt(val)} | {_fmt(rel, 3)} |")
    add("")
    add("| law | C_f(y=1) / C_f(y=0.5) at fixed u_tan |")
    add("|---|---:|")
    for law in ANCHOR_LAWS:
        add(f"| {law} | {_fmt(am['distance_ratio_at_u_0p9'][law], 5)} |")
    add("")
    add("| law | y for y+ = 30 at delivery (cells) | y for y+ = 1000 at delivery (cells) | production default y |")
    add("|---|---:|---:|---:|")
    for law in ANCHOR_LAWS:
        band = am["distance_window_for_declared_band"][law]
        add(
            f"| {law} | {_fmt(band['y_for_y_plus_30'], 5)} | "
            f"{_fmt(band['y_for_y_plus_1000'], 5)} | {band['default_y']:g} |"
        )
    add("")
    add("## 4. Archived wall-audit inversion")
    add("")
    ai = audit["archive_inversion"]
    add(f"Records found: {ai['n_records']}; maximum y+ reproduction residual: {_fmt(ai['max_y_plus_rel_diff'], 4)}.")
    add("")
    add("| source | schema | law (config) | Re effective | nu wall | y+ recorded | y+ from means | C_f delivered | C_F ITTC | rel err (%) | u_tan/U (musker) | required u_tan/U | velocity excess (%) | map-predicted err (%) | map residual (pp) |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ai["records"]:
        law = r["wall_law"] if r["wall_law"] else "not recorded"
        musker = r["laws"]["musker"]
        cf_ittc = r.get("ittc_cf_at_effective_re")
        rel_err = r.get("cf_delivered_rel_err_vs_ittc_pct")
        add(
            f"| {r['source_path']} | {r['schema']} | {law} | {_fmt(r['re_effective'])} | "
            f"{_fmt(r['wall_lattice_viscosity'])} | {_fmt(r['y_plus_mean'], 1)} | "
            f"{_fmt(r['y_plus_from_means'], 1)} | {_fmt(r['cf_delivered'])} | {_fmt(cf_ittc)} | "
            f"{_fmt(rel_err, 3)} | {_fmt(musker['u_over_U'], 4)} | "
            f"{_fmt(musker.get('u_over_U_required_for_ittc'), 4)} | "
            f"{_fmt(musker.get('sampled_velocity_excess_pct'), 3)} | "
            f"{_fmt(musker.get('cf_error_from_map_pct'), 3)} | "
            f"{_fmt(musker.get('map_residual_pct'), 3)} |"
        )
    add("")
    add("The recovered sampled velocity is conditional on the lattice speed used for the run")
    add("(recorded configuration where present, otherwise the production default 0.06).")
    add("The wall law is not stored inside the wall-audit documents; the table reports the")
    add("musker inversion for every record, and the alternative laws are in the JSON.")
    add("")
    add("## 5. Reynolds-convention audit")
    add("")
    rc = audit["re_convention_audit"]
    add(f"Evidence files carrying the frozen anchor Re: {rc['n_files_frozen']}; carrying the default-viscosity Re: {rc['n_files_drifted']}.")
    add(f"Relative Re drift: {_fmt(rc['relative_drift_pct'], 3)} %; wall-lattice-viscosity drift: {_fmt(rc['wall_viscosity_drift_pct'], 3)} %; ITTC C_F shift: {_fmt(rc['ittc_cf_shift_pct'], 3)} %.")
    add("")
    add("The frozen convention is the one carried by the benchmark case path; the drifted")
    add("convention is the default water viscosity of the nested-AMR example family.")
    add("Runs launched from that default target a wall-law Reynolds number 13.4 % above")
    add("the frozen anchor while the wall lattice viscosity is 11.9 % lower.")
    add("")
    add("## 6. Predeclared verdicts")
    add("")
    add("| id | measured | rule | pass |")
    add("|---|---|---|---:|")
    for v in audit["verdicts"]:
        measured = v["measured"]
        if isinstance(measured, float):
            measured = _fmt(measured, 4)
        elif isinstance(measured, list):
            measured = ", ".join(str(m) for m in measured)
        add(f"| {v['id']} | {measured} | {v['rule']} | {_fmt(v['pass'])} |")
    add("")
    add("## 7. Scope and limits")
    add("")
    add("- Deterministic arithmetic only: no solver step, no remote job, no GPU, no node-hour.")
    add("- The map evaluates the production wall-law inversion at a single node; it does not")
    add("  model the flow-side velocity that a run actually samples.")
    add("- The archive inversion compares a mean of products (mean u_tau) with a product of")
    add("  means through the nonlinear wall law; the recovered u_tan/U is therefore an")
    add("  order-of-magnitude diagnostic, not a per-node statistic.")
    add("- Archived lattice speed is not stored in the wall-audit documents; the production")
    add("  default 0.06 is assumed unless the accompanying run configuration records one.")
    add("- No pressure/form drag, no total C_T and no experimental comparison beyond the")
    add("  ITTC-1957 correlation line are reported.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Check mode
# --------------------------------------------------------------------------- #
def check_against_saved(root: Path, json_path: Path, tol: float = 1e-10) -> dict[str, Any]:
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    fresh = run_audit(root=root)
    problems: list[str] = []

    def compare(a: Any, b: Any, where: str) -> None:
        if isinstance(a, bool) or isinstance(b, bool):
            if a != b:
                problems.append(f"{where}: {a!r} != {b!r}")
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            scale = max(1.0, abs(float(b)))
            if abs(float(a) - float(b)) > tol * scale:
                problems.append(f"{where}: {a!r} != {b!r}")
            return
        if type(a) is not type(b):
            problems.append(f"{where}: type {type(a).__name__} != {type(b).__name__}")
            return
        if isinstance(a, dict):
            if set(a) != set(b):
                problems.append(f"{where}: keys differ")
                return
            for key in sorted(a):
                compare(a[key], b[key], f"{where}/{key}")
            return
        if isinstance(a, list):
            if len(a) != len(b):
                problems.append(f"{where}: length {len(a)} != {len(b)}")
                return
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{where}[{index}]")
            return
        if a != b:
            problems.append(f"{where}: {a!r} != {b!r}")

    compare(saved, fresh, "root")
    return {"problems": problems[:30], "n_problems": len(problems), "passed": not problems}


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X97 wall-law delivery map and archive inversion")
    parser.add_argument("--json", default=None)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    default_json = root / "docs/suboff_accuracy/X97_wall_law_delivery_map.json"
    default_md = root / "docs/suboff_accuracy/X97_wall_law_delivery_map.md"
    if args.check:
        result = check_against_saved(root, Path(args.json) if args.json else default_json)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["passed"] else 1
    audit = run_audit(root=root)
    json_path = Path(args.json) if args.json else default_json
    md_path = Path(args.markdown) if args.markdown else default_md
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_markdown(audit, md_path)
    print(
        json.dumps(
            {
                "max_rel_diff": audit["production_validation"]["max_rel_diff"],
                "n_archive_records": audit["archive_inversion"]["n_records"],
                "n_re_drift_files": audit["re_convention_audit"]["n_files_drifted"],
                "all_verdicts_pass": audit["all_verdicts_pass"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
