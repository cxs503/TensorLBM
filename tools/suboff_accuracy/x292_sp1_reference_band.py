#!/usr/bin/env python3
"""X292 - SP1 reference-band entry for the RANS wet-area band.

Audit lane (target: X181 band artifacts + X258 SP1 error budget).  No solver
step is run and no remote job is submitted: every reported number is
recomputed here from in-repo sources.

Inputs (the only places numbers enter from):

* ``docs/suboff_accuracy/X181_of12_band_source.json`` - verbatim source table
  cells with provenance hashes (RANS records);
* ``docs/suboff_accuracy/SP0_analysis.json`` - canonical normalization;
* ``benchmarks/LBM-SUBOFF-BENCH/case.json`` - conventions and predeclared gates;
* ``benchmarks/LBM-SUBOFF-BENCH/results.json`` - the LBM main-anchor row;
* ``src/tensorlbm/suboff_reference_data.py`` - Table 14 and ITTC-1957 C_F.

``docs/suboff_accuracy/X181_of12_band.json`` (the audited artifact) is read
**only** as a cross-check target; it is never an input to the derivation.

Output: ``docs/suboff_accuracy/X292_sp1_reference_band.json``.

The entry classifies the RANS band for the SP1 error budget.  It never emits
an acceptance verdict: ``scope.verdict`` stays ``null`` and the classification
is a rule-derived label with its reasons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x292-sp1-reference-band/v1"
LANE = "X292"

SOURCE_JSON = "docs/suboff_accuracy/X181_of12_band_source.json"
X181_JSON = "docs/suboff_accuracy/X181_of12_band.json"
SP0_JSON = "docs/suboff_accuracy/SP0_analysis.json"
CASE_JSON = "benchmarks/LBM-SUBOFF-BENCH/case.json"
RESULTS_JSON = "benchmarks/LBM-SUBOFF-BENCH/results.json"
SP1_BUDGET_MD = "docs/suboff_accuracy/X258_sp1_budget.md"
OUT_JSON = "docs/suboff_accuracy/X292_sp1_reference_band.json"

SP1_SCAN_KEYWORDS = ("OF12", "OpenFOAM", "X181", "参照带", "reference band", "RANS")

# Contract tolerances (declared before the numbers are looked at).
REL_TOL = 1e-12           # recomputation vs the audited artifact
CLOSURE_TOL = 1e-9        # pressure + viscous == total (relative, floor)
F_ROUNDTRIP_TOL = 1e-5    # source F_N vs Cd*q*A_ref (source rounds F to 1e-3 N)
DEV_PCT_TOL = 1e-3        # source deviation column is written with 3 decimals
RE_CONVENTION_TOL = 1e-5  # Re from U*L/nu vs the recorded anchor Re
RE_SELF_TOL = 1e-3        # source Re vs its own U*L/(mu/rho), mu printed to 4 digits

STRICT_PCT = 3.0
GATE_PCT = 5.0
HARD_GATE_PCT = 15.0

_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

_INT_KEYS = {"cells", "steps", "final_iteration"}


class ContractError(ValueError):
    """Raised when a fail-closed contract of the band entry is violated."""


def _fail(msg: str) -> "ContractError":
    return ContractError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise _fail(f"missing input file: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupt input
        raise _fail(f"invalid JSON in {path.name}: {exc}") from exc


def rel_diff(a: float, b: float) -> float:
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b))
    if denom == 0.0:
        return float("inf")
    return abs(a - b) / denom


def scan_sp1_budget(root: Path) -> dict[str, Any]:
    """Record whether the SP1 error budget already carries a RANS reference."""
    path = root / SP1_BUDGET_MD
    if not path.is_file():
        raise _fail(f"missing input file: {path.name}")
    text = path.read_text(encoding="utf-8")
    hits = {kw: text.count(kw) for kw in SP1_SCAN_KEYWORDS}
    return {
        "path": SP1_BUDGET_MD,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "keywords": list(SP1_SCAN_KEYWORDS),
        "hits": hits,
        "n_hits_total": sum(hits.values()),
        "carries_rans_reference": sum(hits.values()) > 0,
    }


def numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(numeric_leaves(v, f"{prefix}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, bool):
        out[prefix] = float(obj)
    elif isinstance(obj, (int, float)):
        out[prefix] = float(obj)
    return out


def cell_quantum(text: str) -> float:
    """Size of the last printed digit of a verbatim decimal cell."""
    s = text.strip().rstrip("%").replace(",", "")
    if "e" in s.lower():
        raise _fail(f"exponent notation is not supported in a source cell: {text!r}")
    if "." not in s:
        return 1.0
    return 10.0 ** (-len(s.split(".", 1)[1]))


def parse_cell(text: Any, key: str) -> float | int:
    """Parse one verbatim source cell.  Fails closed on anything unexpected."""
    if not isinstance(text, str):
        raise _fail(f"raw cell for {key!r} is not a string")
    s = text.strip()
    if s.endswith("%"):
        s = s[:-1]
    s = s.replace(",", "")
    if key in _INT_KEYS:
        if not _INT_RE.match(s):
            raise _fail(f"raw cell for {key!r} is not an integer: {text!r}")
        return int(s)
    if not _NUM_RE.match(s):
        raise _fail(f"raw cell for {key!r} is not a number: {text!r}")
    v = float(s)
    if not math.isfinite(v):
        raise _fail(f"raw cell for {key!r} is not finite")
    return v


def parse_raw(raw: Any, values: Any, record_id: str) -> tuple[dict[str, float], list[str]]:
    """Re-parse the verbatim cells and require agreement with the typed values."""
    if not isinstance(raw, dict) or not isinstance(values, dict) or not values:
        raise _fail(f"{record_id}: raw/values blocks missing or empty")
    parsed: dict[str, float] = {}
    for key, expected in values.items():
        if key not in raw:
            raise _fail(f"{record_id}: value key {key!r} absent from the verbatim cells")
        got = parse_cell(raw[key], key)
        if key in _INT_KEYS:
            if int(got) != int(expected):
                raise _fail(f"{record_id}: integer cell {key!r} disagrees with typed value")
        elif rel_diff(float(got), float(expected)) > REL_TOL:
            raise _fail(f"{record_id}: cell {key!r} disagrees with typed value")
        parsed[key] = float(got)
    unparsed = sorted(k for k in raw if k not in values)
    for key in unparsed:
        if not isinstance(raw[key], str):
            raise _fail(f"{record_id}: unparsed raw field {key!r} is not a string")
    return parsed, unparsed


def verify_provenance(rec: dict[str, Any]) -> dict[str, Any]:
    """Bind the record to its source excerpt by recomputing the excerpt hash."""
    rid = rec.get("record_id")
    if not isinstance(rid, str) or not rid:
        raise _fail("record without record_id")
    for key in ("source_repo", "source_commit", "source_path", "source_sha256",
                "source_table", "source_excerpt", "source_excerpt_sha256"):
        if not isinstance(rec.get(key), str) or not rec[key]:
            raise _fail(f"{rid}: provenance field {key!r} missing")
    for key in ("source_sha256", "source_excerpt_sha256"):
        if not _SHA_RE.match(rec[key]):
            raise _fail(f"{rid}: provenance field {key!r} is not a sha256 hex digest")
    digest = hashlib.sha256(rec["source_excerpt"].encode("utf-8")).hexdigest()
    if digest != rec["source_excerpt_sha256"]:
        raise _fail(f"{rid}: source excerpt does not match its recorded sha256")
    return {"source_repo": rec["source_repo"], "source_commit": rec["source_commit"],
            "source_path": rec["source_path"], "source_sha256": rec["source_sha256"],
            "source_table": rec["source_table"],
            "source_excerpt_sha256": rec["source_excerpt_sha256"]}


def ittc_cf(root: Path, re_value: float) -> float:
    """ITTC-1957 friction coefficient from the in-repo reference module."""
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from tensorlbm.suboff_reference_data import compute_ittc1957_cf
    except Exception as exc:  # pragma: no cover - import environment
        raise _fail(f"cannot import the in-repo ITTC-1957 helper: {type(exc).__name__}") from exc
    return float(compute_ittc1957_cf(re_value))


def table14_bare_hull_point(root: Path, speed_knots: float) -> Any:
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points
    except Exception as exc:  # pragma: no cover - import environment
        raise _fail(f"cannot import the in-repo Table 14 registry: {type(exc).__name__}") from exc
    matches = [p for p in get_tow_tank_resistance_points("bare_hull")
               if abs(float(p.speed_knots) - float(speed_knots)) <= 1e-9
               and int(p.configuration) == 1]
    if len(matches) != 1:
        raise _fail("Table 14 bare-hull configuration 1 point for the anchor speed not unique")
    return matches[0]


def build_anchor(root: Path, sp0: Any, case: Any, results_row: dict[str, Any]) -> dict[str, Any]:
    norm = sp0.get("normalization")
    conv = case.get("reference_recomputation_paths", {}).get("conventions")
    anchors = case.get("anchors")
    if not isinstance(norm, dict) or not isinstance(conv, dict) or not isinstance(anchors, list):
        raise _fail("normalization / conventions / anchors block missing")
    anchor_id = anchors[0].get("id")
    speed_kn = float(anchors[0].get("speed_kn"))
    point = table14_bare_hull_point(root, speed_kn)

    kn_to_ms = float(conv["kn_to_ms"])
    rho = float(conv["rho_kg_m3"])
    nu = float(conv["nu_m2_s"])
    length_m = float(conv["L_max_m"])
    s_case = float(conv["WSA_m2"])
    s_analytic = float(norm["S_analytic_m2"])
    if min(kn_to_ms, rho, nu, length_m, s_case, s_analytic) <= 0.0:
        raise _fail("non-positive convention constant")

    speed_ms = speed_kn * kn_to_ms
    resistance_n = float(point.resistance_n)
    q = 0.5 * rho * speed_ms ** 2
    ct_case = resistance_n / (q * s_case)
    ct_analytic = resistance_n / (q * s_analytic)
    re_from_conventions = speed_ms * length_m / nu

    re_anchor = results_row.get("Re_anchor")
    if not isinstance(re_anchor, (int, float)) or not math.isfinite(float(re_anchor)):
        raise _fail("LBM main-anchor Reynolds number missing")
    re_anchor = float(re_anchor)
    re_conv_rel = rel_diff(re_from_conventions, re_anchor)
    if re_conv_rel > RE_CONVENTION_TOL:
        raise _fail("anchor Re disagrees with U*L/nu from the declared conventions")

    checks = {
        "ct_case_vs_sp0": rel_diff(ct_case, float(norm["C_T_ref_case"])),
        "ct_analytic_vs_sp0": rel_diff(ct_analytic, float(norm["C_T_ref_analytic"])),
        "ct_case_vs_results_row": rel_diff(ct_case, float(results_row["CT_ref_S0"])),
        "resistance_vs_results_row": rel_diff(resistance_n, float(results_row["RT_ref_N"])),
        "speed_vs_results_row": rel_diff(speed_ms, float(results_row["V_ms"])),
        "re_vs_conventions": re_conv_rel,
    }
    for name, value in checks.items():
        if value > (RE_CONVENTION_TOL if name == "re_vs_conventions" else REL_TOL):
            raise _fail(f"anchor cross-check {name} failed ({value:.3e})")

    cf_anchor = ittc_cf(root, re_anchor)
    cf_recorded = results_row.get("CF_ITTC57_at_anchor")
    cf_check = None
    if isinstance(cf_recorded, (int, float)):
        cf_check = rel_diff(cf_anchor, float(cf_recorded))
        if cf_check > REL_TOL:
            raise _fail("ITTC-1957 C_F at the anchor disagrees with the recorded value")

    return {
        "anchor_id": anchor_id,
        "speed_knots": speed_kn,
        "speed_m_s": speed_ms,
        "rho_kg_m3": rho,
        "nu_m2_s": nu,
        "length_m": length_m,
        "S_case_m2": s_case,
        "S_analytic_m2": s_analytic,
        "resistance_n": resistance_n,
        "dynamic_pressure_pa": q,
        "C_T_ref_case": ct_case,
        "C_T_ref_analytic": ct_analytic,
        "frozen_gate_reference": float(norm["frozen_gate_reference"]),
        "reference_basis_shift_pct": 100.0 * (ct_analytic / ct_case - 1.0),
        "Re_anchor": re_anchor,
        "Re_from_conventions": re_from_conventions,
        "C_F_ittc1957_at_anchor": cf_anchor,
        "one_plus_k_case_basis": ct_case / cf_anchor,
        "one_plus_k_analytic_basis": ct_analytic / cf_anchor,
        "cross_checks": checks,
        "c_f_vs_results_row": cf_check,
        "source": "src/tensorlbm/suboff_reference_data.py::SUBOFF_TOW_TANK_RESISTANCE_TABLE14",
    }


def build_records(root: Path, src: Any, anchor: dict[str, Any]) -> list[dict[str, Any]]:
    records = src.get("records")
    if not isinstance(records, list) or not records:
        raise _fail("source JSON has no records")
    s_analytic = anchor["S_analytic_m2"]
    s_case = anchor["S_case_m2"]
    out: list[dict[str, Any]] = []
    for rec in records:
        rid = rec.get("record_id")
        provenance = verify_provenance(rec)
        parsed, unparsed = parse_raw(rec.get("raw"), rec.get("values"), str(rid))
        oc = rec.get("operating_conditions")
        if not isinstance(oc, dict):
            raise _fail(f"{rid}: operating_conditions missing")
        for key in ("L_m", "U_m_s", "rho_kg_m3", "D_m", "Re_L", "F_ref_N"):
            v = oc.get(key)
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
                raise _fail(f"{rid}: operating condition {key!r} missing or invalid")
        area_def = oc.get("Cd_area_definition") or oc.get("force_conversion") or ""
        if "pi*D^2/4" not in str(area_def):
            raise _fail(f"{rid}: frontal-area definition is not the declared pi*D^2/4")

        for key in ("Cd", "pressure_Cd", "viscous_Cd", "cells",
                    "reported_reference_deviation_pct"):
            if key not in parsed:
                raise _fail(f"{rid}: required cell {key!r} absent")
        q = 0.5 * float(oc["rho_kg_m3"]) * float(oc["U_m_s"]) ** 2
        area = math.pi * float(oc["D_m"]) ** 2 / 4.0
        re_self = None
        mu = oc.get("mu_Pa_s")
        if isinstance(mu, (int, float)) and float(mu) > 0.0:
            re_self = (float(oc["U_m_s"]) * float(oc["L_m"])
                       / (float(mu) / float(oc["rho_kg_m3"])))
            re_self_rel = rel_diff(re_self, float(oc["Re_L"]))
            if re_self_rel > RE_SELF_TOL:
                raise _fail(f"{rid}: stated Re_L is inconsistent with its own U/L/mu/rho")
        else:
            re_self_rel = None
        cd = parsed["Cd"]
        cd_p = parsed["pressure_Cd"]
        cd_v = parsed["viscous_Cd"]
        residual = abs(cd_p + cd_v - cd)
        printed_budget = (cell_quantum(rec["raw"]["Cd"])
                          + cell_quantum(rec["raw"]["pressure_Cd"])
                          + cell_quantum(rec["raw"]["viscous_Cd"]))
        allowed = max(printed_budget, CLOSURE_TOL * abs(cd))
        closure = residual / abs(cd)
        if residual > allowed:
            raise _fail(f"{rid}: pressure+viscous does not close on the total Cd")

        f_from_cd = cd * q * area
        f_used = parsed["F_N"] if "F_N" in parsed else f_from_cd
        f_source = "source_F_N" if "F_N" in parsed else "Cd*q*A_ref"
        f_roundtrip = rel_diff(f_used, f_from_cd) if "F_N" in parsed else 0.0
        if f_roundtrip > F_ROUNDTRIP_TOL:
            raise _fail(f"{rid}: source F_N disagrees with Cd*q*A_ref")

        ct_analytic = f_used / (q * s_analytic)
        ct_case = f_used / (q * s_case)
        ct_p = cd_p * area / s_analytic
        ct_v = cd_v * area / s_analytic

        f_ref = float(oc["F_ref_N"])
        dev_signed = 100.0 * (f_used - f_ref) / f_ref
        dev_reported = parsed["reported_reference_deviation_pct"]
        if abs(abs(dev_signed) - abs(dev_reported)) > DEV_PCT_TOL:
            raise _fail(f"{rid}: reported deviation column not reproducible from F and F_ref")
        sign_convention = (
            "signed_F_minus_Fref" if abs(dev_signed - dev_reported) <= DEV_PCT_TOL
            else "unsigned_magnitude"
        )

        out.append({
            "record_id": rid,
            "solver": rec.get("solver"),
            "group": "openfoam12" if str(rid).startswith("of12:") else "standalone",
            "provenance": provenance,
            "operating_conditions": {
                "L_m": float(oc["L_m"]), "U_m_s": float(oc["U_m_s"]),
                "rho_kg_m3": float(oc["rho_kg_m3"]), "D_m": float(oc["D_m"]),
                "Re_L": float(oc["Re_L"]), "F_ref_N": f_ref,
            },
            "cells": int(parsed["cells"]),
            "Cd_frontal": cd,
            "pressure_Cd_frontal": cd_p,
            "viscous_Cd_frontal": cd_v,
            "decomposition_closure_rel": closure,
            "decomposition_residual_abs": residual,
            "decomposition_allowed_abs": allowed,
            "decomposition_printed_digit_budget_abs": printed_budget,
            "dynamic_pressure_pa": q,
            "frontal_area_m2": area,
            "Re_L_from_own_conditions": re_self,
            "Re_L_self_consistency_rel": re_self_rel,
            "F_N": f_used,
            "F_N_from_Cd": f_from_cd,
            "F_N_source": f_source,
            "F_N_roundtrip_rel": f_roundtrip,
            "C_T_wetted_SP0": ct_analytic,
            "C_T_case_basis": ct_case,
            "C_T_pressure_wetted_SP0": ct_p,
            "C_T_viscous_wetted_SP0": ct_v,
            "viscous_share": ct_v / ct_analytic,
            "relative_deviation_from_F_ref_pct": dev_signed,
            "source_reported_deviation_pct": dev_reported,
            "source_deviation_sign_convention": sign_convention,
            "unparsed_raw_fields": unparsed,
        })
    return out


def band_stats(records: list[dict[str, Any]], key: str = "C_T_wetted_SP0") -> dict[str, Any]:
    if not records:
        raise _fail("empty band")
    vals = [float(r[key]) for r in records]
    lo, hi = min(vals), max(vals)
    return {
        "n_records": len(vals),
        "C_T_min": lo,
        "C_T_max": hi,
        "C_T_mean": sum(vals) / len(vals),
        "spread_pct": 100.0 * (hi / lo - 1.0),
        "record_ids": [r["record_id"] for r in records],
    }


def apply_re_transfer(root: Path, records: list[dict[str, Any]], anchor: dict[str, Any]) -> dict[str, Any]:
    re_anchor = anchor["Re_anchor"]
    cf_anchor = ittc_cf(root, re_anchor)
    factors: list[float] = []
    per_record: list[dict[str, Any]] = []
    for rec in records:
        re_rans = rec["operating_conditions"]["Re_L"]
        cf_rans = ittc_cf(root, re_rans)
        ratio = cf_anchor / cf_rans
        ct = rec["C_T_wetted_SP0"]
        model_a = rec["C_T_pressure_wetted_SP0"] + rec["C_T_viscous_wetted_SP0"] * ratio
        model_b = ct * ratio
        factors.append(ratio)
        per_record.append({
            "record_id": rec["record_id"],
            "Re_L": re_rans,
            "C_F_ittc1957_at_record_Re": cf_rans,
            "transfer_factor": ratio,
            "C_T_raw": ct,
            "C_T_model_A_viscous_scaled": model_a,
            "C_T_model_B_total_scaled": model_b,
            "model_spread_pct": 100.0 * (model_b / model_a - 1.0),
            "one_plus_k_implied_at_record_Re": ct / cf_rans,
        })
    return {
        "definition": (
            "Model A scales only the viscous component by the ITTC-1957 C_F ratio "
            "C_F(Re_anchor)/C_F(Re_record) and keeps the pressure component fixed; "
            "model B scales the total C_T by the same ratio (equivalent to a constant "
            "form factor (1+k) = C_T/C_F)."
        ),
        "Re_anchor": re_anchor,
        "C_F_ittc1957_at_anchor": cf_anchor,
        "transfer_factor": factors[0],
        "transfer_pct": 100.0 * (factors[0] - 1.0),
        "transfer_factor_min": min(factors),
        "transfer_factor_max": max(factors),
        "records": per_record,
    }


def acceptance_windows(anchor: dict[str, Any], records: list[dict[str, Any]],
                       transfer: dict[str, Any]) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for basis, ct_ref in (("case_WSA", anchor["C_T_ref_case"]),
                          ("analytic_wetted_area", anchor["C_T_ref_analytic"])):
        entry: dict[str, Any] = {"C_T_ref": ct_ref}
        for label, pct in (("strict_3pct", STRICT_PCT), ("gate_5pct", GATE_PCT),
                           ("hard_gate_15pct", HARD_GATE_PCT)):
            lo = ct_ref * (1.0 - pct / 100.0)
            hi = ct_ref * (1.0 + pct / 100.0)
            raw_key = "C_T_case_basis" if basis == "case_WSA" else "C_T_wetted_SP0"
            raw_inside = sum(1 for r in records if lo <= float(r[raw_key]) <= hi)
            entry[label] = {
                "lower": lo,
                "upper": hi,
                "n_raw_records_inside": raw_inside,
                "n_records": len(records),
            }
        windows[basis] = entry
    # transferred values are reported on the canonical analytic basis only
    tr_lo = windows["analytic_wetted_area"]["strict_3pct"]["lower"]
    tr_hi = windows["analytic_wetted_area"]["strict_3pct"]["upper"]
    windows["transferred_analytic_basis"] = {
        "strict_3pct_window": [tr_lo, tr_hi],
        "n_model_A_inside": sum(1 for r in transfer["records"]
                                if tr_lo <= r["C_T_model_A_viscous_scaled"] <= tr_hi),
        "n_model_B_inside": sum(1 for r in transfer["records"]
                                if tr_lo <= r["C_T_model_B_total_scaled"] <= tr_hi),
        "n_records": len(transfer["records"]),
    }
    return windows


def classify_reference(re_matches: bool, spread_pct: float, transfer_pct: float,
                       g2_threshold_pct: float, strict_pct: float) -> dict[str, Any]:
    """Rule-derived SP1 classification.  Never an acceptance verdict."""
    reasons: list[str] = []
    if not re_matches:
        reasons.append("re_mismatch_with_main_anchor")
    if spread_pct > g2_threshold_pct:
        reasons.append("spread_above_transcription_level_threshold")
    if abs(transfer_pct) > 0.5 * strict_pct:
        reasons.append("re_transfer_comparable_to_strict_gate")
    if reasons:
        return {"class": "diagnostic_only",
                "acceptance_use": "prohibited",
                "reasons": reasons}
    return {"class": "reference_path_candidate",
            "acceptance_use": "requires_independent_review",
            "reasons": ["no_rule_triggered"]}


def build(root: Path) -> dict[str, Any]:
    src = load_json(root / SOURCE_JSON)
    x181 = load_json(root / X181_JSON)
    sp0 = load_json(root / SP0_JSON)
    case = load_json(root / CASE_JSON)
    results = load_json(root / RESULTS_JSON)

    runs = results.get("solver_runs")
    if not isinstance(runs, list) or not runs:
        raise _fail("results.json has no solver_runs")
    main_row = runs[0]

    anchor = build_anchor(root, sp0, case, main_row)
    records = build_records(root, src, anchor)
    of12 = [r for r in records if r["group"] == "openfoam12"]
    standalone = [r for r in records if r["group"] == "standalone"]
    if len(of12) != 4 or len(standalone) != 4:
        raise _fail("expected 4 OpenFOAM-12 and 4 standalone records")

    transfer = apply_re_transfer(root, records, anchor)
    band = {"openfoam12": band_stats(of12), "standalone": band_stats(standalone),
            "all": band_stats(records)}
    windows = acceptance_windows(anchor, records, transfer)

    # cross-check against the audited artifact (never an input)
    x181_by_id: dict[str, dict[str, Any]] = {}
    for key in ("openfoam12_band", "standalone_band"):
        for rec in x181[key]["records"]:
            x181_by_id[rec["record_id"]] = rec
    if set(x181_by_id) != {r["record_id"] for r in records}:
        raise _fail("record id sets differ between the source JSON and the audited band")
    ct_diffs = {r["record_id"]: rel_diff(r["C_T_wetted_SP0"],
                                        float(x181_by_id[r["record_id"]]["C_T_wetted_SP0"]))
                for r in records}
    dev_diffs = {r["record_id"]: rel_diff(r["relative_deviation_from_F_ref_pct"],
                                          float(x181_by_id[r["record_id"]]["relative_deviation_from_87_40_N_pct"]))
                 for r in records}
    max_ct = max(ct_diffs.values())
    max_dev = max(dev_diffs.values())
    if max_ct > REL_TOL or max_dev > REL_TOL:
        raise _fail("independent recomputation disagrees with the audited band")

    g2_threshold = float(case["metrics"]["reference_gate_G2"]["threshold_pct"])
    spread_all = band["all"]["spread_pct"]
    transfer_pct = transfer["transfer_pct"]
    model_spread = [r["model_spread_pct"] for r in transfer["records"]]
    re_ratios = [r["operating_conditions"]["Re_L"] / anchor["Re_anchor"] for r in records]
    re_matches = all(abs(x - 1.0) <= 1e-6 for x in re_ratios)
    classification = classify_reference(
        re_matches=re_matches,
        spread_pct=spread_all,
        transfer_pct=transfer_pct,
        g2_threshold_pct=g2_threshold,
        strict_pct=STRICT_PCT,
    )

    raw_dev_sign = [r["relative_deviation_from_F_ref_pct"] for r in of12]
    transferred_dev = [
        100.0 * (tr["C_T_model_A_viscous_scaled"] / anchor["C_T_ref_analytic"] - 1.0)
        for tr in transfer["records"] if tr["record_id"].startswith("of12:")
    ]

    prereg_check = [
        {"id": "P1_total_scaling_factor",
         "predicted": "1.019 <= r <= 1.024",
         "observed": transfer["transfer_factor"],
         "holds": bool(1.019 <= transfer["transfer_factor"] <= 1.024)},
        {"id": "P2_viscous_scaling_factor",
         "predicted": "1.017 <= C_T_A/C_T <= 1.020",
         "observed": min(tr["C_T_model_A_viscous_scaled"] / tr["C_T_raw"]
                         for tr in transfer["records"]),
         "observed_max": max(tr["C_T_model_A_viscous_scaled"] / tr["C_T_raw"]
                             for tr in transfer["records"]),
         "holds": bool(all(1.017 <= tr["C_T_model_A_viscous_scaled"] / tr["C_T_raw"] <= 1.020
                           for tr in transfer["records"]))},
        {"id": "P3_model_spread_pct",
         "predicted": "0.1 <= model spread <= 0.6 (percent)",
         "observed": sum(model_spread) / len(model_spread),
         "holds": bool(all(0.1 <= m <= 0.6 for m in model_spread))},
        {"id": "P4_transferred_of12_vs_anchor_pct",
         "predicted": "+0.3 <= dev <= +1.0 (percent, analytic basis, model A)",
         "observed": transferred_dev,
         "holds": bool(all(0.3 <= d <= 1.0 for d in transferred_dev))},
        {"id": "P5_sign_flip",
         "predicted": "raw OF12 deviation negative, transferred deviation positive",
         "observed": {"raw_max": max(raw_dev_sign), "transferred_min": min(transferred_dev)},
         "holds": bool(max(raw_dev_sign) < 0.0 and min(transferred_dev) > 0.0)},
        {"id": "P6_band_spreads_pct",
         "predicted": "0.4 <= OF12 spread <= 1.0 and 2.4 <= all-8 spread <= 3.4",
         "observed": {"openfoam12": band["openfoam12"]["spread_pct"], "all": spread_all},
         "holds": bool(0.4 <= band["openfoam12"]["spread_pct"] <= 1.0
                       and 2.4 <= spread_all <= 3.4)},
        {"id": "P7_recomputation_rel_diff",
         "predicted": "max relative difference to the audited band <= 1e-12",
         "observed": max_ct,
         "holds": bool(max_ct <= REL_TOL)},
    ]

    sp1_scan = scan_sp1_budget(root)

    entry = {
        "schema": SCHEMA,
        "lane": LANE,
        "title": "SP1 reference-band entry: RANS wet-area band at Re_L != main-anchor Re",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "verdict": None,
            "statement": (
                "Reference qualification only. No flow solver was run, no "
                "experimental uncertainty was established, and no acceptance "
                "verdict is inferred for any solver."
            ),
        },
        "inputs": {
            rel: {"sha256": sha256_file(root / rel), "bytes": (root / rel).stat().st_size}
            for rel in (SOURCE_JSON, X181_JSON, SP0_JSON, CASE_JSON, RESULTS_JSON,
                        SP1_BUDGET_MD)
        },
        "normalization": {
            "definition": sp0["normalization"]["canonical_definition"],
            "S_case_m2": anchor["S_case_m2"],
            "S_analytic_m2": anchor["S_analytic_m2"],
            "case_to_analytic_ct_factor": anchor["C_T_ref_analytic"] / anchor["C_T_ref_case"],
            "frontal_area_definition": "A_ref = pi*D^2/4",
            "re_policy": (
                "RANS records are at Re_L != main-anchor Re; the raw band is "
                "reported as-is and the Re transfer is reported separately as a "
                "model-based estimate, never as a corrected reference."
            ),
        },
        "experimental_anchor": anchor,
        "rans_records": records,
        "rans_band": band,
        "re_transfer": transfer,
        "acceptance_windows": windows,
        "reference_disagreement": {
            "spread_openfoam12_pct": band["openfoam12"]["spread_pct"],
            "spread_standalone_pct": band["standalone"]["spread_pct"],
            "spread_all_records_pct": spread_all,
            "re_transfer_pct": transfer_pct,
            "re_transfer_model_spread_pct_min": min(model_spread),
            "re_transfer_model_spread_pct_max": max(model_spread),
            "g2_transcription_threshold_pct": g2_threshold,
            "strict_gate_pct": STRICT_PCT,
            "gate_pct": GATE_PCT,
            "spread_all_over_strict_gate": spread_all / STRICT_PCT,
            "re_transfer_over_strict_gate": abs(transfer_pct) / STRICT_PCT,
            "summation_policy": (
                "components are reported separately; no root-sum-square or "
                "linear sum is formed, because the mesh/solver spread and the "
                "Re transfer are not independent additive error terms"
            ),
        },
        "x181_crosscheck": {
            "target": X181_JSON,
            "max_rel_diff_C_T": max_ct,
            "max_rel_diff_deviation_pct": max_dev,
            "per_record_rel_diff_C_T": ct_diffs,
            "tolerance": REL_TOL,
        },
        "lbm_main_anchor_context": {
            "run_id": main_row.get("run_id"),
            "anchor": main_row.get("anchor"),
            "Re_anchor": main_row.get("Re_anchor"),
            "Re_resolved": main_row.get("Re_resolved"),
            "Ct_sim_primary": main_row.get("Ct_sim_primary"),
            "CT_ref_S0": main_row.get("CT_ref_S0"),
            "err_pct_M1": main_row.get("err_pct_M1"),
            "valid_for_M1": main_row.get("valid_for_M1"),
            "eligible_M1_pass": main_row.get("eligible_M1_pass"),
            "stationarity_verdict": main_row.get("protocol_stationarity", {}).get("stationarity_verdict"),
            "note": "context only; this entry does not adjudicate the archived LBM row",
        },
        "sp1_budget_second_reference_scan": sp1_scan,
        "sp1_classification": classification,
        "sp1_budget_entry_proposal": {
            "purpose": "candidate row for the SP1 error budget, to be merged by the budget owner",
            "class": classification["class"],
            "acceptance_use": classification["acceptance_use"],
            "components": [
                {"name": "rans_band_spread_all_records", "value_pct": spread_all,
                 "unit": "percent of C_T", "additive": False},
                {"name": "rans_band_spread_openfoam12", "value_pct": band["openfoam12"]["spread_pct"],
                 "unit": "percent of C_T", "additive": False},
                {"name": "re_transfer_total_scaling", "value_pct": transfer_pct,
                 "unit": "percent of C_T", "additive": False},
                {"name": "re_transfer_model_spread",
                 "value_pct": max(model_spread), "unit": "percent of C_T", "additive": False},
            ],
            "do_not": "must not enter a physical root-sum-square budget and must not be used as an acceptance reference",
        },
        "prereg_check": prereg_check,
        "qualification": {
            "reference_grade": "in-repo transcription of an external solver report (grade C)",
            "source_binding": "each record carries source commit, path, table, line and excerpt sha256",
            "re_mismatch": {
                "rans_Re_L_min": min(r["operating_conditions"]["Re_L"] for r in records),
                "rans_Re_L_max": max(r["operating_conditions"]["Re_L"] for r in records),
                "main_anchor_Re_L": anchor["Re_anchor"],
                "ratio_min": min(re_ratios),
                "ratio_max": max(re_ratios),
                "matches": re_matches,
            },
            "source_deviation_column": (
                "the source tables quote a deviation against an F_ref measured at a "
                "different Reynolds number, and the two tables do not share a sign "
                "convention; the column must not be read as a signed RANS-vs-experiment "
                "deviation at the main-anchor Reynolds number"
            ),
            "turbulence_modelling": (
                "the source states fully turbulent RANS with no explicit transition "
                "trigger; the transition condition of the experiment is not established "
                "in this repository"
            ),
            "uncertainty": "no experimental or numerical uncertainty was established for the band",
        },
        "limitations": [
            "No flow solver was run; this entry is a recomputation of checked-in evidence.",
            "The Re transfer is a model-based estimate with two variants; neither variant has been independently checked.",
            "The band mixes two solvers and eight meshes; the coarsest standalone mesh dominates the spread.",
            "No independent review by a different model was performed.",
        ],
    }
    validate_entry(entry)
    return entry


def validate_entry(entry: dict[str, Any]) -> None:
    """Fail-closed structural contract of the emitted entry."""
    if entry.get("schema") != SCHEMA:
        raise _fail("schema mismatch")
    if entry["scope"]["verdict"] is not None:
        raise _fail("an acceptance verdict must not be emitted")
    if entry["scope"]["solver_steps"] != 0 or entry["scope"]["remote_jobs"] != 0:
        raise _fail("scope must declare zero solver steps and zero remote jobs")
    records = entry["rans_records"]
    if len(records) != 8:
        raise _fail("expected exactly 8 RANS records")
    for rec in records:
        for key in ("C_T_wetted_SP0", "C_T_case_basis", "C_T_pressure_wetted_SP0",
                    "C_T_viscous_wetted_SP0", "F_N", "Cd_frontal"):
            v = rec[key]
            if not isinstance(v, float) or not math.isfinite(v) or v <= 0.0:
                raise _fail(f"{rec['record_id']}: {key} is not a positive finite float")
        if rec["decomposition_residual_abs"] > rec["decomposition_allowed_abs"]:
            raise _fail(f"{rec['record_id']}: decomposition residual exceeds its budget")
    anchor = entry["experimental_anchor"]
    if not (anchor["C_T_ref_analytic"] > anchor["C_T_ref_case"] > 0.0):
        raise _fail("analytic-basis reference must exceed the case-basis reference")
    tr = entry["re_transfer"]
    if not (tr["transfer_factor_min"] > 1.0):
        raise _fail("Re transfer factor must exceed 1 for Re_record > Re_anchor")
    cls = entry["sp1_classification"]
    if cls["acceptance_use"] == "approved":  # pragma: no cover - defensive
        raise _fail("classification must never self-approve")
    for item in entry["prereg_check"]:
        if not isinstance(item.get("holds"), bool):
            raise _fail(f"prereg check {item.get('id')} has no boolean outcome")
    text = json.dumps(entry, ensure_ascii=False)
    for banned in ("验证通过", "validated", "PASS"):
        if banned in text:
            raise _fail(f"entry must not contain the banned claim token {banned!r}")


def compare_entries(new: dict[str, Any], committed: dict[str, Any]) -> tuple[float, list[str]]:
    a = numeric_leaves(new)
    b = numeric_leaves(committed)
    worst = 0.0
    problems: list[str] = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            problems.append(f"key only in one side: {key}")
            continue
        d = rel_diff(a[key], b[key])
        worst = max(worst, d)
        if d > REL_TOL:
            problems.append(f"{key}: rel diff {d:.3e}")
    for key in ("schema", "lane", "title"):
        if new.get(key) != committed.get(key):
            problems.append(f"{key} differs")
    if new.get("inputs") != committed.get("inputs"):
        problems.append("input file digests differ")
    return worst, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true",
                        help="recompute and compare with the committed entry")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    entry = build(root)
    if args.check:
        committed = load_json(root / OUT_JSON)
        worst, problems = compare_entries(entry, committed)
        print(json.dumps({"mode": "check", "max_rel_diff": worst,
                          "n_problems": len(problems), "problems": problems[:10]},
                         ensure_ascii=False))
        return 1 if problems else 0

    out = args.out if args.out is not None else (root / OUT_JSON)
    out.write_text(json.dumps(entry, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "mode": "write",
        "out": str(out.relative_to(root)) if out.is_relative_to(root) else str(out),
        "n_records": len(entry["rans_records"]),
        "transfer_pct": entry["re_transfer"]["transfer_pct"],
        "spread_all_pct": entry["reference_disagreement"]["spread_all_records_pct"],
        "classification": entry["sp1_classification"]["class"],
        "prereg_holds": [p["holds"] for p in entry["prereg_check"]],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
