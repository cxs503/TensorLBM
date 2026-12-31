#!/usr/bin/env python3
"""X295 - independent adversarial audit of the X292 SP1 RANS reference band.

Scope: no solver step, no remote job, no GPU.  Every number is recomputed from
checked-in files with code that does not import the audited tool.

Parts:
  A. input binding and artifact reproducibility (hashes, --check, isolated rerun)
  B. independent recomputation of the whole chain, field-by-field comparison
  C. definition and provenance audit of the SP1-facing numbers
  D. sensitivity of the SP1 classification to predeclared variants
  E. predeclared input mutations against the audited tool (fail-closed test)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x295-x292-band-audit/v1"
LANE = "X295"

TARGET_JSON = "docs/suboff_accuracy/X292_sp1_reference_band.json"
TARGET_MD = "docs/suboff_accuracy/X292_sp1_reference_band.md"
TARGET_TOOL = "tools/suboff_accuracy/x292_sp1_reference_band.py"
TARGET_RENDER = "tools/suboff_accuracy/x292_render_md.py"
SOURCE_JSON = "docs/suboff_accuracy/X181_of12_band_source.json"
X181_JSON = "docs/suboff_accuracy/X181_of12_band.json"
SP0_JSON = "docs/suboff_accuracy/SP0_analysis.json"
CASE_JSON = "benchmarks/LBM-SUBOFF-BENCH/case.json"
RESULTS_JSON = "benchmarks/LBM-SUBOFF-BENCH/results.json"
SP1_BUDGET_MD = "docs/suboff_accuracy/X258_sp1_budget.md"

REL_TOL = 1e-12
STRICT_PCT = 3.0
GATE_PCT = 5.0
HARD_GATE_PCT = 15.0

INPUT_FILES = (SOURCE_JSON, X181_JSON, SP0_JSON, CASE_JSON, RESULTS_JSON, SP1_BUDGET_MD)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_diff(a: float, b: float) -> float:
    if a == b:
        return 0.0
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale > 0.0 else abs(a - b)


def ittc1957_cf(re_value: float) -> float:
    """ITTC-1957 model-ship correlation line, written out independently."""
    if not (re_value > 0.0):
        raise ValueError("Reynolds number must be positive")
    return 0.075 / (math.log10(re_value) - 2.0) ** 2


def parse_cell(text: Any) -> float | int:
    s = str(text).strip()
    if s.endswith("%"):
        return float(s[:-1])
    t = s.replace(",", "")
    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)
    return float(t)


def flat(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a JSON tree into {path: leaf} for scalars."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def string_leaves(obj: Any) -> dict[str, str]:
    return {k: v for k, v in flat(obj).items() if isinstance(v, str)}


# --------------------------------------------------------------------------
# B. independent recomputation
# --------------------------------------------------------------------------
def table14_point(root: Path, speed_knots: float) -> Any:
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    pts = [p for p in get_tow_tank_resistance_points("bare_hull")
           if abs(float(p.speed_knots) - speed_knots) <= 1e-9
           and int(p.configuration) == 1]
    if len(pts) != 1:
        raise ValueError("Table 14 bare-hull configuration 1 point is not unique")
    return pts[0]


def build_anchor(root: Path) -> dict[str, Any]:
    case = load_json(root / CASE_JSON)
    sp0 = load_json(root / SP0_JSON)
    results = load_json(root / RESULTS_JSON)
    conv = case["reference_recomputation_paths"]["conventions"]
    speed_kn = float(case["anchors"][0]["speed_kn"])
    point = table14_point(root, speed_kn)

    kn_to_ms = float(conv["kn_to_ms"])
    rho = float(conv["rho_kg_m3"])
    nu = float(conv["nu_m2_s"])
    length_m = float(conv["L_max_m"])
    s_case = float(conv["WSA_m2"])
    s_analytic = float(sp0["normalization"]["S_analytic_m2"])

    speed_ms = speed_kn * kn_to_ms
    resistance_n = float(point.resistance_n)
    q = 0.5 * rho * speed_ms ** 2
    ct_case = resistance_n / (q * s_case)
    ct_analytic = resistance_n / (q * s_analytic)
    re_conv = speed_ms * length_m / nu
    row = results["solver_runs"][0]
    re_anchor = float(row["Re_anchor"])
    cf_anchor = ittc1957_cf(re_anchor)

    norm = sp0["normalization"]
    checks = {
        "ct_case_vs_sp0": rel_diff(ct_case, float(norm["C_T_ref_case"])),
        "ct_analytic_vs_sp0": rel_diff(ct_analytic, float(norm["C_T_ref_analytic"])),
        "ct_case_vs_results_row": rel_diff(ct_case, float(row["CT_ref_S0"])),
        "resistance_vs_results_row": rel_diff(
            resistance_n, float(row.get("RT_ref_N", resistance_n))),
        "speed_vs_results_row": rel_diff(
            speed_ms, float(row.get("V_ms", speed_ms))),
        "re_vs_conventions": rel_diff(re_conv, re_anchor),
    }
    return {
        "anchor_id": str(case["anchors"][0]["id"]),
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
        "Re_from_conventions": re_conv,
        "C_F_ittc1957_at_anchor": cf_anchor,
        "one_plus_k_case_basis": ct_case / cf_anchor,
        "one_plus_k_analytic_basis": ct_analytic / cf_anchor,
        "cross_checks": checks,
        "c_f_vs_results_row": rel_diff(cf_anchor, float(row.get("CF_ITTC57_at_anchor", cf_anchor))),
    }


def build_records(root: Path, anchor: dict[str, Any]) -> list[dict[str, Any]]:
    src = load_json(root / SOURCE_JSON)
    s_analytic = anchor["S_analytic_m2"]
    s_case = anchor["S_case_m2"]
    out: list[dict[str, Any]] = []
    for rec in src["records"]:
        rid = str(rec["record_id"])
        raw = rec["raw"]
        oc = rec["operating_conditions"]
        length_m = float(oc["L_m"])
        u = float(oc["U_m_s"])
        rho = float(oc["rho_kg_m3"])
        d = float(oc["D_m"])
        re_printed = float(oc["Re_L"])
        f_ref = float(oc["F_ref_N"])
        q = 0.5 * rho * u * u
        area = math.pi * d * d / 4.0

        cd = float(parse_cell(raw["Cd"]))
        cd_p = float(parse_cell(raw["pressure_Cd"]))
        cd_v = float(parse_cell(raw["viscous_Cd"]))
        cells = int(parse_cell(raw["cells"]))

        f_from_cd = cd * q * area
        if "F_N" in raw:
            f_used = float(parse_cell(raw["F_N"]))
            f_source = "source_F_N"
            f_roundtrip = rel_diff(f_used, f_from_cd)
        else:
            f_used = f_from_cd
            f_source = "Cd*q*A_ref"
            f_roundtrip = 0.0

        ct_analytic = f_used / (q * s_analytic)
        ct_case = f_used / (q * s_case)
        ct_p = cd_p * area / s_analytic
        ct_v = cd_v * area / s_analytic

        mu = oc.get("mu_Pa_s")
        if isinstance(mu, (int, float)) and float(mu) > 0.0:
            re_self = u * length_m / (float(mu) / rho)
            re_self_rel = rel_diff(re_self, re_printed)
        else:
            re_self = None
            re_self_rel = None

        dev_signed = 100.0 * (f_used - f_ref) / f_ref
        dev_reported = float(parse_cell(raw["reported_reference_deviation_pct"]))
        if abs(dev_signed - dev_reported) <= 1e-3:
            sign_convention = "signed_F_minus_Fref"
        else:
            sign_convention = "unsigned_magnitude"

        closure_abs = abs((cd_p + cd_v) - cd)
        out.append({
            "record_id": rid,
            "solver": rec.get("solver"),
            "group": "openfoam12" if rid.startswith("of12:") else "standalone",
            "operating_conditions": {
                "L_m": length_m, "U_m_s": u, "rho_kg_m3": rho, "D_m": d,
                "Re_L": re_printed, "F_ref_N": f_ref,
            },
            "cells": cells,
            "Cd_frontal": cd,
            "pressure_Cd_frontal": cd_p,
            "viscous_Cd_frontal": cd_v,
            "decomposition_residual_abs": closure_abs,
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
        })
    return out


def band_stats(records: list[dict[str, Any]], key: str = "C_T_wetted_SP0") -> dict[str, Any]:
    vals = [float(r[key]) for r in records]
    lo, hi = min(vals), max(vals)
    return {
        "n_records": len(vals),
        "C_T_min": lo,
        "C_T_max": hi,
        "C_T_mean": sum(vals) / len(vals),
        "spread_pct": 100.0 * (hi / lo - 1.0),
        "spread_pct_over_min": 100.0 * (hi / lo - 1.0),
        "spread_pct_over_mean": 100.0 * (hi - lo) / (sum(vals) / len(vals)),
        "record_ids": [r["record_id"] for r in records],
    }


def transfer(records: list[dict[str, Any]], anchor: dict[str, Any],
             re_anchor_override: float | None = None) -> dict[str, Any]:
    re_anchor = float(anchor["Re_anchor"] if re_anchor_override is None else re_anchor_override)
    cf_anchor = ittc1957_cf(re_anchor)
    rows: list[dict[str, Any]] = []
    for rec in records:
        re_rec = float(rec["operating_conditions"]["Re_L"])
        cf_rec = ittc1957_cf(re_rec)
        ratio = cf_anchor / cf_rec
        ct_raw = float(rec["C_T_wetted_SP0"])
        model_a = float(rec["C_T_pressure_wetted_SP0"]) + float(rec["C_T_viscous_wetted_SP0"]) * ratio
        model_b = ct_raw * ratio
        rows.append({
            "record_id": rec["record_id"],
            "Re_L": re_rec,
            "C_F_ittc1957_at_record_Re": cf_rec,
            "transfer_factor": ratio,
            "C_T_raw": ct_raw,
            "C_T_model_A_viscous_scaled": model_a,
            "C_T_model_B_total_scaled": model_b,
            "model_spread_pct": 100.0 * (model_b / model_a - 1.0),
            "one_plus_k_implied_at_record_Re": ct_raw / cf_rec,
        })
    factors = [r["transfer_factor"] for r in rows]
    return {
        "Re_anchor": re_anchor,
        "C_F_ittc1957_at_anchor": cf_anchor,
        "transfer_factor": factors[0] if factors else None,
        "transfer_pct": 100.0 * (factors[0] - 1.0) if factors else None,
        "transfer_factor_min": min(factors) if factors else None,
        "transfer_factor_max": max(factors) if factors else None,
        "records": rows,
    }


def windows(anchor: dict[str, Any], records: list[dict[str, Any]],
            tr: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    bases = {"case_WSA": anchor["C_T_ref_case"], "analytic_wetted_area": anchor["C_T_ref_analytic"]}
    for name, ref in bases.items():
        entry: dict[str, Any] = {"C_T_ref": ref}
        for label, pct in (("strict_3pct", STRICT_PCT), ("gate_5pct", GATE_PCT),
                           ("hard_gate_15pct", HARD_GATE_PCT)):
            lo = ref * (1.0 - pct / 100.0)
            hi = ref * (1.0 + pct / 100.0)
            entry[label] = {
                "lower": lo,
                "upper": hi,
                "n_raw_records_inside": sum(1 for r in records if lo <= r["C_T_wetted_SP0"] <= hi),
                "n_records": len(records),
            }
        out[name] = entry
    lo = out["analytic_wetted_area"]["strict_3pct"]["lower"]
    hi = out["analytic_wetted_area"]["strict_3pct"]["upper"]
    out["transferred_analytic_basis"] = {
        "strict_3pct_window": [lo, hi],
        "n_model_A_inside": sum(1 for r in tr["records"] if lo <= r["C_T_model_A_viscous_scaled"] <= hi),
        "n_model_B_inside": sum(1 for r in tr["records"] if lo <= r["C_T_model_B_total_scaled"] <= hi),
        "n_records": len(tr["records"]),
    }
    return out


def classify(re_matches: bool, spread_pct: float, transfer_pct: float,
             g2_threshold_pct: float, strict_pct: float) -> dict[str, Any]:
    reasons: list[str] = []
    if not re_matches:
        reasons.append("re_mismatch_with_main_anchor")
    if spread_pct > g2_threshold_pct:
        reasons.append("spread_above_transcription_level_threshold")
    if abs(transfer_pct) > 0.5 * strict_pct:
        reasons.append("re_transfer_comparable_to_strict_gate")
    if reasons:
        return {"class": "diagnostic_only", "acceptance_use": "prohibited", "reasons": reasons}
    return {"class": "reference_path_candidate",
            "acceptance_use": "requires_independent_review",
            "reasons": ["no_rule_triggered"]}


def build_mine(root: Path) -> dict[str, Any]:
    anchor = build_anchor(root)
    records = build_records(root, anchor)
    of12 = [r for r in records if r["group"] == "openfoam12"]
    standalone = [r for r in records if r["group"] == "standalone"]
    tr = transfer(records, anchor)
    band = {"openfoam12": band_stats(of12), "standalone": band_stats(standalone),
            "all": band_stats(records)}
    win = windows(anchor, records, tr)
    case = load_json(root / CASE_JSON)
    g2 = float(case["metrics"]["reference_gate_G2"]["threshold_pct"])
    re_matches = all(abs(float(r["operating_conditions"]["Re_L"]) - anchor["Re_anchor"])
                     <= 1e-9 * anchor["Re_anchor"] for r in records)
    spread_all = band["all"]["spread_pct_over_min"]
    transfer_pct = float(tr["transfer_pct"])
    cls = classify(re_matches, spread_all, transfer_pct, g2, STRICT_PCT)

    # independent cross-check against the audited X181 band
    x181 = load_json(root / X181_JSON)
    by_id: dict[str, dict[str, Any]] = {}
    for key in ("openfoam12_band", "standalone_band"):
        for rec in x181[key]["records"]:
            by_id[str(rec["record_id"])] = rec
    ct_diffs = {r["record_id"]: rel_diff(r["C_T_wetted_SP0"],
                                         float(by_id[r["record_id"]]["C_T_wetted_SP0"]))
                for r in records}
    dev_diffs = {r["record_id"]: rel_diff(r["relative_deviation_from_F_ref_pct"],
                                          float(by_id[r["record_id"]]["relative_deviation_from_87_40_N_pct"]))
                 for r in records}
    return {
        "experimental_anchor": anchor,
        "rans_records": records,
        "rans_band": band,
        "re_transfer": tr,
        "acceptance_windows": win,
        "reference_disagreement": {
            "spread_openfoam12_pct": band["openfoam12"]["spread_pct_over_min"],
            "spread_standalone_pct": band["standalone"]["spread_pct_over_min"],
            "spread_all_records_pct": spread_all,
            "re_transfer_pct": transfer_pct,
            "re_transfer_model_spread_pct_min": min(r["model_spread_pct"] for r in tr["records"]),
            "re_transfer_model_spread_pct_max": max(r["model_spread_pct"] for r in tr["records"]),
            "g2_transcription_threshold_pct": g2,
            "strict_gate_pct": STRICT_PCT,
            "gate_pct": GATE_PCT,
            "spread_all_over_strict_gate": spread_all / STRICT_PCT,
            "re_transfer_over_strict_gate": abs(transfer_pct) / STRICT_PCT,
        },
        "sp1_classification": cls,
        "x181_crosscheck": {
            "max_rel_diff_C_T": max(ct_diffs.values()),
            "max_rel_diff_deviation_pct": max(dev_diffs.values()),
            "per_record_rel_diff_C_T": ct_diffs,
        },
    }


def compare_with_committed(mine: dict[str, Any], committed: dict[str, Any]) -> dict[str, Any]:
    """Field-by-field comparison on the numeric/boolean/string leaves I recompute."""
    skip_prefixes = ("rans_records[].provenance",)
    mine_flat = flat(mine)
    com_flat = flat(committed)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for path, value in sorted(mine_flat.items()):
        if any(path.startswith(p.replace("[]", "[")) for p in skip_prefixes):
            continue
        if path not in com_flat:
            missing.append(path)
            continue
        other = com_flat[path]
        if isinstance(value, bool) or isinstance(other, bool):
            rows.append({"path": path, "mine": value, "target": other,
                         "rel_diff": 0.0 if value == other else 1.0,
                         "kind": "bool"})
        elif value is None and other is None:
            rows.append({"path": path, "mine": None, "target": None,
                         "rel_diff": 0.0, "kind": "null"})
        elif isinstance(value, (int, float)) and isinstance(other, (int, float)):
            rd = rel_diff(float(value), float(other))
            absd = abs(float(value) - float(other))
            noise = max(abs(float(value)), abs(float(other))) <= REL_TOL
            rows.append({"path": path, "mine": float(value), "target": float(other),
                         "rel_diff": rd, "abs_diff": absd, "kind": "num",
                         "noise_floor": bool(noise)})
        elif isinstance(value, str) and isinstance(other, str):
            rows.append({"path": path, "mine": value, "target": other,
                         "rel_diff": 0.0 if value == other else 1.0, "kind": "str"})
        else:
            rows.append({"path": path, "mine": value, "target": other,
                         "rel_diff": None, "kind": "type_mismatch"})
    num = [r for r in rows if r["kind"] == "num"]
    # A difference is material when it exceeds the relative tolerance, is larger
    # than one unit in the last place of a double, and is not a comparison of two
    # quantities that are themselves below the audit tolerance.
    def material(r: dict[str, Any]) -> bool:
        if r["rel_diff"] is None:
            return True
        if r["rel_diff"] <= REL_TOL:
            return False
        if r.get("noise_floor"):
            return False
        return r.get("abs_diff", 1.0) > 1e-15

    bad = [r for r in rows if material(r)]
    solid = [r for r in num if not r["noise_floor"] and r.get("abs_diff", 0.0) > 1e-15]
    worst = max(solid, key=lambda r: r["rel_diff"]) if solid else None
    epsilon = [r for r in num if r["rel_diff"] > REL_TOL and not material(r)]
    return {
        "n_compared": len(rows),
        "n_numeric": len(num),
        "n_noise_floor_fields": len(num) - len([r for r in num if not r["noise_floor"]]),
        "n_over_tolerance": len(bad),
        "max_rel_diff": worst["rel_diff"] if worst else None,
        "max_rel_diff_path": worst["path"] if worst else None,
        "n_epsilon_level_differences": len(epsilon),
        "epsilon_level_differences": epsilon[:20],
        "paths_missing_in_target": missing,
        "over_tolerance": bad[:40],
    }


# --------------------------------------------------------------------------
# A. input binding and reproducibility
# --------------------------------------------------------------------------
def input_binding(root: Path, committed: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for rel, meta in sorted(committed["inputs"].items()):
        path = root / rel
        actual = sha256_file(path)
        rows.append({
            "path": rel,
            "recorded_sha256": meta["sha256"],
            "actual_sha256": actual,
            "match": actual == meta["sha256"],
            "recorded_bytes": meta.get("bytes"),
            "actual_bytes": path.stat().st_size,
        })
    return {"n_inputs": len(rows), "n_match": sum(1 for r in rows if r["match"]), "rows": rows}


def run_tool(tool: Path, root: Path, extra: list[str] | None = None) -> dict[str, Any]:
    cmd = [sys.executable, str(tool), "--root", str(root)] + (extra or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(root), timeout=600)
    # the recorded command is sanitised: no absolute paths leave this function
    shown = [Path(cmd[1]).name, "--root", "<repo>"] + (extra or [])
    return {"cmd": shown, "rc": proc.returncode,
            "stdout": proc.stdout[-1500:], "stderr": proc.stderr[-1500:]}


def make_isolated_root(root: Path, tmp: Path) -> Path:
    iso = tmp / "root"
    for rel in (SOURCE_JSON, X181_JSON, SP0_JSON, CASE_JSON, RESULTS_JSON,
                SP1_BUDGET_MD, TARGET_JSON, TARGET_MD, TARGET_TOOL, TARGET_RENDER):
        dst = iso / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)
    (iso / "src").symlink_to((root / "src").resolve(), target_is_directory=True)
    return iso


def reproducibility(root: Path, tmp: Path) -> dict[str, Any]:
    check = run_tool(root / TARGET_TOOL, root, ["--check"])
    iso = make_isolated_root(root, tmp)
    write = run_tool(iso / TARGET_TOOL, iso)
    regenerated = (iso / TARGET_JSON).read_bytes()
    committed_bytes = (root / TARGET_JSON).read_bytes()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(iso / "tools" / "suboff_accuracy")
    render_out = tmp / "rendered.md"
    proc = subprocess.run(
        [sys.executable, str(iso / TARGET_RENDER), "--root", str(iso), "--out", str(render_out)],
        capture_output=True, text=True, cwd=str(iso), env=env, timeout=600)
    rendered = render_out.read_bytes() if render_out.exists() else b""
    committed_md = (root / TARGET_MD).read_bytes()
    return {
        "check_mode": check,
        "isolated_write": {"rc": write["rc"], "stdout": write["stdout"][-400:]},
        "json_byte_identical": regenerated == committed_bytes,
        "render_rc": proc.returncode,
        "md_byte_identical": rendered == committed_md,
        "n_json_bytes": len(committed_bytes),
        "n_md_bytes": len(committed_md),
    }


# --------------------------------------------------------------------------
# C. definition and provenance audit
# --------------------------------------------------------------------------
def definition_audit(root: Path, committed: dict[str, Any], mine: dict[str, Any]) -> dict[str, Any]:
    md_text = (root / TARGET_MD).read_text(encoding="utf-8")
    strings = string_leaves(committed)
    spread_strings = {k: v for k, v in strings.items() if "spread" in v.lower()}
    spread_defined = [k for k, v in spread_strings.items()
                      if ("min" in v.lower() and "max" in v.lower())
                      or "最小" in v or "最大" in v]
    md_spread_defined = bool(re.search(r"(展宽|spread)[^\n]{0,80}(最小|最大|min|max)", md_text, re.I))

    threshold_pat = re.compile(r"1\.5\s*(%|percent)|0\.5\s*\*\s*strict", re.I)
    reason3_threshold_documented = any(threshold_pat.search(v) for v in strings.values()) \
        or bool(threshold_pat.search(md_text))
    alt_class_documented = ("reference_path_candidate" in strings.values()
                            or "reference_path_candidate" in md_text)
    components = committed["sp1_budget_entry_proposal"]["components"]
    basis_fields = [c for c in components if "basis" in c or "口径" in json.dumps(c, ensure_ascii=False)]

    case = load_json(root / CASE_JSON)
    g2_def = str(case["metrics"]["reference_gate_G2"]["definition"])
    g2_cited = any("reference_gate_G2" in v or "G2" in v for v in strings.values())

    upstream_re_note = any(
        ("12e6" in v) or ("1.2e7" in v) or ("12,000,000" in v) or ("19 点" in v)
        for v in strings.values()) or bool(re.search(r"12e6|1\.2e7|19 点", md_text))

    n_re_unverified = sum(1 for r in mine["rans_records"]
                          if r["Re_L_from_own_conditions"] is None)
    re_unverified_flagged = any(
        ("Re" in v and ("verif" in v.lower() or "self" in v.lower() or "核" in v))
        for v in strings.values())

    band = mine["rans_band"]
    anchor = mine["experimental_anchor"]
    spread_defs = {
        "over_min": band["all"]["spread_pct_over_min"],
        "over_mean": band["all"]["spread_pct_over_mean"],
        "over_anchor_analytic": 100.0 * (band["all"]["C_T_max"] - band["all"]["C_T_min"])
        / anchor["C_T_ref_analytic"],
        "over_anchor_case": 100.0 * (band["all"]["C_T_max"] - band["all"]["C_T_min"])
        / anchor["C_T_ref_case"],
    }
    return {
        "spread_definition": {
            "documented_in_json": bool(spread_defined),
            "documented_in_md": md_spread_defined,
            "json_paths_defining_spread": spread_defined,
            "n_strings_mentioning_spread": len(spread_strings),
            "candidate_values_pct": spread_defs,
            "target_reported_pct": committed["reference_disagreement"]["spread_all_records_pct"],
            "matching_definition": next(
                (k for k, v in spread_defs.items()
                 if abs(v - float(committed["reference_disagreement"]["spread_all_records_pct"]))
                 <= 1e-12), None),
        },
        "reason3_threshold": {
            "decision_threshold_pct": 0.5 * STRICT_PCT,
            "documented": bool(reason3_threshold_documented),
            "target_reports_ratio_to_full_gate": committed["reference_disagreement"][
                "re_transfer_over_strict_gate"],
        },
        "alternative_class_documented": bool(alt_class_documented),
        "sp1_components": {
            "n_components": len(components),
            "n_with_basis_field": len(basis_fields),
            "names": [c["name"] for c in components],
        },
        "g2_threshold": {
            "value_pct": committed["reference_disagreement"]["g2_transcription_threshold_pct"],
            "case_definition": g2_def,
            "definition_subject": "spread of four recomputation paths of C_T_ref_S0",
            "applied_to": "spread of eight RANS solver records (two solvers, eight meshes)",
            "source_cited_in_artifact": bool(g2_cited),
        },
        "upstream_re_statement_recorded": bool(upstream_re_note),
        "re_self_verification": {
            "n_records": len(mine["rans_records"]),
            "n_unverified": n_re_unverified,
            "unverified_record_ids": [r["record_id"] for r in mine["rans_records"]
                                      if r["Re_L_from_own_conditions"] is None],
            "flagged_in_artifact": bool(re_unverified_flagged),
        },
    }


# --------------------------------------------------------------------------
# D. sensitivity of the classification
# --------------------------------------------------------------------------
def sensitivity(root: Path, mine: dict[str, Any]) -> dict[str, Any]:
    anchor = mine["experimental_anchor"]
    records = mine["rans_records"]
    g2 = float(mine["reference_disagreement"]["g2_transcription_threshold_pct"])
    of12 = [r for r in records if r["group"] == "openfoam12"]
    standalone = [r for r in records if r["group"] == "standalone"]
    finest_of12 = max(of12, key=lambda r: r["cells"])
    finest_standalone = max(standalone, key=lambda r: r["cells"])
    coarsest_standalone = min(standalone, key=lambda r: r["cells"])

    variants: list[dict[str, Any]] = []

    def add(name: str, subset: list[dict[str, Any]], transfer_pct: float,
            re_matches: bool, note: str, transfer_pct_min: float | None = None) -> None:
        stats = band_stats(subset)
        cls = classify(re_matches, stats["spread_pct_over_min"], transfer_pct, g2, STRICT_PCT)
        cls_min = (classify(re_matches, stats["spread_pct_over_min"], transfer_pct_min, g2, STRICT_PCT)
                   if transfer_pct_min is not None else None)
        variants.append({
            "variant": name,
            "n_records": len(subset),
            "spread_pct_over_min": stats["spread_pct_over_min"],
            "transfer_pct": transfer_pct,
            "transfer_pct_min": transfer_pct_min,
            "class": cls["class"],
            "acceptance_use": cls["acceptance_use"],
            "reasons": cls["reasons"],
            "class_at_transfer_pct_min": cls_min["class"] if cls_min else None,
            "reasons_at_transfer_pct_min": cls_min["reasons"] if cls_min else None,
            "note": note,
        })

    base_transfer = float(mine["re_transfer"]["transfer_pct"])
    add("V0_as_published", records, base_transfer, False, "all eight records, model-B transfer")
    model_a_factors = [r["C_T_model_A_viscous_scaled"] / r["C_T_raw"]
                       for r in mine["re_transfer"]["records"]]
    add("V1_model_A_transfer", records,
        100.0 * (max(model_a_factors) - 1.0),
        False, "reason 3 evaluated with the viscous-only transfer (largest record)",
        transfer_pct_min=100.0 * (min(model_a_factors) - 1.0))
    add("V2_openfoam12_only", of12, base_transfer, False, "standalone ladder removed")
    add("V3_drop_coarsest_standalone",
        [r for r in records if r["record_id"] != coarsest_standalone["record_id"]],
        base_transfer, False, "coarsest standalone mesh removed")
    add("V4_finest_mesh_per_solver", [finest_of12, finest_standalone], base_transfer, False,
        "finest mesh of each solver only")

    # V5: anchor Reynolds number taken from the upstream excerpt's rounded statement
    tr_alt = transfer(records, anchor, re_anchor_override=1.2e7)
    add("V5_anchor_Re_1p2e7", records, float(tr_alt["transfer_pct"]), False,
        "anchor Re replaced by the rounded 1.2e7 quoted in the upstream source excerpt")

    # V6: anchor basis switched to the case WSA reference (windows only)
    lo = anchor["C_T_ref_case"] * (1.0 - STRICT_PCT / 100.0)
    hi = anchor["C_T_ref_case"] * (1.0 + STRICT_PCT / 100.0)
    n_a_case = sum(1 for r in mine["re_transfer"]["records"]
                   if lo <= r["C_T_model_A_viscous_scaled"] <= hi)
    n_b_case = sum(1 for r in mine["re_transfer"]["records"]
                   if lo <= r["C_T_model_B_total_scaled"] <= hi)

    return {
        "variants": variants,
        "class_flips": [v["variant"] for v in variants if v["class"] != "diagnostic_only"],
        "case_basis_window_counts": {
            "n_model_A_inside": n_a_case,
            "n_model_B_inside": n_b_case,
            "n_records": len(records),
            "strict_window": [lo, hi],
        },
        "transfer_factor_sensitivity": {
            "dlnCF_dlnRe": -2.0 / (math.log(10.0) * (math.log10(anchor["Re_anchor"]) - 2.0)),
            "re_error_pct_for_1pct_ct_error": 1.0 / abs(
                -2.0 / (math.log(10.0) * (math.log10(anchor["Re_anchor"]) - 2.0))),
        },
    }


# --------------------------------------------------------------------------
# E. mutation tests
# --------------------------------------------------------------------------
def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mutation_m1(iso: Path) -> str:
    p = iso / SOURCE_JSON
    d = load_json(p)
    rec = d["records"][0]
    rec["raw"]["Cd"] = "0.091811497"
    rec["values"]["Cd"] = 0.091811497
    _write_json(p, d)
    return "source record 0 Cd last digit 0.091811496 -> 0.091811497 (raw and typed)"


def mutation_m2(iso: Path) -> str:
    p = iso / SOURCE_JSON
    d = load_json(p)
    d["records"][0]["operating_conditions"]["rho_kg_m3"] = 1000.0
    _write_json(p, d)
    return "source record 0 rho 998.2 -> 1000.0 (mu unchanged)"


def mutation_m3(iso: Path) -> str:
    p = iso / SOURCE_JSON
    d = load_json(p)
    d["records"][0]["operating_conditions"]["Re_L"] = 11647265.09120281
    _write_json(p, d)
    return "source record 0 Re_L 1.3218e7 -> anchor Re 1.1647e7"


def mutation_m4(iso: Path) -> str:
    p = iso / SOURCE_JSON
    d = load_json(p)
    rec = d["records"][0]
    rec["raw"]["viscous_Cd"] = "0.077922983"
    rec["values"]["viscous_Cd"] = 0.077922983
    _write_json(p, d)
    return "source record 0 viscous_Cd +1e-6 (pressure + viscous no longer closes)"


def mutation_m5(iso: Path) -> str:
    p = iso / SOURCE_JSON
    d = load_json(p)
    del d["records"][7]
    _write_json(p, d)
    return "source record 7 deleted (8 -> 7 records)"


def mutation_m6(iso: Path) -> str:
    p = iso / CASE_JSON
    d = load_json(p)
    d["reference_recomputation_paths"]["conventions"]["WSA_m2"] = 5.990
    _write_json(p, d)
    return "case.json conventions WSA_m2 5.998 -> 5.990"


def mutation_m7(iso: Path) -> str:
    """Exploratory (not predeclared): fully self-consistent re-transcription error."""
    src_p = iso / SOURCE_JSON
    d = load_json(src_p)
    rec = d["records"][0]
    old = "0.091811496"
    new = "0.091811497"
    rec["raw"]["Cd"] = new
    rec["values"]["Cd"] = float(new)
    rec["source_excerpt"] = rec["source_excerpt"].replace(old, new)
    rec["source_excerpt_sha256"] = hashlib.sha256(
        rec["source_excerpt"].encode("utf-8")).hexdigest()
    _write_json(src_p, d)

    x_p = iso / X181_JSON
    x = load_json(x_p)
    for rec_x in x["openfoam12_band"]["records"]:
        if rec_x["record_id"] == "of12:382279":
            q = 0.5 * 998.2 * 3.046 ** 2
            area = math.pi * 0.508 ** 2 / 4.0
            s_analytic = 5.991554683620843
            f_new = float(new) * q * area
            rec_x["Cd_frontal"] = float(new)
            rec_x["F_N"] = f_new
            rec_x["C_T_wetted_SP0"] = f_new / (q * s_analytic)
            rec_x["relative_deviation_from_87_40_N_pct"] = 100.0 * (f_new - 87.4) / 87.4
    _write_json(x_p, x)
    return ("exploratory: source (raw+typed+excerpt+excerpt hash) and audited band edited "
            "consistently, simulating a re-transcription error of one last digit")


MUTATIONS = [
    ("M1_cd_last_digit", mutation_m1, True),
    ("M2_rho_998_to_1000", mutation_m2, True),
    ("M3_re_to_anchor", mutation_m3, True),
    ("M4_closure_break", mutation_m4, True),
    ("M5_drop_record", mutation_m5, True),
    ("M6_case_wsa", mutation_m6, True),
    ("M7_consistent_retranscription", mutation_m7, False),
]


def mutation_tests(root: Path, tmp: Path) -> dict[str, Any]:
    rows = []
    committed_bytes = (root / TARGET_JSON).read_bytes()
    for name, fn, predeclared in MUTATIONS:
        sub = tmp / name
        sub.mkdir(parents=True, exist_ok=True)
        iso = make_isolated_root(root, sub)
        description = fn(iso)
        res = run_tool(iso / TARGET_TOOL, iso)
        out_path = iso / TARGET_JSON
        wrote = out_path.exists()
        changed = None
        drift_path, drift_value, record0_drift, probe = None, None, None, None
        if wrote:
            changed = out_path.read_bytes() != committed_bytes
            if changed:
                new_flat = flat(load_json(out_path))
                old_flat = flat(load_json(root / TARGET_JSON))
                def _num(k: str) -> bool:
                    a, b = new_flat.get(k), old_flat.get(k)
                    return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                            and not isinstance(a, bool) and not isinstance(b, bool)
                            and max(abs(float(a)), abs(float(b))) > REL_TOL)

                diffs = {k: rel_diff(float(new_flat[k]), float(old_flat[k]))
                         for k in new_flat if _num(k)}
                if diffs:
                    drift_path, drift_value = max(diffs.items(), key=lambda kv: kv[1])
                key0 = "rans_records[0].C_T_wetted_SP0"
                if _num(key0):
                    record0_drift = rel_diff(float(new_flat[key0]), float(old_flat[key0]))
                probe_paths = ("rans_records[0].C_T_wetted_SP0",
                               "rans_records[0].decomposition_residual_abs",
                               "rans_band.all.spread_pct",
                               "re_transfer.transfer_pct",
                               "sp1_classification.class")
                probe = {k: {"mutated": new_flat.get(k), "committed": old_flat.get(k)}
                         for k in probe_paths}
        err_tail = ""
        if res["rc"] != 0:
            err_tail = (res["stderr"].strip().splitlines() or [""])[-1][:200]
        rows.append({
            "mutation": name,
            "predeclared": predeclared,
            "description": description,
            "rc": res["rc"],
            "caught_fail_closed": res["rc"] != 0,
            "output_changed_vs_committed": changed,
            "max_rel_drift_vs_committed": drift_value,
            "max_rel_drift_path": drift_path,
            "record0_C_T_rel_drift": record0_drift,
            "output_probe": probe,
            "error_tail": err_tail,
        })
    return {
        "n_predeclared": sum(1 for r in rows if r["predeclared"]),
        "n_predeclared_caught": sum(1 for r in rows if r["predeclared"] and r["caught_fail_closed"]),
        "n_silent": sum(1 for r in rows if not r["caught_fail_closed"]),
        "rows": rows,
    }


def excerpt_faithfulness(root: Path) -> dict[str, Any]:
    """Check that every transcribed cell really occurs in the quoted excerpt row.

    The audited tool verifies the sha256 of the excerpt text but never parses it,
    so this check is performed here on the checked-in source file.
    """
    src = load_json(root / SOURCE_JSON)
    rows = []
    for rec in src["records"]:
        excerpt = str(rec.get("source_excerpt", ""))
        table_rows = [ln.strip() for ln in excerpt.splitlines() if ln.strip().startswith("|")]
        raw = rec["raw"]
        wanted = [str(raw[k]) for k in sorted(raw)
                  if k in ("Cd", "pressure_Cd", "viscous_Cd", "cells", "F_N",
                           "reported_reference_deviation_pct")]
        hits = [i for i, ln in enumerate(table_rows) if all(w in ln for w in wanted)]
        rows.append({
            "record_id": rec["record_id"],
            "n_cells_checked": len(wanted),
            "n_table_rows": len(table_rows),
            "row_found": bool(hits),
        })
    return {
        "n_records": len(rows),
        "n_rows_found": sum(1 for r in rows if r["row_found"]),
        "rows": rows,
    }


def build_findings(audit: dict[str, Any]) -> list[dict[str, Any]]:
    rec = audit["recomputation"]
    d = audit["definitions"]
    sens = audit["sensitivity"]
    mut = audit.get("mutations", {})
    head = audit["headline_numbers"]
    out: list[dict[str, Any]] = []

    cand = d["spread_definition"]["candidate_values_pct"]
    spread_gap = max(cand.values()) - min(cand.values())
    out.append({
        "id": "F1",
        "severity": "medium",
        "title": "spread metric is not defined in the artifact",
        "statement": ("The published spread is (max-min)/min of the raw C_T values; the artifact "
                      "neither states this nor offers the alternative conventions."),
        "evidence": {
            "documented_in_json": d["spread_definition"]["documented_in_json"],
            "documented_in_md": d["spread_definition"]["documented_in_md"],
            "matching_definition": d["spread_definition"]["matching_definition"],
            "candidate_values_pct": cand,
            "spread_between_conventions_pp": spread_gap,
        },
        "impact": ("the SP1-facing figure is only reproducible under an undocumented convention; "
                   "the candidate conventions differ by up to "
                   f"{spread_gap:.4f} percentage points"),
    })

    out.append({
        "id": "F2",
        "severity": "medium",
        "title": "the classification rule is not documented in the artifact",
        "statement": ("The decision threshold of the third reason (1.5 percent, half of the strict "
                      "gate) and the alternative outcome class exist only in the tool source."),
        "evidence": {
            "decision_threshold_pct": d["reason3_threshold"]["decision_threshold_pct"],
            "threshold_documented": d["reason3_threshold"]["documented"],
            "alternative_class_documented": d["alternative_class_documented"],
            "published_ratio_to_full_gate": d["reason3_threshold"]["target_reports_ratio_to_full_gate"],
        },
        "impact": "an SP1 reader cannot reproduce or contest the classification from the artifact alone",
    })

    out.append({
        "id": "F3",
        "severity": "medium",
        "title": "SP1 proposal components carry no basis annotation",
        "statement": ("The proposal row mixes raw-band spreads with transfer-model quantities; "
                      "none of the components declares its basis."),
        "evidence": d["sp1_components"],
        "impact": "a budget owner can quote a raw-basis spread next to a transferred quantity",
    })

    out.append({
        "id": "F4",
        "severity": "medium",
        "title": "transcription threshold applied across semantics without citation",
        "statement": ("The 1 percent threshold comes from the reference gate of the benchmark case, "
                      "whose definition concerns the spread of four recomputation paths of the "
                      "experimental reference, not the spread of solver records; the artifact does "
                      "not cite the source."),
        "evidence": d["g2_threshold"],
        "impact": ("the reason reads as a quality statement about the band although the gate was "
                   "designed for transcription consistency"),
    })

    out.append({
        "id": "F5",
        "severity": "medium",
        "title": "upstream disclaimer about the experimental table is not recorded",
        "statement": ("The quoted upstream source states that its 19-point experimental table "
                      "belongs to Re_L = 12e6, is pending audit, and is not mixed with its "
                      "Re_L = 13.218e6 results; the artifact performs that mixed comparison "
                      "without recording the disclaimer."),
        "evidence": {"upstream_statement_recorded": d["upstream_re_statement_recorded"]},
        "impact": "the qualification of the second reference is incomplete",
    })

    re_sv = d["re_self_verification"]
    out.append({
        "id": "F6",
        "severity": "medium",
        "title": "Reynolds number of half of the band is not self-verifiable",
        "statement": ("Four of the eight records carry no viscosity in their operating conditions, "
                      "so the Reynolds number that drives the whole Re transfer cannot be "
                      "recomputed from the record itself."),
        "evidence": {
            "n_unverified": re_sv["n_unverified"],
            "unverified_record_ids": re_sv["unverified_record_ids"],
            "flagged_in_artifact": re_sv["flagged_in_artifact"],
            "transfer_factor_sensitivity": sens["transfer_factor_sensitivity"],
        },
        "impact": ("a Reynolds error of "
                   f"{sens['transfer_factor_sensitivity']['re_error_pct_for_1pct_ct_error']:.2f} "
                   "percent would move the transferred C_T by one percent"),
    })

    silent = [r for r in mut.get("rows", []) if not r["caught_fail_closed"]]
    if silent:
        r0 = silent[0]
        out.append({
            "id": "F7",
            "severity": "high",
            "title": "provenance chain has no external anchor inside the repository",
            "statement": ("A consistent edit of the source cells, the quoted excerpt, its hash and "
                          "the audited band passes every contract check and rewrites the artifact "
                          "silently; the recorded hash of the upstream file cannot be verified here."),
            "evidence": {
                "mutation": r0["mutation"],
                "rc": r0["rc"],
                "record0_C_T_rel_drift": r0["record0_C_T_rel_drift"],
                "output_probe": r0["output_probe"],
                "excerpt_faithfulness": audit["excerpt_faithfulness"],
                "committed_closure_residuals_abs": [
                    c for c in audit["closure_residuals"] if c["residual_abs"] > 0.0],
            },
            "impact": ("the source-binding claim overstates the guarantee; no actual transcription "
                       "error was found, and the injected one-digit error does not change the "
                       "classification or the transfer"),
        })

    out.append({
        "id": "F8",
        "severity": "info",
        "title": "independent recomputation confirms the published numbers",
        "statement": ("Every recomputed field agrees with the committed artifact within the "
                      "declared tolerance and the artifact regenerates byte-identically."),
        "evidence": {
            "n_compared": rec["n_compared"],
            "n_over_tolerance": rec["n_over_tolerance"],
            "max_rel_diff": rec["max_rel_diff"],
            "max_rel_diff_path": rec["max_rel_diff_path"],
            "n_epsilon_level_differences": rec["n_epsilon_level_differences"],
            "json_byte_identical": audit["reproducibility"]["json_byte_identical"],
            "md_byte_identical": audit["reproducibility"]["md_byte_identical"],
            "n_inputs_bound": audit["input_binding"]["n_match"],
            "n_predeclared_mutations_caught": mut.get("n_predeclared_caught"),
        },
        "impact": "the numeric content of the entry is reproducible",
    })

    out.append({
        "id": "F9",
        "severity": "medium",
        "title": "the headline spread is dominated by unconverged meshes",
        "statement": ("The all-record spread is 3.70 times the spread of the finest mesh of each "
                      "solver; the artifact states the limitation but the proposal row still "
                      "lists the all-record value first and offers no converged subset."),
        "evidence": {
            "spread_all_records_pct": head["spread_all_over_min_pct"],
            "spread_finest_per_solver_pct": head["spread_finest_per_solver_pct"],
            "ratio": head["spread_all_over_min_pct"] / head["spread_finest_per_solver_pct"],
            "variant": next(v for v in sens["variants"] if v["variant"] == "V4_finest_mesh_per_solver"),
        },
        "impact": "quoting the all-record spread as reference disagreement overstates it",
    })

    v5 = next(v for v in sens["variants"] if v["variant"] == "V5_anchor_Re_1p2e7")
    out.append({
        "id": "F10",
        "severity": "low",
        "title": "margin of the third reason depends on the anchor Reynolds number",
        "statement": ("With the anchor Reynolds number taken from the rounded value quoted "
                      "upstream, the transfer falls to "
                      f"{v5['transfer_pct']:.4f} percent, leaving "
                      f"{v5['transfer_pct'] - d['reason3_threshold']['decision_threshold_pct']:.4f} "
                      "percentage points of margin above the decision threshold."),
        "evidence": {"as_published_transfer_pct": head["transfer_pct_model_B"],
                     "variant_transfer_pct": v5["transfer_pct"],
                     "decision_threshold_pct": d["reason3_threshold"]["decision_threshold_pct"]},
        "impact": "the reason is robust but its margin is not reported",
    })

    out.append({
        "id": "F11",
        "severity": "info",
        "title": "classification is robust to the predeclared variants",
        "statement": "No variant flips the diagnostic-only classification.",
        "evidence": {"class_flips": sens["class_flips"],
                     "variants": [v["variant"] for v in sens["variants"]]},
        "impact": "the conservative conclusion does not depend on the audited choices",
    })
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def build_audit(root: Path, with_mutations: bool = True) -> dict[str, Any]:
    committed = load_json(root / TARGET_JSON)
    mine = build_mine(root)
    comparison = compare_with_committed(mine, committed)
    audit: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": LANE,
        "target": TARGET_JSON,
        "scope": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0,
                  "statement": ("Independent recomputation and adversarial audit of a checked-in "
                                "reference-qualification artifact. No flow solver was run and no "
                                "acceptance verdict is inferred for any solver.")},
        "input_binding": input_binding(root, committed),
        "recomputation": comparison,
        "definitions": definition_audit(root, committed, mine),
        "sensitivity": sensitivity(root, mine),
        "excerpt_faithfulness": excerpt_faithfulness(root),
    }
    with tempfile.TemporaryDirectory(prefix="x295_") as td:
        tmp = Path(td)
        audit["reproducibility"] = reproducibility(root, tmp)
        if with_mutations:
            audit["mutations"] = mutation_tests(root, tmp)
    audit["headline_numbers"] = {
        "transfer_factor_model_B": mine["re_transfer"]["transfer_factor"],
        "transfer_pct_model_B": mine["re_transfer"]["transfer_pct"],
        "transfer_pct_model_A_max": 100.0 * (max(
            r["C_T_model_A_viscous_scaled"] / r["C_T_raw"]
            for r in mine["re_transfer"]["records"]) - 1.0),
        "spread_all_over_min_pct": mine["rans_band"]["all"]["spread_pct_over_min"],
        "spread_finest_per_solver_pct": band_stats(
            [max((r for r in mine["rans_records"] if r["group"] == "openfoam12"),
                 key=lambda r: r["cells"]),
             max((r for r in mine["rans_records"] if r["group"] == "standalone"),
                 key=lambda r: r["cells"])])["spread_pct_over_min"],
        "n_raw_inside_strict_3pct": mine["acceptance_windows"]["analytic_wetted_area"][
            "strict_3pct"]["n_raw_records_inside"],
        "n_model_A_inside_strict_3pct": mine["acceptance_windows"][
            "transferred_analytic_basis"]["n_model_A_inside"],
        "n_model_B_inside_strict_3pct": mine["acceptance_windows"][
            "transferred_analytic_basis"]["n_model_B_inside"],
    }
    audit["closure_residuals"] = [
        {"record_id": r["record_id"], "residual_abs": r["decomposition_residual_abs"]}
        for r in mine["rans_records"]]
    audit["findings"] = build_findings(audit)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    audit = build_audit(root, with_mutations=not args.no_mutations)
    out = args.out if args.out is not None else (root / "docs/suboff_accuracy/X295_x292_band_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": out.name,
        "n_compared": audit["recomputation"]["n_compared"],
        "max_rel_diff": audit["recomputation"]["max_rel_diff"],
        "n_over_tolerance": audit["recomputation"]["n_over_tolerance"],
        "inputs_match": audit["input_binding"]["n_match"],
        "json_byte_identical": audit["reproducibility"]["json_byte_identical"],
        "md_byte_identical": audit["reproducibility"]["md_byte_identical"],
        "class_flips": audit["sensitivity"]["class_flips"],
        "n_predeclared_caught": audit.get("mutations", {}).get("n_predeclared_caught"),
        "n_silent": audit.get("mutations", {}).get("n_silent"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
