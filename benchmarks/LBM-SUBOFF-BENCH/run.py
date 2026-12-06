#!/usr/bin/env python3
"""LBM-SUBOFF-BENCH analysis runner.

One-click reproduction of the SUBOFF bare-hull (S0 / AFF-1 configuration 1)
resistance benchmark:

  1. four-way independent recomputation of the experimental reference
     (P1 in-repo Table 14 registry, P2 markdown transcription, P3 anchor file,
     P4 cross-family reconstruction);
  2. geometry gate G1 (Cb / L-over-D / wetted area / displacement) recomputed
     from the in-repo analytic hull definition;
  3. solver comparison M1..M4 against the solver artifacts in
     ``solver_runs/`` (produced by ``solver_run.py`` on the compute node);
  4. machine verdict (PASS / FAIL) written to ``verdict.json``.

Zero hand-copy: every number is parsed from an in-repo file at run time.

    python benchmarks/LBM-SUBOFF-BENCH/run.py            # full run
    python benchmarks/LBM-SUBOFF-BENCH/run.py --refs-only
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

CASE_DIR = pathlib.Path(__file__).resolve().parent
CASE_REL = "benchmarks/LBM-SUBOFF-BENCH/case.json"
REFS_REL = "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
DOC_REL = "docs/suboff_experimental_resistance_validation_2026-08-01.md"
ANCHOR_REL = "benchmarks/anchors/lbm-suboff-tau.json"
W31_REL = "benchmarks/anchors/evidence/suboff_w31/w31_suboff_transcription_verdict.json"
DTRC_REL = "benchmarks/anchors/dtrc-suboff-1989.json"


def ittc57_cf(re_: float) -> float:
    """ITTC-1957 model-ship correlation line, C_F = 0.075/(log10 Re - 2)^2."""
    return 0.075 / (math.log10(re_) - 2.0) ** 2


def load_json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


# ───────────────────────── reference paths ─────────────────────────
def _ct_from_force(rt_n: float, v_ms: float, rho: float, wsa: float) -> float:
    return rt_n / (0.5 * rho * v_ms * v_ms * wsa)


def path_p1(case: dict, refs: dict) -> dict:
    """P1: in-repo dimensional Table 14 registry (configuration 1 rows)."""
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    rho = float(refs["assumptions"]["rho"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    out = {}
    for p in get_tow_tank_resistance_points("bare_hull"):
        v = float(p.speed_mps)
        out[f"{p.speed_knots:.2f}"] = {
            "V_ms": v,
            "RT_N": float(p.resistance_n),
            "Re": v * l_max / nu,
            "CT": _ct_from_force(float(p.resistance_n), v, rho, wsa),
            "source": f"src/tensorlbm/suboff_reference_data.py::{p.source_citation}",
        }
    return {"path": "P1", "points": out}


def path_p2(case: dict, refs: dict) -> dict:
    """P2: markdown transcription of Table 14 (family F1) parsed by regex."""
    rho = float(refs["assumptions"]["rho"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    text = (REPO / DOC_REL).read_text()
    rows = {}
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3 or "AFF-" not in cells[0]:
            continue
        cfg = cells[0]
        speeds = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cells[1])]
        forces = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cells[2])]
        if len(speeds) != len(forces):
            continue
        key = "AFF1" if "AFF-1" in cfg else ("AFF8" if "AFF-8" in cfg else None)
        if key is None:
            continue
        rows[key] = {
            "config_label": cfg,
            "speeds_kn": speeds,
            "forces_N": forces,
            "source": f"{DOC_REL} (Table 14 transcription, line {text.splitlines().index(line) + 1})",
        }
    out = {}
    for kn, rt in zip(rows["AFF1"]["speeds_kn"], rows["AFF1"]["forces_N"]):
        v = kn * float(refs["assumptions"]["kn_to_ms"])
        out[f"{kn:.2f}"] = {
            "V_ms": v,
            "RT_N": rt,
            "Re": v * l_max / nu,
            "CT": _ct_from_force(rt, v, rho, wsa),
            "source": rows["AFF1"]["source"],
        }
    return {"path": "P2", "points": out, "aff8_row": rows.get("AFF8")}


def path_p3(case: dict, refs: dict) -> dict:
    """P3: the in-repo anchor file (pre-computed C_T / C_F per point)."""
    anchor = load_json(ANCHOR_REL)
    out = {}
    for pt in anchor["anchor_points"]:
        kn = float(pt["speed_knots"])
        out[f"{kn:.2f}"] = {
            "V_ms": float(pt["speed_ms"]),
            "RT_N": float(pt["resistance_n"]),
            "Re": float(pt["Re"]),
            "CT": float(pt["C_T"]),
            "CF_ITTC57": float(pt["C_F"]["value"]),
            "configuration": pt.get("configuration"),
            "hull_type": pt.get("hull_type"),
            "source": f"{ANCHOR_REL} :: anchor_points/{pt['id']}",
        }
    return {"path": "P3", "points": out}


def path_p4(case: dict, refs: dict) -> dict:
    """P4: cross-family reconstruction.

    The bare-hull force is reconstructed from the *independent* AFF-8 family
    (refs_lock.json) divided by the appendage drag ratio adjudicated by the
    W31 cross-check (computed machine-side from its family rows).
    """
    rho = float(refs["assumptions"]["rho"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    kn2ms = float(refs["assumptions"]["kn_to_ms"])
    w31 = load_json(W31_REL)
    rows1 = w31["families"]["F1_doc"]["rows_AFF1"]
    rows8 = w31["families"]["F1_doc"]["rows_AFF8"]
    ratios = []
    for a, b in zip(rows1, rows8):
        ratios.append(float(b["rt_n"]) / float(a["rt_n"]))
    ratio_mean = sum(ratios) / len(ratios)
    # match the AFF-8 anchors of refs_lock to the AFF-1 speeds (nearest, <=0.2 %)
    aff1_points = path_p1(case, refs)["points"]
    out = {}
    for kn, p1 in aff1_points.items():
        v1 = float(p1["V_ms"])
        best = None
        for anc in refs["anchors"]:
            v8 = float(anc["V_ms"])
            dev = abs(v8 - v1) / v1 * 100.0
            if best is None or dev < best[0]:
                best = (dev, anc)
        dev, anc = best
        rt1_est = float(anc["RT_N"]) / ratio_mean
        out[kn] = {
            "V_ms": v1,
            "RT_N": rt1_est,
            "RT_N_measured": float(p1["RT_N"]),
            "Re": v1 * l_max / nu,
            "CT": _ct_from_force(rt1_est, v1, rho, wsa),
            "aff8_speed_mismatch_pct": dev,
            "appendage_ratio_mean": ratio_mean,
            "appendage_ratio_min": min(ratios),
            "appendage_ratio_max": max(ratios),
            "source": (
                f"refs_lock.json AFF-8 anchor (V={anc['V_ms']} m/s, RT={anc['RT_N']} N) "
                f"/ appendage ratio from {W31_REL}"
            ),
        }
    return {"path": "P4", "points": out}


# ───────────────────────── geometry gate ─────────────────────────
def geometry_gate(case: dict, refs: dict) -> dict:
    """G1: Cb / L-over-D / WSA / displacement, analytic vs experimental."""
    import numpy as np
    from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile
    from tensorlbm.suboff_wallmodel_les_runner import analytic_bare_hull_area

    t1 = refs["S1_Table1_verbatim"]
    l_max = float(t1["Lmax_m"])
    d_max = float(t1["Dmax_m"])
    wsa_exp = float(t1["WSA_m2"])
    disp_exp = float(t1["displacement_m3"])
    dtrc = load_json(DTRC_REL)
    c4 = next(c for c in dtrc["criteria"] if c["id"] == "C4_geometry_gate")["detail"]
    cb_nominal = float(c4["Cb_nominal"])
    ld_recorded = float(c4["L_over_D_recorded"])

    cfg = SuboffConfig()
    r_over_l = float(cfg.r_over_l)
    xi = np.linspace(0.0, 1.0, 200001)
    r_norm = np.asarray(suboff_radius_profile(xi), dtype=np.float64)
    r = r_norm * r_over_l  # r/L
    dx = l_max / (len(xi) - 1)
    disp = float(np.sum(np.pi * (r * l_max) ** 2) * dx)
    a_mid = math.pi * d_max**2 / 4.0
    cb_analytic = disp / (a_mid * l_max)
    wsa_analytic = float(analytic_bare_hull_area(l_max))
    ld_analytic = l_max / d_max

    bands = case["metrics"]["geometry_gate_G1"]["bands_pct"]
    rows = {
        "Cb": {
            "analytic": cb_analytic,
            "experimental": cb_nominal,
            "dev_pct": 100.0 * (cb_analytic - cb_nominal) / cb_nominal,
            "band_pct": bands["Cb"],
        },
        "L_over_D": {
            "analytic": ld_analytic,
            "experimental": ld_recorded,
            "dev_pct": 100.0 * (ld_analytic - ld_recorded) / ld_recorded,
            "band_pct": bands["L_over_D"],
        },
        "WSA_m2": {
            "analytic": wsa_analytic,
            "experimental": wsa_exp,
            "dev_pct": 100.0 * (wsa_analytic - wsa_exp) / wsa_exp,
            "band_pct": bands["WSA"],
        },
        "displacement_m3": {
            "analytic": disp,
            "experimental": disp_exp,
            "dev_pct": 100.0 * (disp - disp_exp) / disp_exp,
            "band_pct": bands["displacement"],
        },
    }
    for r_ in rows.values():
        r_["pass"] = abs(r_["dev_pct"]) <= r_["band_pct"]
    return {
        "gate": "G1",
        "r_over_l": r_over_l,
        "rows": rows,
        "pass": all(r_["pass"] for r_ in rows.values()),
        "sources": {
            "analytic_hull": "src/tensorlbm/suboff_cad.py (SuboffConfig.r_over_l, suboff_radius_profile)",
            "analytic_wsa": "src/tensorlbm/suboff_wallmodel_les_runner.py::analytic_bare_hull_area",
            "experimental": f"{REFS_REL}::S1_Table1_verbatim",
            "nominal_Cb_and_LD": f"{DTRC_REL}::criteria[C4_geometry_gate]",
        },
    }


# ───────────────────────── solver side ─────────────────────────
def collect_solver_runs(case: dict, refs: dict) -> list[dict]:
    out = []
    rundir = CASE_DIR / "solver_runs"
    if not rundir.exists():
        return out
    declared = {r_["id"] for grp in ("primary", "diagnostics") for r_ in case["runs"][grp]}
    for path in sorted(rundir.glob("*.json")):
        blob = json.loads(path.read_text())
        if "result" not in blob or "benchmark_meta" not in blob:
            continue
        if blob["benchmark_meta"].get("run_id") not in declared:
            continue  # not a declared run (e.g. a diagnostic probe) -> never adjudicated
        out.append({"file": str(path.relative_to(REPO)), "blob": blob})
    return out


def compare(case: dict, refs: dict, runs: list[dict], p1: dict) -> dict:
    thresholds = case["predeclared_thresholds"]
    rho = float(refs["assumptions"]["rho"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    kn2ms = float(refs["assumptions"]["kn_to_ms"])

    declared = {a["id"]: a for a in case["anchors"]}
    primary_ids = {r["id"]: r for r in case["runs"]["primary"]}

    rows = []
    for item in runs:
        meta = item["blob"]["benchmark_meta"]
        res = item["blob"]["result"]
        run_id = meta["run_id"]
        spec = primary_ids.get(run_id)
        role = "primary" if spec else "diagnostic"
        variant = None
        for grp in ("primary", "diagnostics"):
            for spec_ in case["runs"][grp]:
                if spec_["id"] == run_id:
                    variant = spec_.get("variant")
        kn = float(meta["anchor_speed_kn"])
        ref = p1["points"].get(f"{kn:.2f}")
        ct_sim = float(res["Ct_cv"])
        ct_fric = float(res["Ct_fric"])
        ct_wall = float(res["Ct_wall_total"])
        station = res.get("drag_stationarity", {})
        yplus = res.get("wall_stress_applicability", {})

        # --- independent recomputation of the post-warmup averaging window ---
        # NOTE: the runner's own summary averages over the WHOLE ct_time_series
        # (including the pre-warmup transient) even though its comment says
        # "window: post-warmup samples".  The pre-declared convention (and the
        # 2026-10-10 campaign prereg) is the post-warmup mean, so it is
        # recomputed here from the raw series.
        series = item["blob"].get("ct_time_series") or []
        warm = int(meta.get("window_start_steps", meta["warmup_steps"]))
        post = [e for e in series if float(e["step"]) > warm]
        pre = [e for e in series if float(e["step"]) <= warm]

        def _mean(seq, key):
            return (sum(float(e[key]) for e in seq) / len(seq)) if seq else None

        ct_cv_post = _mean(post, "ct_cv")
        ct_fric_post = _mean(post, "ct_fric")
        ct_wall_post = _mean(post, "ct_wall_total")
        station_post = None
        if post:
            try:
                from tensorlbm.force_convergence import assess_force_stationarity

                station_post = assess_force_stationarity(
                    [float(e["ct_cv"]) for e in post],
                    block_size=max(1, len(post) // 8),
                )
            except Exception:
                station_post = None
        if station_post is not None:
            import dataclasses

            _sd = (
                dataclasses.asdict(station_post)
                if dataclasses.is_dataclass(station_post)
                else (
                    dict(station_post)
                    if isinstance(station_post, dict)
                    else {
                        k: getattr(station_post, k, None)
                        for k in (
                            "sample_count",
                            "mean",
                            "linear_trend_pct",
                            "half_mean_drift_pct",
                            "relative_range_pct",
                            "standard_error_pct",
                            "confidence95_half_width_pct",
                            "dominant_period_steps",
                        )
                    }
                )
            )
            station_post = {
                k: _sd.get(k)
                for k in (
                    "sample_count",
                    "mean",
                    "linear_trend_pct",
                    "half_mean_drift_pct",
                    "relative_range_pct",
                    "standard_error_pct",
                    "confidence95_half_width_pct",
                    "dominant_period_steps",
                )
            }

        # grid geometry is taken from the artifact itself (robust to case.json edits)
        r_over_l = SuboffConfig_r_over_l()
        hull_len_lu = float(
            meta.get("hull_length_lu", case["grids"][meta["grid"]]["hull_length_lu"])
        )
        dom_w = float(meta["grid_shape"][1])
        d_hull_lu = 2.0 * r_over_l * hull_len_lu
        beta = d_hull_lu / dom_w
        f_block = 1.0 / (1.0 - beta) ** 2

        row = {
            "run_id": run_id,
            "role": role,
            "variant": variant,
            "anchor": meta["anchor"],
            "grid": meta["grid"],
            "grid_shape": meta["grid_shape"],
            "speed_kn": kn,
            "V_ms": meta["anchor_speed_mps"],
            "Re_anchor": meta["re_anchor"],
            "Re_resolved": meta["resolved_reynolds"],
            "steps": meta["steps"],
            "warmup_steps": meta["warmup_steps"],
            "wall_clock_s": meta["wall_clock_s"],
            "Ct_sim_cv": ct_sim,
            "Ct_sim_cv_post_warmup": ct_cv_post,
            "Ct_sim_wall_traction": ct_wall,
            "Ct_sim_wall_traction_post_warmup": ct_wall_post,
            "Ct_fric_sim": ct_fric,
            "Ct_fric_sim_post_warmup": ct_fric_post,
            "averaging_window": {
                "n_samples_total": len(series),
                "n_samples_post_warmup": len(post),
                "n_samples_pre_warmup": len(pre),
                "warmup_steps": warm,
                "window_start_steps": warm,
                "runner_mean_covers": "whole series (documented as post-warmup - defect)",
            },
            "stationarity_post_warmup": station_post,
            "runner_vs_recomputed_mean_pct": (
                100.0 * (ct_sim - ct_cv_post) / ct_cv_post if ct_cv_post else None
            ),
            "reference_area_lu2": res.get("reference_area"),
            "observer_difference_pct": res.get("observer_difference_pct"),
            "max_limited_fraction": res.get("maximum_positivity_limited_fraction"),
            "finite": res.get("finite"),
            "diverged_at_step": res.get("diverged_at_step"),
            "stationarity": {
                k: station.get(k)
                for k in (
                    "sample_count",
                    "mean",
                    "linear_trend_pct",
                    "half_mean_drift_pct",
                    "relative_range_pct",
                    "standard_error_pct",
                    "confidence95_half_width_pct",
                    "dominant_period_steps",
                )
            },
            "y_plus": {
                k: yplus.get(k)
                for k in ("y_plus_min", "y_plus_mean", "y_plus_max", "maximum_rejected_fraction")
            },
            "blockage": {
                "beta": beta,
                "factor_simple": f_block,
                "D_hull_lu": d_hull_lu,
                "domain_width_lu": dom_w,
                "hull_length_lu": hull_len_lu,
            },
            "source_file": item["file"],
        }
        ct_sim_primary = ct_cv_post if ct_cv_post is not None else ct_sim
        ct_fric_primary = ct_fric_post if ct_fric_post is not None else ct_fric
        row["Ct_sim_primary"] = ct_sim_primary
        row["Ct_sim_primary_definition"] = (
            "control-volume observer, mean over the post-warmup samples "
            "(independent recomputation from the raw ct_time_series)"
        )
        if ref is not None:
            ct_ref = float(ref["CT"])
            err = 100.0 * (ct_sim_primary - ct_ref) / ct_ref
            ct_inf = ct_sim_primary / f_block
            err_block = 100.0 * (ct_inf - ct_ref) / ct_ref
            cf_ittc = ittc57_cf(float(ref["Re"]))
            one_plus_k = (ct_sim_primary / ct_fric_primary) if ct_fric_primary else None
            ct_hybrid = cf_ittc * one_plus_k if one_plus_k else None
            row.update(
                {
                    "CT_ref_S0": ct_ref,
                    "CT_ref_S0_source": ref["source"],
                    "RT_ref_N": ref["RT_N"],
                    "CF_ITTC57_at_anchor": cf_ittc,
                    "err_pct_M1": err,
                    "err_pct_M1_blockage_corrected": err_block,
                    "M1_pass_5pct": abs(err) <= thresholds["M1_pass_pct"],
                    "M1_hard_gate_15pct": abs(err) <= thresholds["M1_hard_gate_pct"],
                    "M1_strict_3pct": abs(err) < thresholds["M1_strict_band_pct"],
                    "friction_share_sim": (ct_fric_primary / ct_sim_primary)
                    if ct_sim_primary
                    else None,
                    "friction_share_ref": cf_ittc / ct_ref,
                    "one_plus_k_LBM": one_plus_k,
                    "one_plus_k_ref": ct_ref / cf_ittc,
                    "CT_hybrid_M4": ct_hybrid,
                    "err_pct_M4_hybrid": (100.0 * (ct_hybrid - ct_ref) / ct_ref)
                    if ct_hybrid
                    else None,
                    "fric_over_ITTC_anchor": (ct_fric_primary / cf_ittc) if cf_ittc else None,
                }
            )
        rows.append(row)
    rows.sort(key=lambda r_: (r_["role"] != "primary", r_["run_id"]))
    return rows


def SuboffConfig_r_over_l() -> float:
    from tensorlbm.suboff_cad import SuboffConfig

    return float(SuboffConfig().r_over_l)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs-only", action="store_true")
    ap.add_argument("--out-dir", default=str(CASE_DIR))
    args = ap.parse_args()

    case = load_json(CASE_REL)
    refs = load_json(REFS_REL)

    p1 = path_p1(case, refs)
    p2 = path_p2(case, refs)
    p3 = path_p3(case, refs)
    p4 = path_p4(case, refs)
    paths = {p["path"]: p for p in (p1, p2, p3, p4)}

    # ── G2: pairwise spread of the four reference paths at the declared anchors
    spread_rows = []
    for spec in case["anchors"]:
        kn = f"{float(spec['speed_kn']):.2f}"
        vals = {
            name: paths[name]["points"][kn]["CT"] for name in paths if kn in paths[name]["points"]
        }
        if len(vals) < 2:
            continue
        base = vals["P1"]
        spread_rows.append(
            {
                "anchor": spec["id"],
                "speed_kn": float(spec["speed_kn"]),
                "CT_by_path": vals,
                "max_rel_spread_pct": 100.0 * (max(vals.values()) - min(vals.values())) / base,
                "max_rel_spread_vs_P1_pct": {k: 100.0 * (v - base) / base for k, v in vals.items()},
            }
        )
    g2_thr = case["predeclared_thresholds"]["G2_reference_spread_pct"]
    g2_pass = all(r["max_rel_spread_pct"] <= g2_thr for r in spread_rows) if spread_rows else False

    geom = geometry_gate(case, refs)
    runs = collect_solver_runs(case, refs)
    rows = [] if args.refs_only else compare(case, refs, runs, p1)

    thresholds = case["predeclared_thresholds"]
    primary_rows = [r_ for r_ in rows if r_["role"] == "primary"]
    diag_rows = [r_ for r_ in rows if r_["role"] == "diagnostic"]

    m1_pass_count = sum(1 for r_ in primary_rows if r_.get("M1_pass_5pct"))
    m1_hard = sum(1 for r_ in primary_rows if r_.get("M1_hard_gate_15pct"))
    m2_ok = None
    if len(primary_rows) >= 2:
        seq = [r_["Ct_sim_primary"] for r_ in primary_rows]
        m2_ok = all(b <= a + 1e-12 for a, b in zip(seq, seq[1:]))

    def _trend(r_):
        st = r_.get("stationarity_post_warmup") or r_.get("stationarity") or {}
        return st.get("linear_trend_pct")

    # --- affordability of the repository-recommended configuration ---------------
    # measured throughput of the runs that did execute -> cost of the recommended
    # grid (400x200x200, L=200 lu, >= 5 flow-throughs) on this CPU-only cluster.
    affordability = None
    perf = []
    for r_ in rows:
        steps = float(r_["steps"])
        cells = float(r_["grid_shape"][0] * r_["grid_shape"][1] * r_["grid_shape"][2])
        if steps > 0 and r_["wall_clock_s"]:
            perf.append(
                {
                    "run_id": r_["run_id"],
                    "cells": cells,
                    "steps": steps,
                    "s_per_step": float(r_["wall_clock_s"]) / steps,
                    "cell_steps_per_s": cells * steps / float(r_["wall_clock_s"]),
                }
            )
    if perf:
        best = max(perf, key=lambda d: d["cell_steps_per_s"])
        rec_cells = 400.0 * 200.0 * 200.0
        rec_steps = 5.0 * (400.0 / float(case["solver_config"]["lattice_speed"]))
        rec_s = rec_cells / best["cells"] * best["s_per_step"] * rec_steps
        affordability = {
            "measured_throughput_cell_steps_per_s": best["cell_steps_per_s"],
            "measured_on_run": best["run_id"],
            "recommended_grid": "400x200x200 with hull length 200 lu (>= 24 cells across the diameter, campaign grid)",
            "recommended_flow_throughs": 5,
            "recommended_steps": rec_steps,
            "estimated_wall_clock_h_on_this_cluster": rec_s / 3600.0,
            "estimated_core_hours_8_threads": rec_s * 8.0 / 3600.0,
            "note": (
                "throughput measured on the 8-thread cluster job; the recommended configuration is "
                "affordable only with a GPU or a much faster kernel - this is why the verdict of this "
                "case is declared for the affordable configuration"
            ),
        }

    not_converged = [
        r_["run_id"] for r_ in rows if (_trend(r_) is not None and abs(float(_trend(r_))) > 2.0)
    ]
    non_finite = [r_["run_id"] for r_ in rows if not r_["finite"]]

    overall_pass = bool(primary_rows) and m1_pass_count >= 2 and geom["pass"] and g2_pass

    results = {
        "schema": "lbm-suboff-bench/results/v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "case_id": case["case_id"],
        "mission_id": case["mission_id"],
        "anchor_slug": case["anchor_slug"],
        "hull_configuration": case["hull_configuration"],
        "conventions": {
            "rho_kg_m3": float(refs["assumptions"]["rho"]),
            "nu_m2_s": float(refs["assumptions"]["nu_Re_reporting"]),
            "kn_to_ms": float(refs["assumptions"]["kn_to_ms"]),
            "WSA_m2": float(refs["S1_Table1_verbatim"]["WSA_m2"]),
            "L_max_m": float(refs["S1_Table1_verbatim"]["Lmax_m"]),
            "C_T_definition": "C_T = R_T / (0.5 rho V^2 S_wetted)",
        },
        "reference_recomputation": {
            "paths": {
                name: {"points": p["points"], "source": p["points"][list(p["points"])[0]]["source"]}
                for name, p in paths.items()
            },
            "G2_spread_rows": spread_rows,
            "G2_max_spread_pct": max(
                (r_["max_rel_spread_pct"] for r_ in spread_rows), default=None
            ),
            "G2_pass": g2_pass,
            "G2_threshold_pct": g2_thr,
        },
        "geometry_gate": geom,
        "solver_runs": rows,
        "affordability": affordability,
        "primary_runs": primary_rows,
        "diagnostic_runs": diag_rows,
        "n_solver_runs": len(rows),
        "notes": [
            "The runner's own 'reference_error_pct' field uses its built-in ct_reference = 0.003667, "
            "which is the AFF-8 (full hull) anchor-1 value; it is NOT used here. Every error in this "
            "file is computed against the AFF-1 (bare hull) reference recomputed in this file.",
        ],
    }

    verdict = {
        "schema": "lbm-suboff-bench/verdict/v1",
        "generated_utc": results["generated_utc"],
        "case_id": case["case_id"],
        "anchor_slug": case["anchor_slug"],
        "mission_id": case["mission_id"],
        "overall": "PASS" if overall_pass else "FAIL",
        "decision_rule": case["decision"]["decision_rule"],
        "criteria": {
            "G1_geometry": {
                "pass": geom["pass"],
                "detail": {
                    k: {"dev_pct": v["dev_pct"], "band_pct": v["band_pct"], "pass": v["pass"]}
                    for k, v in geom["rows"].items()
                },
            },
            "G2_reference_spread": {
                "pass": g2_pass,
                "max_spread_pct": results["reference_recomputation"]["G2_max_spread_pct"],
                "threshold_pct": g2_thr,
            },
            "M1_primary_anchor_error": {
                "rule": f"|err_pct| <= {thresholds['M1_pass_pct']} % at >= 2 of 3 declared anchors",
                "n_anchors": len(primary_rows),
                "n_pass": m1_pass_count,
                "n_within_hard_gate_15pct": m1_hard,
                "pass": overall_pass and m1_pass_count >= 2,
                "per_anchor": [
                    {
                        "run_id": r_["run_id"],
                        "anchor": r_["anchor"],
                        "CT_sim": r_["Ct_sim_primary"],
                        "CT_ref_S0": r_["CT_ref_S0"],
                        "err_pct": r_["err_pct_M1"],
                        "err_pct_blockage_corrected": r_["err_pct_M1_blockage_corrected"],
                        "pass_5pct": r_["M1_pass_5pct"],
                        "within_15pct_hard_gate": r_["M1_hard_gate_15pct"],
                        "strict_3pct": r_["M1_strict_3pct"],
                    }
                    for r_ in primary_rows
                ],
            },
            "M2_monotonicity": {
                "rule": "C_T_sim non-increasing with Re",
                "pass": m2_ok,
                "sequence": [r_["Ct_sim_primary"] for r_ in primary_rows],
            },
            "M3_friction_share": {
                "role": "diagnostic",
                "per_anchor": [
                    {
                        "run_id": r_["run_id"],
                        "friction_share_sim": r_.get("friction_share_sim"),
                        "friction_share_ref": r_.get("friction_share_ref"),
                    }
                    for r_ in rows
                ],
            },
            "M4_hybrid_transfer": {
                "role": "diagnostic",
                "per_anchor": [
                    {
                        "run_id": r_["run_id"],
                        "CT_hybrid": r_.get("CT_hybrid_M4"),
                        "err_pct": r_.get("err_pct_M4_hybrid"),
                    }
                    for r_ in rows
                ],
            },
        },
        "honest_flags": {
            "not_converged_runs": not_converged,
            "non_finite_runs": non_finite,
            "n_solver_runs": len(rows),
            "anchor_grade": "TRANSCRIBED-SECONDARY (grade C) - the experimental table is an in-repo "
            "second-hand transcription; agreement may only be claimed against it",
            "blocking_issue": None
            if overall_pass
            else "M1 primary metric not met (see per-anchor table)",
        },
        "explicit_answers": {
            "is_error_below_3pct": {
                "per_anchor": {r_["run_id"]: bool(r_.get("M1_strict_3pct")) for r_ in rows},
                "all_below_3pct": bool(rows) and all(bool(r_.get("M1_strict_3pct")) for r_ in rows),
                "statement": "the strict 3 % band is answered per anchor in criteria.M1_primary_anchor_error",
            },
        },
    }

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    (out_dir / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
    print(
        json.dumps(
            {
                "overall": verdict["overall"],
                "G1": geom["pass"],
                "G2": g2_pass,
                "M1_pass": m1_pass_count,
                "n_primary": len(primary_rows),
                "max_ref_spread_pct": results["reference_recomputation"]["G2_max_spread_pct"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
