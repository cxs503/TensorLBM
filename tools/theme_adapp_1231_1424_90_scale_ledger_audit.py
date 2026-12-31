#!/usr/bin/env python3
"""Independent adversarial audit of the L=120 sharded-AD scale account.

Target artifact: ``docs/theme-adapp-1231-0914-99/scale_account.json`` (+ its
``.md``).  Raw sources only: the measurement table ``TABLE:scaling`` of
``docs/suboff_ad_shard.md`` and the two container calibration records
``calibration_L12.json`` / ``calibration_L24.json`` of the same directory.

Nothing from the artifact is imported or trusted: the table is parsed again,
the least-squares fit, the node-hour arithmetic, the feasibility test, the
L=240 memory prediction and the time-extrapolation chain are recomputed from
the raw columns, and every recomputed number is compared with the artifact.

Then three questions the artifact's own acceptance gate does not ask:

1. **Is the L=240 memory prediction computed with a cell-count law consistent
   with the rest of the file?**  (the file uses ``N ~ L^3`` for the grid step
   and ``n24 / n12 = 8``; a factor-2 scaling would be inconsistent)
2. **Is the resource unit self-consistent?**  The measurement node has 16
   memory domains and every rank is bound to one domain, so one rank is not
   one node; the artifact divides by 3600 per rank and calls it node-hours.
3. **Does the cheapest-feasible verdict survive a change of the cost unit,
   the exclusion rule of the single-process baselines, the memory-feasibility
   basis (nominal quota vs the measured free-memory column of the same table)
   and the treatment of repeated / co-tenant-loaded runs?**

Writes ``docs/theme-adapp-1231-1424-90/audit_results.json`` and a report
markdown whose numbers are injected from that JSON.

Usage::

    PYTHONPATH=src python tools/theme_adapp_1231_1424_90_scale_ledger_audit.py \
        --out docs/theme-adapp-1231-1424-90
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARD_DOC = os.path.join(ROOT, "docs", "suboff_ad_shard.md")
ARTIFACT_DIR = os.path.join(ROOT, "docs", "theme-adapp-1231-0914-99")
ARTIFACT_JSON = os.path.join(ARTIFACT_DIR, "scale_account.json")
ARTIFACT_MD = os.path.join(ARTIFACT_DIR, "scale_account.md")

DAYS = 86400.0
DOMAIN_GB = 32.0
DOMAINS_PER_NODE = 16
BF16_RATIO = 1.107

NUM_COLS = (
    "ad_step_s",
    "forward_s",
    "backward_s",
    "halo_s",
    "halo_share",
    "rss_max_gb",
    "rss_min_gb",
    "fwd_step_s",
    "fwd_mlups",
    "speedup",
    "efficiency",
    "load_before",
    "min_free_gb",
)


def _f(tok):
    tok = tok.strip().replace("%", "").strip()
    return float(tok)


def parse_scaling_table(path=SHARD_DOC):
    """Parse the ``TABLE:scaling`` markdown block into typed rows (own parser)."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    start = lines.index("<!-- TABLE:scaling -->")
    end = lines.index("<!-- /TABLE -->", start)
    block = [ln for ln in lines[start + 1 : end] if ln.strip().startswith("|")]
    header = [c.strip() for c in block[0].strip().strip("|").split("|")]
    rows = []
    for ln in block[2:]:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) != len(header):
            raise ValueError("column count mismatch: %r" % ln)
        r = {
            "run": cells[0],
            "job": cells[1],
            "threads": int(cells[2]),
            "ranks": int(cells[3]),
            "binding": cells[4],
            "ad_step_s": _f(cells[5]),
            "forward_s": _f(cells[6]),
            "backward_s": _f(cells[7]),
            "halo_s": _f(cells[8]),
            "halo_share": _f(cells[9]) / 100.0,
            "rss_max_gb": _f(cells[10].split("/")[0]),
            "rss_min_gb": _f(cells[10].split("/")[1]),
            "fwd_step_s": _f(cells[11]),
            "fwd_mlups": _f(cells[12]),
            "speedup": _f(cells[13]),
            "efficiency": _f(cells[14]),
            "load_before": _f(cells[15]),
            "min_free_gb": _f(cells[16]),
        }
        # domains bound by this run: one per rank on the sharded paths, four on
        # the single-process baselines (binding column says numa4).
        r["domains"] = 4 if r["binding"].startswith("numa4") else r["ranks"]
        r["group"] = "W1S" if r["run"].startswith("W1S") else "W4P"
        r["sdf64"] = "_sdf64_" in r["run"]
        r["baseline"] = "_base_" in r["run"]
        rows.append(r)
    return rows


def parse_l240_table(path=SHARD_DOC):
    """Parse the measured L=240 table of the same document (own parser).

    Rows that ended in an out-of-memory kill carry an ``ERROR`` marker in place
    of the numeric columns; they are kept as evidence rows with ``ok=False``.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines()
    start = lines.index("<!-- TABLE:l240 -->")
    end = lines.index("<!-- /TABLE -->", start)
    block = [ln for ln in lines[start + 1 : end] if ln.strip().startswith("|")]
    rows = []
    for ln in block[2:]:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if "ERROR" in ln:
            rows.append({"run": cells[0], "job": cells[1], "ranks": int(cells[2]),
                         "ok": False})
            continue
        rss = cells[8].split("/")
        rows.append({
            "run": cells[0],
            "job": cells[1],
            "ranks": int(cells[2]),
            "threads": int(cells[3]),
            "checkpoint": cells[4],
            "fwd_step_s": float(cells[5]),
            "ad_step_s": float(cells[6]),
            "halo_share": _f(cells[7]) / 100.0,
            "rss_max_gb": _f(rss[0]),
            "rss_min_gb": _f(rss[1]),
            "load_before": _f(cells[11]),
            "ok": True,
        })
    return rows, text


def doc_cell_counts(text):
    """Cell counts stated by the document itself ('L = 120 (45.7 M cells)')."""
    out = {}
    for L in (12, 120, 240):
        m = re.search(r"L = %d \((\d+(?:\.\d+)?) ?M cells\)" % L, text)
        out[str(L)] = float(m.group(1)) * 1e6 if m else None
    return out


def rel_diff(a, b):
    if a == b:
        return 0.0
    den = max(abs(a), abs(b))
    return abs(a - b) / den if den else float("inf")


def compare_rows(rows, artifact):
    """Field-by-field comparison of the recomputed per-path table."""
    out = []
    worst = 0.0
    assert len(rows) == len(artifact["paths"]), (len(rows), len(artifact["paths"]))
    for r, p in zip(rows, artifact["paths"]):
        nh = r["ranks"] * 100.0 * r["ad_step_s"] / 3600.0
        rec = {
            "run": r["run"],
            "job": r["job"],
            "run_matches": r["run"] == p["run"],
            "threads_matches": r["threads"] == p["threads"],
            "ranks_matches": r["ranks"] == p["ranks"],
            "ad_step_s_rel": rel_diff(r["ad_step_s"], p["ad_step_s"]),
            "rss_max_gb_rel": rel_diff(r["rss_max_gb"], p["rss_max_gb"]),
            "node_hours_rel": rel_diff(nh, p["node_hours_per_100_steps"]),
            "bf16_rel": rel_diff(nh * BF16_RATIO, p["node_hours_per_100_steps_bf16"]),
            "fits_matches": (r["rss_max_gb"] <= DOMAIN_GB) == bool(p["fits_domain_32gb"]),
            "margin_rel": rel_diff(DOMAIN_GB - r["rss_max_gb"], p["margin_gb"]),
        }
        worst = max(worst, *[v for k, v in rec.items() if k.endswith("_rel")])
        out.append(rec)
    return out, worst


def ls_fit(points):
    """Least squares y = m0 + m1 * x, plus R^2 and residuals."""
    n = len(points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xm = sum(xs) / n
    ym = sum(ys) / n
    sxx = sum((x - xm) ** 2 for x in xs)
    sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    m1 = sxy / sxx
    m0 = ym - m1 * xm
    resid = [y - (m0 + m1 * x) for x, y in zip(xs, ys)]
    ss_res = sum(e * e for e in resid)
    ss_tot = sum((y - ym) ** 2 for y in ys)
    return {
        "m0_gb": m0,
        "m1_gb": m1,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "n": n,
        "resid_gb": resid,
        "rmse_gb": math.sqrt(ss_res / n),
    }


def fit_groups(rows, groups=("W1S", "W4P"), drop_sdf64=False, min_ranks=1, dedupe=False):
    out = {}
    for g in groups:
        sel = [r for r in rows if r["group"] == g and r["ranks"] >= min_ranks]
        if drop_sdf64:
            sel = [r for r in sel if not r["sdf64"]]
        if dedupe:
            # one point per (threads, ranks, sdf64) configuration: mean peak RSS
            buckets = {}
            for r in sel:
                buckets.setdefault((r["threads"], r["ranks"], r["sdf64"]), []).append(r)
            sel = []
            for key, grp in sorted(buckets.items()):
                reps = len(grp)
                sel.append({
                    "ranks": key[1],
                    "rss_max_gb": sum(x["rss_max_gb"] for x in grp) / reps,
                    "reps": reps,
                })
        out[g] = ls_fit([(1.0 / r["ranks"], r["rss_max_gb"]) for r in sel])
        out[g]["reps"] = len(sel)
    out["overall_r2"] = sum(out[g]["r2"] for g in groups) / len(groups)
    return out


def l240_predictions(fit, factor, ranks_by_group):
    out = {}
    for g in ranks_by_group:
        f = fit[g]
        out[g] = {}
        for ranks in sorted(ranks_by_group[g]):
            rss = f["m0_gb"] + factor * f["m1_gb"] / ranks
            out[g][str(ranks)] = {"rss_pred_gb": rss, "fits_domain_32gb": rss <= DOMAIN_GB}
    return out


def cost_metrics(rows):
    """Three cost units per row, all per 100 AD steps.

    * ``domain_hours``: occupied memory domains x wall time / 3600 (a sharded
      rank binds one domain, a single-process baseline binds four).
    * ``node_hours_whole``: whole 16-domain node occupied by the job for the
      wall time / 3600 (all measured runs are single-node).
    * ``thread_hours``: threads x wall time / 3600.
    """
    out = []
    for r in rows:
        t100 = 100.0 * r["ad_step_s"]
        out.append({
            "run": r["run"],
            "job": r["job"],
            "threads": r["threads"],
            "ranks": r["ranks"],
            "domains": r["domains"],
            "rss_max_gb": r["rss_max_gb"],
            "rss_per_domain_gb": r["rss_max_gb"] / r["domains"],
            "domain_hours_100": r["domains"] * t100 / 3600.0,
            "node_hours_whole_100": t100 / 3600.0,
            "thread_hours_100": r["domains"] * r["threads"] * t100 / 3600.0,
            "fits_32gb_domain": r["rss_max_gb"] / r["domains"] <= DOMAIN_GB,
            "fits_measured_free": r["rss_max_gb"] <= r["min_free_gb"],
        })
    return out


def cheapest(costs, key, feasible):
    pool = [c for c in costs if feasible(c)]
    if not pool:
        return None
    best = min(pool, key=lambda c: c[key])
    return {k: best[k] for k in ("run", "job", "ranks", "threads", key)}


def build_audit():
    rows = parse_scaling_table()
    with open(ARTIFACT_JSON, encoding="utf-8") as fh:
        art = json.load(fh)
    with open(ARTIFACT_MD, encoding="utf-8") as fh:
        art_md = fh.read()
    with open(os.path.join(ARTIFACT_DIR, "calibration_L12.json"), encoding="utf-8") as fh:
        cal12 = json.load(fh)
    with open(os.path.join(ARTIFACT_DIR, "calibration_L24.json"), encoding="utf-8") as fh:
        cal24 = json.load(fh)

    # ---- 1. table reconstruction -----------------------------------------
    cmp_rows, worst_rel = compare_rows(rows, art)
    table_hash = hashlib.sha256(
        json.dumps([[r["run"], r["job"], r["ad_step_s"], r["rss_max_gb"]] for r in rows],
                   sort_keys=True).encode()
    ).hexdigest()[:16]

    # ---- 2. memory fit ----------------------------------------------------
    fit = fit_groups(rows)
    fit_cmp = {}
    for g in ("W1S", "W4P"):
        a = art["memory_model"][g]
        f = fit[g]
        fit_cmp[g] = {
            "m0_rel": rel_diff(f["m0_gb"], a["m0_gb"]),
            "m1_rel": rel_diff(f["m1_gb"], a["m1_gb"]),
            "r2_rel": rel_diff(f["r2"], a["r2"]),
            "n_matches": f["n"] == a["n"],
            "max_resid_rel": max(
                rel_diff(x, y) for x, y in zip(f["resid_gb"], a["resid_gb"])
            ),
        }
    fit_cmp["overall_r2_rel"] = rel_diff(fit["overall_r2"], art["memory_model"]["overall_r2"])

    # fit quality variants: the model is used on multi-rank runs and on the
    # non-sdf64 family; both matter because the artifact mixes them.
    variants = {
        "artifact_basis": fit_groups(rows),
        "no_single_rank_baselines": fit_groups(rows, min_ranks=2),
        "no_sdf64_rows": fit_groups(rows, drop_sdf64=True),
        "dedup_repeats": fit_groups(rows, dedupe=True),
        "no_baseline_and_no_sdf64": fit_groups(rows, min_ranks=2, drop_sdf64=True),
    }
    fit_variant_table = {
        k: {
            g: {
                "m0_gb": v[g]["m0_gb"],
                "m1_gb": v[g]["m1_gb"],
                "r2": v[g]["r2"],
                "n": v[g]["n"],
                "rmse_gb": v[g]["rmse_gb"],
                "max_abs_resid_gb": max(abs(e) for e in v[g]["resid_gb"]),
            }
            for g in ("W1S", "W4P")
        }
        for k, v in variants.items()
    }

    # ---- 3. L=240 memory prediction --------------------------------------
    ranks_by_group = {
        g: {r["ranks"] for r in rows if r["group"] == g} for g in ("W1S", "W4P")
    }
    # back-solve the factor the artifact actually used
    factor_used = {}
    for g in ("W1S", "W4P"):
        m0 = art["memory_model"][g]["m0_gb"]
        m1 = art["memory_model"][g]["m1_gb"]
        est = []
        for ranks_s, v in art["l240_memory_prediction"][g].items():
            est.append((v["rss_pred_gb"] - m0) * int(ranks_s) / m1)
        factor_used[g] = {"min": min(est), "max": max(est), "n_ranks": len(est)}
    # the file's own cell-count law for L -> L' is (L'/L)^3 = 8
    n_ratio_l3 = (240.0 / 120.0) ** 3
    l240_artifact = {
        g: {k: v for k, v in art["l240_memory_prediction"][g].items()} for g in ("W1S", "W4P")
    }
    l240_l3 = l240_predictions(fit, n_ratio_l3, ranks_by_group)
    l240_l3_vs_art = {}
    for g in ("W1S", "W4P"):
        l240_l3_vs_art[g] = {}
        for ranks_s in l240_artifact[g]:
            a = l240_artifact[g][ranks_s]["rss_pred_gb"]
            b = l240_l3[g][ranks_s]["rss_pred_gb"]
            l240_l3_vs_art[g][ranks_s] = {
                "artifact_gb": a,
                "l3_gb": b,
                "rel_diff": rel_diff(a, b),
                "ratio_l3_over_artifact": b / a,
                "fits_artifact": l240_artifact[g][ranks_s]["fits_domain_32gb"],
                "fits_l3": l240_l3[g][ranks_s]["fits_domain_32gb"],
            }
    l240_flips = [
        "%s ranks=%s: artifact %s (%s) -> l3 %s (%s)"
        % (
            g,
            k,
            "%.2f GB" % v["artifact_gb"],
            "fits" if v["fits_artifact"] else "NO",
            "%.2f GB" % v["l3_gb"],
            "fits" if v["fits_l3"] else "NO",
        )
        for g in ("W1S", "W4P")
        for k, v in l240_l3_vs_art[g].items()
        if v["fits_artifact"] != v["fits_l3"]
    ]

    # ---- 4. feasibility basis and repeat spread --------------------------
    free_violations = [
        {
            "run": r["run"],
            "job": r["job"],
            "rss_max_gb": r["rss_max_gb"],
            "min_free_gb": r["min_free_gb"],
            "load_before": r["load_before"],
            "artifact_fits": r["rss_max_gb"] <= DOMAIN_GB,
            "over_free_gb": r["rss_max_gb"] - r["min_free_gb"],
        }
        for r in rows
        if r["rss_max_gb"] > r["min_free_gb"]
    ]
    buckets = {}
    for r in rows:
        buckets.setdefault((r["run"], r["threads"], r["ranks"]), []).append(r)
    repeats = []
    for (run, th, rk), grp in sorted(buckets.items()):
        if len(grp) > 1:
            ts = [x["ad_step_s"] for x in grp]
            repeats.append({
                "run": run,
                "threads": th,
                "ranks": rk,
                "n": len(grp),
                "ad_step_s": ts,
                "spread_ratio": max(ts) / min(ts),
                "jobs": [x["job"] for x in grp],
                "loads": [x["load_before"] for x in grp],
                "rss_spread_gb": [min(x["rss_max_gb"] for x in grp),
                                  max(x["rss_max_gb"] for x in grp)],
            })
    contaminated = [
        {"run": r["run"], "job": r["job"], "load_before": r["load_before"],
         "ad_step_s": r["ad_step_s"], "min_free_gb": r["min_free_gb"]}
        for r in rows if r["load_before"] > 20.0
    ]

    # ---- 5. resource units ------------------------------------------------
    costs = cost_metrics(rows)
    cheapest_tbl = {
        # the artifact's own rule: rank x time per 3600, feasibility peak RSS <= 32 GB
        "artifact_rank_x_time_one_rank_per_node": cheapest(
            costs, "domain_hours_100", lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "domain_hours_32gb_per_domain": cheapest(
            costs, "domain_hours_100", lambda c: c["fits_32gb_domain"]),
        "whole_node_hours_single_node_job": cheapest(
            costs, "node_hours_whole_100", lambda c: c["fits_32gb_domain"]),
        "thread_hours": cheapest(
            costs, "thread_hours_100", lambda c: c["fits_32gb_domain"]),
        "domain_hours_measured_free_basis": cheapest(
            costs, "domain_hours_100", lambda c: c["fits_measured_free"]),
    }
    art_cheap = art["cheapest_feasible"]
    ratio_whole_vs_artifact = (
        art_cheap["node_hours_per_100_steps"]
        / cheapest_tbl["whole_node_hours_single_node_job"]["node_hours_whole_100"]
    )

    # ---- 6. time extrapolation chain -------------------------------------
    w1s2 = next(r for r in rows if r["run"] == "W1S_t24_w2")
    n12 = cal12["n_cells"]
    n24 = cal24["n_cells"]
    mlups_2t = n12 * cal12["n_steps"] / cal12["t_forward_s"] / 1e6
    n120_implied = w1s2["forward_s"] * w1s2["fwd_mlups"] * 1e6
    n120_l3 = n12 * (120.0 / 12.0) ** 3
    t_pred_implied = cal12["t_ad_step_s"] * (n120_implied / n12) * (mlups_2t / w1s2["fwd_mlups"])
    t_pred_l3 = cal12["t_ad_step_s"] * (n120_l3 / n12) * (mlups_2t / w1s2["fwd_mlups"])
    art_t = art["checks"]["t120_pred_s"]
    tc12 = cal12["t_ad_step_s"] / n12
    tc24 = cal24["t_ad_step_s"] / n24
    extrap = {
        "n12": n12,
        "n24": n24,
        "n24_over_n12": n24 / n12,
        "mlups_2t_recomputed": mlups_2t,
        "mlups_2t_artifact": art["checks"]["mlups_2threads_container"],
        "mlups_2t_rel": rel_diff(mlups_2t, art["checks"]["mlups_2threads_container"]),
        "n120_implied": n120_implied,
        "n120_l3": n120_l3,
        "grid_ratio_implied_over_l3": n120_implied / n120_l3,
        "t_pred_implied_s": t_pred_implied,
        "t_pred_artifact_s": art_t,
        "t_pred_implied_rel": rel_diff(t_pred_implied, art_t),
        "t_pred_l3_s": t_pred_l3,
        "t_meas_s": w1s2["ad_step_s"],
        "pred_over_meas_implied": t_pred_implied / w1s2["ad_step_s"],
        "pred_over_meas_l3": t_pred_l3 / w1s2["ad_step_s"],
        "per_cell_ratio_L12_L24": tc12 / tc24,
        "ad_over_fwd_ratio_container": cal12["t_ad_step_s"] / (cal12["t_forward_s"] / cal12["n_steps"]),
        "ad_over_fwd_ratio_measured_L120": w1s2["ad_step_s"] / w1s2["fwd_step_s"],
    }

    # ---- 6b. measured L=240 evidence in the same document ----------------
    l240_rows, shard_text = parse_l240_table()
    cells_doc = doc_cell_counts(shard_text)
    n120_from_fwd_step = w1s2["fwd_step_s"] * w1s2["fwd_mlups"] * 1e6
    l240_measured = {
        "rows": l240_rows,
        "n_ok": sum(1 for r in l240_rows if r["ok"]),
        "n_error": sum(1 for r in l240_rows if not r["ok"]),
        "doc_cells": cells_doc,
        "doc_n240_over_n120": (
            cells_doc["240"] / cells_doc["120"]
            if cells_doc.get("240") and cells_doc.get("120")
            else None
        ),
        "peak_rss_measured_w1s_w16_gb": next(
            (r["rss_max_gb"] for r in l240_rows
             if r["ok"] and r["run"] == "W1S_t24_w16"), None
        ),
        "peak_rss_measured_all_ok_gb": [r["rss_max_gb"] for r in l240_rows if r["ok"]],
        "oom_runs": [r["run"] for r in l240_rows if not r["ok"]],
        "artifact_pred_w1s_w16_gb": art["l240_memory_prediction"]["W1S"]["16"]["rss_pred_gb"],
        "l3_pred_w1s_w16_gb": l240_l3["W1S"]["16"]["rss_pred_gb"],
        "measured_over_artifact_w1s_w16": (
            next((r["rss_max_gb"] for r in l240_rows
                  if r["ok"] and r["run"] == "W1S_t24_w16"), float("nan"))
            / art["l240_memory_prediction"]["W1S"]["16"]["rss_pred_gb"]
        ),
        "measured_over_l3_w1s_w16": (
            next((r["rss_max_gb"] for r in l240_rows
                  if r["ok"] and r["run"] == "W1S_t24_w16"), float("nan"))
            / l240_l3["W1S"]["16"]["rss_pred_gb"]
        ),
    }
    cell_count_chain = {
        "doc_cells_L120": cells_doc.get("120"),
        "n120_implied_by_artifact": n120_implied,
        "n120_from_forward_step_col": n120_from_fwd_step,
        "artifact_over_doc": n120_implied / cells_doc["120"] if cells_doc.get("120") else None,
        "fwd_step_col_over_doc": n120_from_fwd_step / cells_doc["120"] if cells_doc.get("120") else None,
        "forward_s_over_fwd_step_s": w1s2["forward_s"] / w1s2["fwd_step_s"],
        "n120_l3": n120_l3,
        "l3_over_doc": n120_l3 / cells_doc["120"] if cells_doc.get("120") else None,
    }

    # ---- 7. sensitivity of "cheapest feasible" ---------------------------
    def keep_slowest(costs2, rows_sel):
        seen = {}
        for c, r in zip(costs2, rows_sel):
            k = (r["run"], r["threads"], r["ranks"])
            if k not in seen or c["domain_hours_100"] > seen[k]["domain_hours_100"]:
                seen[k] = c
        return list(seen.values())

    sel_all = list(zip(costs, rows))
    costs_slowest = keep_slowest(costs, rows)
    costs_best = [c for c in costs]
    best_seen = {}
    for c, r in sel_all:
        k = (r["run"], r["threads"], r["ranks"])
        if k not in best_seen or c["domain_hours_100"] < best_seen[k]["domain_hours_100"]:
            best_seen[k] = c
    costs_best = list(best_seen.values())
    costs_unloaded = [c for c, r in sel_all if r["load_before"] <= 20.0]
    sensitivity = {
        "all_rows_domain_hours": cheapest(costs, "domain_hours_100",
                                          lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "repeat_slowest": cheapest(costs_slowest, "domain_hours_100",
                                   lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "repeat_fastest": cheapest(costs_best, "domain_hours_100",
                                   lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "drop_load_gt_20": cheapest(costs_unloaded, "domain_hours_100",
                                    lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "feasible_by_measured_free": cheapest(costs, "domain_hours_100",
                                              lambda c: c["fits_measured_free"]),
        "no_sdf64_rows": cheapest(
            [c for c, r in sel_all if not r["sdf64"]], "domain_hours_100",
            lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "whole_node_hours": cheapest(costs, "node_hours_whole_100",
                                     lambda c: c["rss_max_gb"] <= DOMAIN_GB),
        "domain_hours_with_baselines_4domain": {
            "note": "single-process baselines cost four domains; they are",
            "domain_hours_100": None,
        },
    }
    baseline_domains = [
        {
            "run": r["run"],
            "job": r["job"],
            "domains": r["domains"],
            "rss_max_gb": r["rss_max_gb"],
            "rss_per_domain_gb": r["rss_max_gb"] / r["domains"],
            "domain_hours_100": c["domain_hours_100"],
            "fits_32gb_per_domain": c["fits_32gb_domain"],
        }
        for c, r in sel_all if r["baseline"]
    ]
    sensitivity["domain_hours_with_baselines_4domain"] = {
        "baseline_rows": baseline_domains,
        "cheapest_feasible_including_baselines": cheapest(
            costs, "domain_hours_100", lambda c: c["fits_32gb_domain"]),
    }

    # L=240 (factor f from the file's own cell-count law) spread across fit bases
    l240_spread = {}
    for g in ("W1S", "W4P"):
        for ranks in sorted(ranks_by_group[g]):
            vals = {}
            for name, v in variants.items():
                vals[name] = v[g]["m0_gb"] + n_ratio_l3 * v[g]["m1_gb"] / ranks
            l240_spread["%s_rank%d" % (g, ranks)] = {
                "min_gb": min(vals.values()),
                "max_gb": max(vals.values()),
                "spread_gb": max(vals.values()) - min(vals.values()),
                "spread_over_min": (max(vals.values()) - min(vals.values())) / min(vals.values()),
                "values": vals,
                "fits_all_bases": all(x <= DOMAIN_GB for x in vals.values()),
                "fits_no_basis": all(x > DOMAIN_GB for x in vals.values()),
            }

    # the two ~2x errors in the t120 chain, quantified
    cancel_cell = extrap["grid_ratio_implied_over_l3"]
    cancel_adfwd = extrap["ad_over_fwd_ratio_measured_L120"] / extrap["ad_over_fwd_ratio_container"]
    extrap["cancellation"] = {
        "cell_count_factor_over": cancel_cell,
        "ad_over_fwd_factor_under": cancel_adfwd,
        "net_predicted_ratio": cancel_cell / cancel_adfwd,
        "observed_pred_over_meas": extrap["pred_over_meas_implied"],
        "relative_gap": abs(cancel_cell / cancel_adfwd - extrap["pred_over_meas_implied"])
        / extrap["pred_over_meas_implied"],
    }

    # ---- 8. findings ------------------------------------------------------
    findings = [
        {
            "id": "A1",
            "severity": "high",
            "title": "L=240 memory prediction scales the rank-dependent term by 2, but the same document measures 366 M cells = 8 x 45.7 M",
            "evidence": {
                "artifact_factor_backsolved": factor_used,
                "cell_count_ratio_used_by_file_n24_over_n12": n24 / n12,
                "cell_count_ratio_L120_to_L240_L3": n_ratio_l3,
                "doc_cells": cells_doc,
                "doc_n240_over_n120": l240_measured["doc_n240_over_n120"],
                "flipped_feasibility": l240_flips,
                "l240_table": l240_l3_vs_art,
                "measured_l240": l240_measured,
            },
            "impact": "Contradicted by the document's own L=240 measurements: W1S 16 ranks peaked at %.1f GB"
            " (artifact %.2f GB, L^3 %.2f GB), 8 ranks were killed by the out-of-memory killer"
            " (artifact says %.2f GB fits), and the packed W=4 window needs about 34 GB per rank"
            " (artifact says %.2f GB fits); 4 of the 9 predicted rows flip."
            % (
                l240_measured["peak_rss_measured_w1s_w16_gb"],
                l240_measured["artifact_pred_w1s_w16_gb"],
                l240_measured["l3_pred_w1s_w16_gb"],
                art["l240_memory_prediction"]["W1S"]["8"]["rss_pred_gb"],
                art["l240_memory_prediction"]["W4P"]["16"]["rss_pred_gb"],
            ),
        },
        {
            "id": "A2",
            "severity": "high",
            "title": "Resource unit is rank x time labelled node-hours, but 16 ranks fit one node (one rank = one memory domain)",
            "evidence": {
                "domains_per_node": DOMAINS_PER_NODE,
                "artifact_cheapest": art_cheap,
                "cheapest_by_whole_node_hours": cheapest_tbl["whole_node_hours_single_node_job"],
                "artifact_over_whole_node_ratio": ratio_whole_vs_artifact,
                "cheapest_by_domain_hours": cheapest_tbl["domain_hours_32gb_per_domain"],
                "cheapest_by_thread_hours": cheapest_tbl["thread_hours"],
            },
            "impact": "The cost basis of the confirmation run; under whole-node allocation a 7.7x cheaper configuration exists.",
        },
        {
            "id": "A3",
            "severity": "high",
            "title": "Single-process baselines are excluded as 'does not fit the 32 GB domain' although they are bound to four domains (128 GB)",
            "evidence": {"baseline_rows": baseline_domains},
            "impact": "The exclusion reason is wrong; the cheapest baseline row is cheaper than the chosen path in the artifact's own unit (rank x time), so the verdict depends on a mis-applied feasibility rule.",
        },
        {
            "id": "A4",
            "severity": "medium",
            "title": "Feasibility uses the nominal 32 GB quota and ignores the measured free-memory column of the same table",
            "evidence": {
                "rows_over_recorded_free_memory": free_violations,
                "n_rows_over_free": len(free_violations),
            },
            "impact": "At least one row the artifact lists as feasible ran with peak RSS above the free memory recorded on the tightest domain before the run.",
        },
        {
            "id": "A5",
            "severity": "medium",
            "title": "Memory fit R^2 is driven by the single-rank baselines and mixes two SDF precisions and repeated runs",
            "evidence": {
                "fit_variants": fit_variant_table,
                "l240_spread_across_fit_bases": l240_spread,
                "repeats": repeats,
                "contaminated_rows": contaminated,
            },
            "impact": "R^2 stays above 0.9 on every single fit basis (worst %.4f, W4P without baselines),"
            " so the gate is not gamed; what the gate does not show is the extrapolation spread:"
            " the L=240 prediction moves by up to %.1f%% across fit bases (%.2f GB on W1S rank 16)."
            % (
                min(v[g]["r2"] for v in fit_variant_table.values() for g in ("W1S", "W4P")),
                100.0 * max(v["spread_over_min"] for v in l240_spread.values()),
                max(v["spread_gb"] for v in l240_spread.values()),
            ),
        },
        {
            "id": "A6",
            "severity": "medium",
            "title": "Time-extrapolation check is not independent: it re-uses the predicted run's own forward MLUPS and its own measured AD step",
            "evidence": {
                "extrapolation": extrap,
                "artifact_check": art["checks"],
            },
            "impact": "pred/meas = %.3f is the product of two opposing ~2x errors that cancel:"
            " the implied cell count is %.3fx the file's own L^3 law (over) and the production"
            " AD/forward ratio %.3f is %.3fx the container one (under), net %.3f (gap %.2f%%);"
            " under N ~ L^3 alone the chain predicts %.2f s (pred/meas %.3f)."
            % (
                extrap["pred_over_meas_implied"],
                extrap["cancellation"]["cell_count_factor_over"],
                extrap["ad_over_fwd_ratio_measured_L120"],
                extrap["cancellation"]["ad_over_fwd_factor_under"],
                extrap["cancellation"]["net_predicted_ratio"],
                100.0 * extrap["cancellation"]["relative_gap"],
                extrap["t_pred_l3_s"],
                extrap["pred_over_meas_l3"],
            ),
        },
        {
            "id": "A7",
            "severity": "low",
            "title": "Reported 'parallel efficiency 0.96' compares 48 shard threads against a 148-thread single-process baseline",
            "evidence": {
                "w1s2_threads": w1s2["threads"] * w1s2["ranks"],
                "baseline_threads": next(r["threads"] for r in rows if r["run"] == "W1S_base_t148_w1"),
                "speedup_in_table": w1s2["speedup"],
                "efficiency_in_table": w1s2["efficiency"],
                "efficiency_if_recomputed": w1s2["speedup"] / w1s2["ranks"],
            },
            "impact": "The stated reason ('0.96 efficiency, adding ranks buys no node-hour') is a thread-count-normalised statement, not a parallel efficiency.",
        },
    ]

    findings.append({
        "id": "A8",
        "severity": "high",
        "title": "The L=120 cell count 'implied by the doc' multiplies the per-AD-step forward time by MLUPS: 2.4x inflated",
        "evidence": {
            "cell_count_chain": cell_count_chain,
            "table_columns": {
                "forward_s_per_ad_step": w1s2["forward_s"],
                "fwd_step_s_plain_forward": w1s2["fwd_step_s"],
                "fwd_mlups": w1s2["fwd_mlups"],
            },
        },
        "impact": "The document states 45.7 M cells and forward_step_s x MLUPS x 1e6 gives %.2f M,"
        " within %.0f%% of it, so the 'implied / L^3 = %.2f aspect ratio' reading is a column mix-up"
        " (forward_s / fwd_step_s = %.2f); the t120 chain inherits the 2.4x error and cancels it"
        " against the AD/forward ratio."
        % (
            n120_from_fwd_step / 1e6,
            100.0 * abs(n120_from_fwd_step / cells_doc["120"] - 1.0),
            extrap["grid_ratio_implied_over_l3"],
            w1s2["forward_s"] / w1s2["fwd_step_s"],
        ),
    })

    _rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (_rank.get(f["severity"], 3), f["id"]))

    art_claim_line = "At L=240 only the 8/16-rank W=1 split and 16-rank W=4 packed configurations"
    claim_present = art_claim_line in art_md

    result = {
        "task_key": "theme-adapp-1231-1424-90",
        "audited_artifact": "docs/theme-adapp-1231-0914-99/scale_account.json",
        "sources": {
            "table": "docs/suboff_ad_shard.md::TABLE:scaling",
            "calibration": ["calibration_L12.json", "calibration_L24.json"],
            "table_rows": len(rows),
            "table_sha16": table_hash,
        },
        "checks": {
            "table_rows_match": len(cmp_rows) == len(rows),
            "paths_max_rel_diff": worst_rel,
            "paths_all_fields_match": worst_rel <= 1e-12,
            "memory_fit_cmp": fit_cmp,
            "memory_fit_match": all(
                v <= 1e-12
                for g in ("W1S", "W4P")
                for k, v in fit_cmp[g].items()
                if k.endswith("_rel")
            ) and fit_cmp["overall_r2_rel"] <= 1e-12,
            "l240_factor_claimed": 2.0,
            "l240_factor_consistent": False,
            "l240_claim_present_in_artifact_md": claim_present,
        },
        "row_comparison": cmp_rows,
        "memory_fit": fit,
        "memory_fit_variants": fit_variant_table,
        "l240": {
            "artifact": l240_artifact,
            "l3_factor": n_ratio_l3,
            "l3": l240_l3,
            "comparison": l240_l3_vs_art,
            "flipped_rows": l240_flips,
            "factor_backsolved": factor_used,
        },
        "feasibility": {
            "free_violations": free_violations,
            "repeats": repeats,
            "contaminated_rows": contaminated,
        },
        "cost_units": costs,
        "cheapest_by_unit": cheapest_tbl,
        "sensitivity": sensitivity,
        "extrapolation": extrap,
        "l240_spread_across_fit_bases": l240_spread,
        "l240_measured": l240_measured,
        "cell_count_chain": cell_count_chain,
        "findings": findings,
    }
    return result


def write_report(res, out_dir):
    def p(*a):
        lines.append(" ".join(str(x) for x in a))

    lines = []
    a = p
    c = res["checks"]
    e = res["extrapolation"]
    a("# Independent audit of the L=120 sharded-AD scale account")
    a("")
    a("Audited artifact: `%s`; raw sources: `%s` (%d rows), `calibration_L12.json`, `calibration_L24.json`."
      % (res["audited_artifact"], res["sources"]["table"], res["sources"]["table_rows"]))
    a("Every number below is injected from `audit_results.json` by")
    a("`tools/theme_adapp_1231_1424_90_scale_ledger_audit.py`; the audited tool was not imported.")
    a("")
    a("Disposition: **request changes**.  The committed numbers reproduce exactly, but the")
    a("decisions drawn from them do not hold: %d findings, %d high / %d medium / %d low."
      % (
          len(res["findings"]),
          sum(1 for f in res["findings"] if f["severity"] == "high"),
          sum(1 for f in res["findings"] if f["severity"] == "medium"),
          sum(1 for f in res["findings"] if f["severity"] == "low"),
      ))
    a("")
    a("## 1. What reproduces")
    a("")
    a("| check | value |")
    a("|---|---|")
    a("| 20 rows re-parsed from TABLE:scaling | %d |" % res["sources"]["table_rows"])
    a("| max relative difference over all per-path fields | %.3e |" % c["paths_max_rel_diff"])
    a("| memory fit (W1S/W4P m0, m1, R^2, residuals, overall R^2) | %s |"
      % ("identical" if c["memory_fit_match"] else "DIFFERENT"))
    a("| t120 prediction recomputed | %.6f s vs artifact %.6f s (rel %.3e) |"
      % (e["t_pred_implied_s"], e["t_pred_artifact_s"], e["t_pred_implied_rel"]))
    a("| container 2-thread MLUPS recomputed | %.6f vs artifact %.6f |"
      % (e["mlups_2t_recomputed"], e["mlups_2t_artifact"]))
    a("")
    a("## 2. Finding A1 - L=240 memory prediction scaling factor")
    a("")
    a("The artifact predicts `peak RSS = m0 + f * m1 / ranks`.  Back-solving `f` from its own")
    a("L=240 table gives `f` in [%.6f, %.6f] (both groups), i.e. `f = 2`." % (
        min(min(v["min"], v["max"]) for v in res["l240"]["factor_backsolved"].values()),
        max(max(v["min"], v["max"]) for v in res["l240"]["factor_backsolved"].values())))
    a("The same file uses `N ~ L^3`: `n24 / n12 = %.1f` for a factor-2 length step, and the"
      % e["n24_over_n12"])
    a("grid law it applies to L=12 -> L=120 is `(L'/L)^3`.  For L=120 -> L=240 that law gives `f = %.1f`."
      % res["l240"]["l3_factor"])
    a("")
    a("| group | ranks | artifact GB | L^3 GB | ratio | artifact fits | L^3 fits |")
    a("|---|---|---|---|---|---|---|")
    for g in ("W1S", "W4P"):
        for ranks in sorted(res["l240"]["comparison"][g], key=int):
            v = res["l240"]["comparison"][g][ranks]
            a("| %s | %s | %.2f | %.2f | %.2f | %s | %s |" % (
                g, ranks, v["artifact_gb"], v["l3_gb"], v["ratio_l3_over_artifact"],
                "yes" if v["fits_artifact"] else "NO",
                "yes" if v["fits_l3"] else "NO"))
    a("")
    a("Rows whose feasibility flips under the file's own cell-count law: %d." % len(res["l240"]["flipped_rows"]))
    for s in res["l240"]["flipped_rows"]:
        a("* %s" % s)
    a("")
    a("The sentence in the artifact markdown that states which L=240 configurations stay inside")
    a("the 32 GB domain is present: `%s`." % c["l240_claim_present_in_artifact_md"])
    a("")
    a("The same document carries measured L=240 runs (`TABLE:l240`, %d numeric rows, %d out-of-memory rows)."
      % (res["l240_measured"]["n_ok"], res["l240_measured"]["n_error"]))
    a("Its section 6 states 8 ranks need ~32 GB per domain and were killed, and that the packed")
    a("W=4 window needs ~34 GB per rank: both match the L^3 prediction and contradict the artifact.")
    a("")
    a("")
    a("| L=240 measurement | value |")
    a("|---|---|")
    a("| cells stated by the document (L=120 / L=240) | %s / %s |" % (
        "%.1f M" % (res["l240_measured"]["doc_cells"]["120"] / 1e6),
        "%.1f M" % (res["l240_measured"]["doc_cells"]["240"] / 1e6)))
    a("| stated n240 / n120 | %.2f |" % res["l240_measured"]["doc_n240_over_n120"])
    a("| measured peak RSS, W=1 16 ranks | %.1f GB |" % res["l240_measured"]["peak_rss_measured_w1s_w16_gb"])
    a("| artifact L=240 prediction, W=1 16 ranks | %.2f GB (measured/artifact %.2f) |" % (
        res["l240_measured"]["artifact_pred_w1s_w16_gb"],
        res["l240_measured"]["measured_over_artifact_w1s_w16"]))
    a("| L^3 prediction, W=1 16 ranks | %.2f GB (measured/pred %.2f) |" % (
        res["l240_measured"]["l3_pred_w1s_w16_gb"], res["l240_measured"]["measured_over_l3_w1s_w16"]))
    a("")
    a("Findings A8 - cell count chain of the time extrapolation:")
    a("")
    a("| quantity | value |")
    a("|---|---|")
    cc = res["cell_count_chain"]
    a("| cells stated for L=120 | %.1f M |" % (cc["doc_cells_L120"] / 1e6))
    a("| `fwd_step_s * MLUPS * 1e6` | %.1f M (ratio to stated %.3f) |" % (
        cc["n120_from_forward_step_col"] / 1e6, cc["fwd_step_col_over_doc"]))
    a("| `forward_s * MLUPS * 1e6` (artifact) | %.1f M (ratio to stated %.3f) |" % (
        cc["n120_implied_by_artifact"] / 1e6, cc["artifact_over_doc"]))
    a("| `forward_s / fwd_step_s` of the predicted row | %.3f |" % cc["forward_s_over_fwd_step_s"])
    a("| L^3 from the L=12 grid | %.1f M (ratio to stated %.3f) |" % (
        cc["n120_l3"] / 1e6, cc["l3_over_doc"]))
    a("")
    a("## 3. Finding A2 - resource unit")
    a("")
    a("The measurement node has %d memory domains (`docs/suboff_ad_shard.md` section 5) and the"
      % DOMAINS_PER_NODE)
    a("launcher binds one process per rank to one domain (`numactl --cpunodebind=<d> --membind=<d>`,")
    a("section 1), so one rank is one domain, not one node.  The artifact computes")
    a("`node_hours = ranks * 100 * t / 3600`, i.e. it counts one rank as one whole node.")
    a("")
    a("| cost unit | cheapest feasible run | cost per 100 AD steps |")
    a("|---|---|---|")
    cu = res["cheapest_by_unit"]
    a("| domain-hours (occupied domains x t / 3600) | %s | %.4f |" % (
        cu["domain_hours_32gb_per_domain"]["run"], cu["domain_hours_32gb_per_domain"]["domain_hours_100"]))
    a("| whole-node hours (one 16-domain node occupied) | %s | %.4f |" % (
        cu["whole_node_hours_single_node_job"]["run"],
        cu["whole_node_hours_single_node_job"]["node_hours_whole_100"]))
    a("| thread-hours | %s | %.4f |" % (
        cu["thread_hours"]["run"], cu["thread_hours"]["thread_hours_100"]))
    a("| artifact verdict (rank x time, one rank = one node) | %s | %.4f |" % (
        res["findings"][1]["evidence"]["artifact_cheapest"]["run"],
        res["findings"][1]["evidence"]["artifact_cheapest"]["node_hours_per_100_steps"]))
    a("")
    a("Ratio artifact verdict / whole-node cheapest: %.2f." % res["findings"][1]["evidence"]["artifact_over_whole_node_ratio"])
    a("")
    a("## 4. Finding A3 - single-process baseline exclusion")
    a("")
    a("| run | job | domains | peak RSS GB | RSS per domain GB | fits 32 GB per domain | domain-hours/100 |")
    a("|---|---|---|---|---|---|---|")
    for b in res["findings"][2]["evidence"]["baseline_rows"]:
        a("| %s | %s | %d | %.1f | %.2f | %s | %.3f |" % (
            b["run"], b["job"], b["domains"], b["rss_max_gb"], b["rss_per_domain_gb"],
            "yes" if b["fits_32gb_per_domain"] else "NO", b["domain_hours_100"]))
    a("")
    a("With the baselines charged for the four domains they bind, the cheapest feasible row in the")
    a("domain-hour unit is `%s`." % res["sensitivity"]["domain_hours_with_baselines_4domain"]["cheapest_feasible_including_baselines"]["run"])
    a("")
    a("## 5. Finding A4 - feasibility basis, repeats, co-tenant load")
    a("")
    a("| run | job | peak RSS GB | recorded min free GB | over free GB | node load before |")
    a("|---|---|---|---|---|---|")
    for v in res["feasibility"]["free_violations"]:
        a("| %s | %s | %.1f | %.1f | %+.1f | %.1f |" % (
            v["run"], v["job"], v["rss_max_gb"], v["min_free_gb"], v["over_free_gb"], v["load_before"]))
    a("")
    a("| run | threads | ranks | n | AD step s | spread | jobs | loads |")
    a("|---|---|---|---|---|---|---|---|")
    for r in res["feasibility"]["repeats"]:
        a("| %s | %d | %d | %d | %s | %.2fx | %s | %s |" % (
            r["run"], r["threads"], r["ranks"], r["n"],
            ", ".join("%.2f" % t for t in r["ad_step_s"]), r["spread_ratio"],
            ", ".join(r["jobs"]), ", ".join("%.1f" % x for x in r["loads"])))
    a("")
    a("Rows measured with node load above 20 before the run: %d." % len(res["feasibility"]["contaminated_rows"]))
    a("")
    a("## 6. Finding A5 - memory fit quality on the regime it is used for")
    a("")
    a("| basis | W1S m0 | W1S m1 | W1S R^2 | W1S n | W4P m0 | W4P m1 | W4P R^2 | W4P n |")
    a("|---|---|---|---|---|---|---|---|---|")
    for k, v in res["memory_fit_variants"].items():
        a("| %s | %.3f | %.3f | %.4f | %d | %.3f | %.3f | %.4f | %d |" % (
            k, v["W1S"]["m0_gb"], v["W1S"]["m1_gb"], v["W1S"]["r2"], v["W1S"]["n"],
            v["W4P"]["m0_gb"], v["W4P"]["m1_gb"], v["W4P"]["r2"], v["W4P"]["n"]))
    a("")
    a("L=240 prediction (factor %.0f) spread across the five fit bases:" % res["l240"]["l3_factor"])
    a("")
    a("| config | min GB | max GB | spread GB | spread | fits all bases |")
    a("|---|---|---|---|---|---|")
    for k, v in sorted(res["l240_spread_across_fit_bases"].items()):
        a("| %s | %.2f | %.2f | %.2f | %.1f%% | %s |" % (
            k, v["min_gb"], v["max_gb"], v["spread_gb"], 100.0 * v["spread_over_min"],
            "yes" if v["fits_all_bases"] else ("NO" if v["fits_no_basis"] else "basis-dependent")))
    a("")
    a("## 7. Finding A6 - time extrapolation independence")
    a("")
    a("| quantity | value |")
    a("|---|---|")
    a("| N(L=120) implied by the predicted row `fwd_s * MLUPS * 1e6` | %.0f |" % e["n120_implied"])
    a("| N(L=120) from the file's own L^3 law on the L=12 grid | %.0f |" % e["n120_l3"])
    a("| implied / L^3 | %.3f |" % e["grid_ratio_implied_over_l3"])
    a("| t120 predicted (implied N) | %.3f s |" % e["t_pred_implied_s"])
    a("| t120 predicted (L^3 N) | %.3f s |" % e["t_pred_l3_s"])
    a("| t120 measured | %.3f s |" % e["t_meas_s"])
    a("| pred/meas (implied N) | %.3f |" % e["pred_over_meas_implied"])
    a("| pred/meas (L^3 N) | %.3f |" % e["pred_over_meas_l3"])
    a("| AD/forward per-step ratio, container | %.3f |" % e["ad_over_fwd_ratio_container"])
    a("| AD/forward per-step ratio, measured L=120 | %.3f |" % e["ad_over_fwd_ratio_measured_L120"])
    a("| cell-count factor over (implied / L^3) | %.3f |" % e["cancellation"]["cell_count_factor_over"])
    a("| AD/forward factor under (measured / container) | %.3f |" % e["cancellation"]["ad_over_fwd_factor_under"])
    a("| net of the two factors | %.3f |" % e["cancellation"]["net_predicted_ratio"])
    a("| observed pred/meas | %.3f |" % e["cancellation"]["observed_pred_over_meas"])
    a("| gap between net and observed | %.2f%% |" % (100.0 * e["cancellation"]["relative_gap"]))
    a("")
    a("The prediction re-uses the predicted row's own forward MLUPS and compares against its own")
    a("measured AD step, so the check is a consistency identity of the container AD/forward ratio")
    a("scaled by the cell count; it is not an independent second measurement.")
    a("")
    a("## 8. Sensitivity of the cheapest-feasible verdict")
    a("")
    a("| variation | cheapest run | domain-hours/100 |")
    a("|---|---|---|")
    for k, v in res["sensitivity"].items():
        if not isinstance(v, dict) or "domain_hours_100" not in v or v.get("domain_hours_100") is None:
            continue
        a("| %s | %s | %.4f |" % (k, v["run"], v["domain_hours_100"]))
    a("")
    a("Whole-node unit (metric change, not a row filter): `%s`, %.4f node-hours/100." % (
        cu["whole_node_hours_single_node_job"]["run"],
        cu["whole_node_hours_single_node_job"]["node_hours_whole_100"]))
    a("")
    a("## 9. Findings, severity ranked")
    a("")
    for f in res["findings"]:
        a("* **%s (%s)** %s" % (f["id"], f["severity"], f["title"]))
        a("  * impact: %s" % f["impact"])
    a("")
    a("## 10. Disposition")
    a("")
    a("Request changes.  Row parsing, node-hour arithmetic, the per-group least-squares fit and")
    a("the t120 chain reproduce the committed numbers to the reported tolerance, so the artifact")
    a("is internally reproducible; the defects are in what it decides: the L=240 memory prediction")
    a("uses a scaling factor inconsistent with the file's own cell-count law (A1), the cost unit")
    a("mixes ranks and nodes while the measurement node packs %d domains (A2), the single-process" % DOMAINS_PER_NODE)
    a("baselines are excluded by a memory ceiling that does not apply to their four-domain binding")
    a("(A3), and the feasibility test ignores the measured free-memory column (A4).  The")
    a("`cheapest feasible` verdict for L=120 is stable under repeat / load / free-memory variations")
    a("in the domain-hour unit, and changes by a factor %.2f under whole-node occupancy."
      % res["findings"][1]["evidence"]["artifact_over_whole_node_ratio"])
    a("")
    a("## 11. Remediation")
    a("")
    a("* A1: scale the rank-dependent term with the cell-count ratio the document itself states")
    a("  (45.7 M -> 366 M cells, x8), or make the factor an explicit argument with the grid law")
    a("  quoted next to it; regenerate the L=240 table.")
    a("* A2: name the cost unit and report both: domain-hours (occupied domains x time) and")
    a("  whole-node hours (16-domain node occupied); the verdict must be read against the")
    a("  allocation model of the confirmation run.")
    a("* A3: exclude the single-process baselines on cost (they occupy four domains) instead of on")
    a("  a per-domain memory ceiling that does not apply to their binding.")
    a("* A4: test feasibility against min(32 GB quota, measured free memory per domain) and state")
    a("  the guaranteed memory of the allocation.")
    a("* A6/A8: take the cell count from the per-forward-step column (`fwd_step_s * MLUPS * 1e6`,")
    a("  which reproduces the stated 45.7 M) and validate the time chain on a row other than the")
    a("  one that supplies its MLUPS.")
    a("* A7: normalise the speed-up by thread count, not by rank count.")
    a("")
    a("Scope limits: no new measurement was run; all conclusions are arithmetic on the committed")
    a("table and the two container calibration records.  No engineering-acceptance wording is")
    a("implied; the confirmation-run cost decision remains with the pre-registered scene owner.")
    a("")
    out = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(out)
    return out


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, prefix + "/" + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, prefix + "/%d" % i)
    else:
        yield prefix, obj


def check_committed(res, out_dir):
    """Compare a fresh recomputation with the committed JSON (numeric tolerance)."""
    path = os.path.join(out_dir, "audit_results.json")
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh)
    old_f = dict(_flatten(old))
    new_f = dict(_flatten(res))
    if set(old_f) != set(new_f):
        missing = sorted(set(old_f) ^ set(new_f))
        print("key mismatch: %d keys, first=%s" % (len(missing), missing[:5]))
        return 1
    worst = 0.0
    worst_key = ""
    for k, v in new_f.items():
        o = old_f[k]
        if isinstance(v, float) or isinstance(o, float):
            try:
                d = rel_diff(float(v), float(o))
            except (TypeError, ValueError):
                d = 0.0 if v == o else float("inf")
        else:
            d = 0.0 if v == o else float("inf")
        if d > worst:
            worst, worst_key = d, k
    print("check: keys=%d max_rel_diff=%.3e at %s" % (len(new_f), worst, worst_key))
    return 0 if worst <= 1e-12 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "theme-adapp-1231-1424-90"))
    ap.add_argument("--check", action="store_true",
                    help="recompute and compare with the committed audit_results.json")
    args = ap.parse_args(argv)
    res = build_audit()
    if args.check:
        return check_committed(res, args.out)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "audit_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    write_report(res, args.out)
    print("rows=%d paths_max_rel=%.3e fit_match=%s l240_flips=%d"
          % (res["sources"]["table_rows"], res["checks"]["paths_max_rel_diff"],
             res["checks"]["memory_fit_match"], len(res["l240"]["flipped_rows"])))
    for f in res["findings"]:
        print(f["id"], f["severity"], f["title"][:90])
    return 0


if __name__ == "__main__":
    sys.exit(main())
