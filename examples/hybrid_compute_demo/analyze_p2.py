"""P2 analysis: utilisation, interference, effective efficiency, waste ledger,
closed-loop throughput.  All numbers are read from the run artifacts (zero
hand-copying); the A100 column is injected from the coordinator's 2026-12-26
same-code measurements (source cited in the report).

Usage:
  python3 analyze_p2.py --base <p2f dir> --p1b <p1b dir> --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re


def load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def sampler_util(sampler_path: str) -> dict:
    d = load(sampler_path)
    if not d:
        return {}
    busy = {int(k): v for k, v in (d.get("domain_mean_busy") or {}).items() if v is not None}
    cpus = {int(k): int(v) for k, v in (d.get("domain_cpus") or {}).items()}
    n_cpus = sum(cpus.get(k, 0) for k in busy) or None
    return {
        "n_samples": d.get("n_samples"),
        "n_domains": len(busy),
        "n_cpus": n_cpus,
        "mean_busy": round(sum(busy.values()) / len(busy), 4) if busy else None,
        "cpu_weighted_busy": (
            round(sum(busy[k] * cpus.get(k, 0) for k in busy) / n_cpus, 4)
            if busy and n_cpus
            else None
        ),
        "min_busy": min(busy.values()) if busy else None,
        "max_busy": max(busy.values()) if busy else None,
        "per_domain": {str(k): v for k, v in sorted(busy.items())},
        "per_domain_cpus": {str(k): cpus.get(k) for k in sorted(busy)},
        "series": d.get("series") or [],
    }


def series_buckets(series: list, bucket: float = 10.0, max_buckets: int = 180) -> dict:
    """Per-domain busy fraction averaged over ``bucket`` seconds (compact time series)."""
    acc: dict = {}
    for rec in series or []:
        b = int(float(rec.get("t", 0.0)) // bucket)
        for d, v in (rec.get("domains") or {}).items():
            if v is None:
                continue
            acc.setdefault(str(b), {}).setdefault(str(d), []).append(float(v))
    out = {}
    for b in sorted(acc, key=lambda x: int(x))[:max_buckets]:
        out[b] = {
            d: round(sum(v) / len(v), 3)
            for d, v in sorted(acc[b].items(), key=lambda kv: int(kv[0]))
        }
    return out


def group_domain_busy(util: dict, domains: list) -> float | None:
    """Mean busy fraction over the domains of one engine group."""
    per = util.get("per_domain") or {}
    vals = [per[str(d)] for d in domains if per.get(str(d)) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def group_capacity(util: dict, domains: list) -> int:
    """CPUs of the domains of one engine group (the cores that group may use)."""
    cpus = util.get("per_domain_cpus") or {}
    return sum(int(cpus.get(str(d)) or 0) for d in domains)


def fwd_mlups(log_path: str) -> dict:
    """Parse the SRES json line: n_cells, steps, ms_per_step -> MLUPS + updates."""
    out = {"mlups": None, "updates": None}
    if not os.path.exists(log_path):
        return out
    for line in open(log_path):
        if line.startswith("SRES "):
            try:
                rec = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            if "error" in rec:
                return out
            out["mlups"] = rec.get("mlups")
            out["updates"] = rec.get("n_cells", 0) * rec.get("steps", 0)
            out["wall_s"] = rec.get("wall_s")
            out["ms_per_step"] = rec.get("ms_per_step")
            out["setup_s_max"] = rec.get("setup_s_max")
            out["steps"] = rec.get("steps")
            out["n_cells"] = rec.get("n_cells")
            out["threads"] = rec.get("threads")
            out["P"] = rec.get("P")
            break
    return out


def ad_timing(log_path: str) -> dict:
    """Parse 'fwd X s bwd Y s' and the per-parameter AD/FD lines."""
    out = {"fwd_s": None, "bwd_s": None, "n_params": 0, "ratios": []}
    if not os.path.exists(log_path):
        return out
    for line in open(log_path):
        m = re.search(r"fwd ([0-9.]+) s  bwd ([0-9.]+) s", line)
        if m:
            out["fwd_s"], out["bwd_s"] = float(m.group(1)), float(m.group(2))
        if "d(Cd)/d(" in line and "AD" in line:
            out["n_params"] += 1
            m2 = re.search(r"ratio ([0-9.]+)", line)
            if m2:
                out["ratios"].append(float(m2.group(1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--base", required=True, help="p2f dir (solo/, conc_rN/, verify.json, weight_cmp.json)"
    )
    ap.add_argument("--p1b", default="", help="p1b calibration dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = a.base
    rec = {"phases": {}}

    for phase in ("solo", "conc_r1", "conc_r2", "conc_r3"):
        d = os.path.join(base, phase)
        if not os.path.isdir(d):
            continue
        summ = load(os.path.join(d, "summary.json"))
        if not summ:
            continue
        util = sampler_util(os.path.join(d, "sampler.json"))
        util_series = series_buckets(util.pop("series", []))
        per_item = {}
        for it in summ.get("items", []):
            log = os.path.join(d, os.path.basename(it.get("log", "")))
            entry = {"rc": it["rc"], "wall_s": it["wall_s"], "cpu_s": it["cpu_s"]}
            if it["type"] == "fwd":
                entry.update(fwd_mlups(log))
            if it["type"] == "ad":
                entry.update(ad_timing(log))
            per_item[it["id"]] = entry
        grp = {}
        for g, gs in (summ.get("per_group") or {}).items():
            grp[g] = gs
        rec["phases"][phase] = {
            "wall_s": summ.get("wall_s"),
            "n_items": summ.get("n_items"),
            "n_ok": summ.get("n_ok"),
            "per_group": grp,
            "utilisation": util,
            "util_series_10s": util_series,
            "items": per_item,
            "group_utilisation": {},
            "item_core_efficiency": {},
        }

    # per-group domain utilisation and per-item core efficiency
    plan = load(os.path.join(base, "plan.json")) or {"groups": {}}
    for phase, ph in rec["phases"].items():
        util = ph["utilisation"]
        rows = []
        path = os.path.join(base, phase, "items.jsonl")
        if os.path.exists(path):
            for line in open(path):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        for g, gs in (plan.get("groups") or {}).items():
            dom = gs.get("domains") or []
            ph["group_utilisation"][g] = group_domain_busy(util, dom)
            cap = group_capacity(util, dom)
            if not cap:
                continue
            vals = [
                r["cpu_s"] / (cap * r["wall_s"])
                for r in rows
                if r.get("group") == g and r.get("wall_s") and r.get("cpu_s") is not None
            ]
            if vals:
                ph["item_core_efficiency"][g] = {
                    "n": len(vals),
                    "capacity_cores": cap,
                    "median": round(sorted(vals)[len(vals) // 2], 4),
                    "min": round(min(vals), 4),
                    "max": round(max(vals), 4),
                }

    # gates
    ver = load(os.path.join(base, "verify.json"))
    wcmp = load(os.path.join(base, "weight_cmp.json"))
    rec["gates"] = {
        "verify": (ver or {}).get("gates"),
        "verify_quantities": (ver or {}).get("quantities"),
        "weight_max_delta": (wcmp or {}).get("weight_max_delta"),
        "weights_pass": (wcmp or {}).get("weights_pass"),
    }

    # calibration (P1 completion)
    if a.p1b and os.path.isdir(a.p1b):
        cal = {}
        for L in (40, 60, 120):
            f = os.path.join(a.p1b, "fwd_L%d.log" % L)
            if os.path.exists(f):
                for line in open(f):
                    if line.startswith("SRES "):
                        try:
                            r = json.loads(line[5:])
                            cal["fwd_L%d" % L] = {
                                "mlups": r.get("mlups"),
                                "n_cells": r.get("n_cells"),
                                "wall_s": r.get("wall_s"),
                            }
                        except json.JSONDecodeError:
                            pass
                        break
        for L in (40, 60, 120):
            f = os.path.join(a.p1b, "ad_L%d.txt" % L)
            if os.path.exists(f):
                cal["ad_L%d" % L] = ad_timing(f)
        rec["calibration"] = cal

    # closed-loop throughput per phase
    for phase, ph in rec["phases"].items():
        wall_h = max(1e-9, ph["wall_s"] / 3600.0)
        fwd_ids = [k for k, v in ph["items"].items() if v["rc"] == 0 and k.startswith("fwd_")]
        ad_ids = [k for k, v in ph["items"].items() if v["rc"] == 0 and k.startswith("ad_")]
        nn_ids = [k for k, v in ph["items"].items() if v["rc"] == 0 and k.startswith("nn_")]
        ph["design_points_per_h"] = round(len(fwd_ids) / wall_h, 1)
        ph["verified_gradients_per_h"] = round(len(ad_ids) / wall_h, 1)
        ph["surrogate_updates_per_h"] = round(len(nn_ids) / wall_h, 1)

    # effective efficiency: per-group useful work per wall second, concurrent vs solo
    solo = rec["phases"].get("solo")
    eff = {}
    for phase in ("conc_r1", "conc_r2", "conc_r3"):
        ph = rec["phases"].get(phase)
        if not ph or not solo:
            continue
        e = {}
        for g in ("fwd", "ad", "nn", "eval"):
            sg, cg = (solo.get("per_group") or {}).get(g), (ph.get("per_group") or {}).get(g)
            if not sg or not cg or not sg.get("wall_s") or not cg.get("wall_s"):
                continue
            # useful work proxy: n_ok items (same item list in both phases)
            ws = sg["n_ok"] / sg["wall_s"]
            wc = cg["n_ok"] / cg["wall_s"]
            e[g] = {
                "solo_items_per_s": round(ws, 6),
                "conc_items_per_s": round(wc, 6),
                "efficiency": round(wc / ws, 4) if ws else None,
            }
        eff[phase] = e
    rec["effective_efficiency"] = eff

    # interference matrix: per item type, concurrent per-item wall vs solo per-item wall
    inter = {}
    if solo:
        for phase, ph in rec["phases"].items():
            if phase == "solo":
                continue
            by_type = {}
            for iid, it in ph["items"].items():
                s_it = solo["items"].get(iid)
                if not s_it or not s_it.get("wall_s") or not it.get("wall_s"):
                    continue
                t = (
                    "fwd"
                    if iid.startswith("fwd_")
                    else (
                        "ad"
                        if iid.startswith("ad_")
                        else ("nn" if iid.startswith("nn_") else "eval")
                    )
                )
                by_type.setdefault(t, []).append(it["wall_s"] / s_it["wall_s"])
            inter[phase] = {
                t: {
                    "n": len(v),
                    "median_wall_ratio": round(sorted(v)[len(v) // 2], 4),
                    "max_wall_ratio": round(max(v), 4),
                }
                for t, v in sorted(by_type.items())
            }
    rec["interference"] = inter

    # waste ledger (core-seconds) from the sampled per-domain CPU counts
    waste = {}
    for phase, ph in rec["phases"].items():
        u = ph["utilisation"]
        if u.get("mean_busy") is None or not u.get("n_cpus"):
            continue
        n_cpus = u["n_cpus"]
        busy_w = u.get("cpu_weighted_busy")
        waste[phase] = {
            "window_s": ph["wall_s"],
            "n_cpus": n_cpus,
            "mean_util": u["mean_busy"],
            "cpu_weighted_util": busy_w,
            "waste_core_s": round(ph["wall_s"] * n_cpus * (1.0 - busy_w), 1),
            "waste_pct": round(100.0 * (1.0 - busy_w), 2),
        }
    rec["waste_ledger"] = waste

    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("wrote %s (phases: %s)" % (a.out, list(rec["phases"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
