"""Three-column ledger (utilisation / effective efficiency / waste) for a node-filling run.

Reads the run directory written by ``hyb_scale_run.sh``:

  probe/probe.json            slot calibration (K concurrent items per domain)
  solo/summary.json           single-domain baseline, K items per class
  orch_r<N>/summary.json      orchestrated rounds (per-item wall, cpu, solver record)
  orch_r<N>/sampler.json      1 s per-process CPU sampling -> per-domain busy timeline

and writes ``--out`` (the ledger, per-round numbers, per-class table, 10 s timeline).  With
``--previous`` it also loads the metrics of the previous round for the side-by-side table.

Definitions (see docs/hybrid_scale.md, section 3):

  utilisation          = busy domain-seconds / allocated domain-seconds
                         busy = CPU time of the item processes (wait4 rusage), per domain
                         allocated = domains x cores per domain x window
  effective efficiency = (T_serial_list / wall) / domains
                         T_serial_list = single-domain cost of the same list in the same slot
                         configuration (measured on one domain, K items per class)
  waste                = domains x wall - T_serial_list   (domain-seconds spent beyond the
                         single-domain ideal), decomposed into idle, interference and the
                         slack of the baseline itself
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_json(path: str):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rnd(x, n=4):
    return None if x is None else round(x, n)


def solo_table(solo_items: list[dict], K: int) -> dict:
    by: dict[str, list[dict]] = {}
    for it in solo_items:
        by.setdefault(it.get("cls", it["type"]), []).append(it)
    out = {}
    for cls, its in by.items():
        wall = mean([i["wall_s"] for i in its])
        cpu = mean([i.get("cpu_s") for i in its])
        out[cls] = {
            "n_measured": len(its),
            "wall_mean_s": rnd(wall, 2),
            "cpu_mean_s": rnd(cpu, 2),
            "core_efficiency": rnd(cpu / (wall * its[0]["threads"]), 4)
            if wall and its[0].get("threads")
            else None,
            "mlups": rnd(mean([i.get("mlups") for i in its]), 2),
            "maxrss_kb": max((i.get("maxrss_kb", 0) for i in its), default=0),
        }
    return out


def timeline(sampler: dict, bin_s: float = 10.0) -> dict:
    series = sampler.get("series", [])
    doms = [str(d) for d in sampler.get("domains", [])]
    if not series or not doms:
        return {}
    n_bins = int(series[-1]["t"] // bin_s) + 1
    own_b = [[] for _ in range(n_bins)]
    stat_b = [[] for _ in range(n_bins)]
    for rec in series:
        b = int(rec["t"] // bin_s)
        for d in doms:
            if rec["own"].get(d) is not None:
                own_b[b].append(rec["own"][d])
            if rec["stat"].get(d) is not None:
                stat_b[b].append(rec["stat"][d])
    return {
        "bin_s": bin_s,
        "own": [rnd(mean(v), 3) for v in own_b],
        "stat": [rnd(mean(v), 3) for v in stat_b],
        "per_domain_mean_own": sampler.get("domain_mean_own"),
        "per_domain_starved_s": sampler.get("domain_starved_s"),
        "per_domain_own_cpu_s": sampler.get("domain_own_cpu_s"),
    }


def sampler_means(sampler: dict, t_max: float | None = None) -> dict:
    """Time-weighted means of the 1 s samples: own-work busy fraction, /proc/stat busy
    fraction of the domain, share of slots without an item, share of cores idle while an
    item is running."""
    series = sampler.get("series", [])
    doms = [str(d) for d in sampler.get("domains", [])]
    K = max(1, int(sampler.get("slots", 1)))
    own_s = stat_s = idle_slot_s = under_s = total_s = 0.0
    prev_t = 0.0  # the series clock starts at the sampler's start
    for rec in series:
        if t_max is not None and rec["t"] > t_max:
            break
        t = rec["t"]
        dt = max(0.0, t - prev_t)
        prev_t = t
        for d in doms:
            o = rec["own"].get(d) or 0.0
            st = rec["stat"].get(d) or 0.0
            own_s += o * dt
            stat_s += st * dt
            slot_idle = max(0.0, 1.0 - min(1.0, rec["nproc"].get(d, 0) / K))
            idle_slot_s += slot_idle * dt
            under_s += max(0.0, (1.0 - o) - slot_idle) * dt
        total_s += dt * len(doms)
    if total_s <= 0:
        return {}
    return {
        "own": rnd(own_s / total_s),
        "stat": rnd(stat_s / total_s),
        "idle_slot_fraction": rnd(idle_slot_s / total_s),
        "underused_fraction": rnd(under_s / total_s),
    }


def local_log(path: str, round_dir: str) -> str:
    """Map the absolute log path recorded on the compute node to the local copy of the run."""
    i = path.find("logs/item_")
    return os.path.join(round_dir, path[i:]) if i >= 0 else path


def item_checks(round_dir: str, items: list[dict]) -> dict:
    """Correctness of the work itself: AD gradients against central differences (the ratio
    printed by the AD entry point) and finiteness of every forward field."""
    ratios, n_ad, n_fwd, n_finite = [], 0, 0, 0
    for it in items:
        if it["type"] == "ad":
            n_ad += 1
            try:
                txt = open(local_log(it.get("log", ""), round_dir), errors="replace").read()
            except OSError:
                continue
            ratios += [float(x) for x in re.findall(r"ratio\s+([-+0-9.eE]+)", txt)]
        elif it["type"] == "fwd":
            n_fwd += 1
            n_finite += int(bool((it.get("sres") or {}).get("finite")))
    dev = [abs(x - 1.0) for x in ratios if x == x]
    return {
        "n_ad_items": n_ad,
        "n_ad_ratios": len(ratios),
        "ad_over_fd_max_abs_dev": rnd(max(dev), 5) if dev else None,
        "n_fwd_items": n_fwd,
        "n_fwd_finite": n_finite,
    }


def reproducibility(rounds: list[dict]) -> dict:
    """Same item, different round: the last drag value of every forward item must agree."""
    seen: dict[str, list[float]] = {}
    for r in rounds:
        for it in r.get("_items", []):
            v = (it.get("sres") or {}).get("fx_last")
            if it["type"] == "fwd" and v is not None:
                seen.setdefault(it["id"], []).append(float(v))
    worst = 0.0
    n = 0
    for vals in seen.values():
        if len(vals) < 2:
            continue
        n += 1
        m = sum(abs(x) for x in vals) / len(vals)
        if m:
            worst = max(worst, (max(vals) - min(vals)) / m)
    return {"n_items_compared": n, "max_rel_diff_fx_last": rnd(worst, 8)}


def round_metrics(
    base: str, r: int, plan: dict, solo: dict, K: int, T: int, n_dom: int, cores: int
) -> dict | None:
    od = os.path.join(base, "orch_r%d" % r)
    sm = load_json(os.path.join(od, "summary.json"))
    if not sm:
        return None
    items = sm["items"]
    wall = sm["wall_s"]
    n_dom = len(sm.get("domains") or []) or n_dom
    cores = min((sm.get("cores") or {"0": cores}).values())
    t0 = min(i["t_start"] for i in items) if items else 0.0
    cpu_total = sum(i.get("cpu_s", 0.0) for i in items)
    alloc = n_dom * wall
    busy = cpu_total / cores
    half = wall / 2.0
    cpu_half = sum(i.get("cpu_s", 0.0) for i in items if (i["t_end"] - t0) <= half)
    n_waiting = sum(1 for i in items if (i["t_start"] - t0) > half)
    sampler = load_json(os.path.join(od, "sampler.json")) or {}
    if sampler:
        sampler["slots"] = K
    s_all = sampler_means(sampler)
    s_half = sampler_means(sampler, t_max=half)

    n_by_cls: dict[str, int] = {}
    for it in items:
        n_by_cls[it.get("cls", it["type"])] = n_by_cls.get(it.get("cls", it["type"]), 0) + 1
    t_serial = 0.0
    cpu_solo = 0.0
    missing = []
    for cls, n in n_by_cls.items():
        if cls in solo:
            t_serial += (n / K) * solo[cls]["wall_mean_s"]
            cpu_solo += n * solo[cls]["cpu_mean_s"]
        else:
            missing.append(cls)
    speedup = t_serial / wall if wall else None
    eff = speedup / n_dom if speedup is not None else None

    per_cls = {}
    for cls, n in sorted(n_by_cls.items()):
        its = [i for i in items if i.get("cls", i["type"]) == cls]
        w = mean([i["wall_s"] for i in its])
        c = mean([i.get("cpu_s") for i in its])
        s = solo.get(cls)
        per_cls[cls] = {
            "n": n,
            "wall_mean_s": rnd(w, 2),
            "cpu_mean_s": rnd(c, 2),
            "solo_wall_mean_s": s["wall_mean_s"] if s else None,
            "conc_over_solo_wall": rnd(w / s["wall_mean_s"], 4) if s and s["wall_mean_s"] else None,
            "core_efficiency": rnd(c / (w * T), 4) if w else None,
            "mlups": rnd(mean([i.get("mlups") for i in its]), 2),
        }

    work: dict[str, float] = {}
    for it in items:
        if it.get("work_unit"):
            work[it["work_unit"]] = work.get(it["work_unit"], 0.0) + float(it.get("work") or 0.0)
    fwd = [i for i in items if i["type"] == "fwd" and i.get("mlups")]
    fwd_cells_steps = sum(float(i.get("work") or 0.0) for i in items if i["type"] == "fwd")
    fwd_wall = wall

    idle = alloc - busy
    interference = (cpu_total - cpu_solo) / cores
    slack = t_serial - cpu_solo / cores
    # Closing identity of the three-column ledger (independent audit F1/F2):
    #   waste = idle + interference - baseline_slack
    # i.e. baseline_slack is a *credit* (the serial baseline ran faster than
    # the item's solo CPU time), so it is stored with a negative sign and the
    # three stored components sum exactly to the stored waste_domain_s column.
    waste = alloc - t_serial
    return {
        "_items": items,
        "checks": item_checks(od, items),
        "round": r,
        "wall_s": rnd(wall, 2),
        "n_items": sm["n_items"],
        "n_done": sm["n_done"],
        "n_ok": sm["n_ok"],
        "budget_truncated": sm.get("budget_truncated", False),
        "n_not_run": sm.get("n_not_run", 0),
        "allocated_domain_s": rnd(alloc, 1),
        "busy_domain_s": rnd(busy, 1),
        "utilisation": rnd(busy / alloc if alloc else None),
        "utilisation_steady_first_half": s_half.get("own"),
        "utilisation_steady_items_only": rnd(cpu_half / (n_dom * cores * half) if half else None),
        "queue_fraction_at_steady_end": rnd(n_waiting / len(items), 4) if items else None,
        "utilisation_sampled": s_all.get("own"),
        "utilisation_sampled_steady": s_half.get("own"),
        "domain_stat_busy_sampled": s_all.get("stat"),
        "foreign_load_sampled": rnd((s_all.get("stat") or 0) - (s_all.get("own") or 0), 4)
        if s_all
        else None,
        "idle_slot_fraction": s_all.get("idle_slot_fraction"),
        "underused_fraction": s_all.get("underused_fraction"),
        "t_serial_list_s": rnd(t_serial, 1),
        "speedup_vs_single_domain": rnd(speedup, 3),
        "effective_efficiency": rnd(eff, 4),
        "waste_domain_s": rnd(waste, 1),
        "waste_pct_of_allocated": rnd(100 * waste / alloc if alloc else None, 2),
        "waste_components_domain_s": {
            "idle": rnd(idle, 1),
            "interference": rnd(interference, 1),
            "baseline_slack": rnd(-slack, 1),
        },
        "per_class": per_cls,
        "classes_without_baseline": missing,
        "useful_work": work,
        "fwd_node_mlups": rnd(fwd_cells_steps / fwd_wall / 1e6, 1) if fwd_wall else None,
        "loadavg_end": (sm.get("node") or {}).get("loadavg"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="run directory written by hyb_scale_run.sh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous", default="", help="metrics JSON of the previous round (optional)")
    a = ap.parse_args()

    plans = sorted(glob.glob(os.path.join(a.base, "plan_scale_*.json")))
    plan = load_json(plans[-1]) if plans else None
    if plan is None:
        print("NO_PLAN in %s" % a.base)
        return 2
    scale = plan.get("scale")
    solo_sm = load_json(os.path.join(a.base, "solo", "summary.json")) or {}
    solo_items = solo_sm.get("items", [])
    K = int(solo_sm.get("slots_per_domain", plan.get("slots_per_domain", 1)))
    T = int(solo_sm.get("threads", plan.get("threads", 1)))
    cores_map = solo_sm.get("cores") or {}
    n_dom = len(solo_sm.get("domains") or []) or 16
    cores = min(cores_map.values()) if cores_map else 37
    solo = solo_table(solo_items, K)

    n_cls = {}
    for it in plan["items"]:
        n_cls[it.get("cls", it["type"])] = n_cls.get(it.get("cls", it["type"]), 0) + 1
    t_serial_plan = sum((n / K) * solo[c]["wall_mean_s"] for c, n in n_cls.items() if c in solo)

    rounds, tls = [], []
    for r in range(1, 33):
        m = round_metrics(a.base, r, plan, solo, K, T, n_dom, cores)
        if m is None:
            break
        rounds.append(m)
        s = load_json(os.path.join(a.base, "orch_r%d" % r, "sampler.json"))
        if s:
            s["slots"] = K
            tls.append({"round": r, **timeline(s)})
    if not rounds:
        print("NO_ROUNDS in %s" % a.base)
        return 2
    sm1 = load_json(os.path.join(a.base, "orch_r1", "summary.json")) or {}
    n_dom = len(sm1.get("domains") or []) or n_dom
    cores = min((sm1.get("cores") or {"0": cores}).values())

    def col(key):
        vals = [r[key] for r in rounds if r.get(key) is not None]
        return {
            "mean": rnd(mean(vals)),
            "min": rnd(min(vals)) if vals else None,
            "max": rnd(max(vals)) if vals else None,
            "n": len(vals),
        }

    repro = reproducibility(rounds)
    for r in rounds:
        r.pop("_items", None)
    ledger = {
        "utilisation": col("utilisation"),
        "utilisation_steady_first_half": col("utilisation_steady_first_half"),
        "utilisation_sampled": col("utilisation_sampled"),
        "effective_efficiency": col("effective_efficiency"),
        "waste_pct_of_allocated": col("waste_pct_of_allocated"),
        "waste_domain_s": col("waste_domain_s"),
        "idle_domain_s": {
            "mean": rnd(mean([r["waste_components_domain_s"]["idle"] for r in rounds]), 1)
        },
        "interference_domain_s": {
            "mean": rnd(mean([r["waste_components_domain_s"]["interference"] for r in rounds]), 1)
        },
        "baseline_slack_domain_s": {
            "mean": rnd(mean([r["waste_components_domain_s"]["baseline_slack"] for r in rounds]), 1)
        },
        "wall_s": col("wall_s"),
        "speedup_vs_single_domain": col("speedup_vs_single_domain"),
        "foreign_load_sampled": col("foreign_load_sampled"),
        "idle_slot_fraction": col("idle_slot_fraction"),
        "queue_fraction_at_steady_end": col("queue_fraction_at_steady_end"),
        "underused_fraction": col("underused_fraction"),
    }
    out = {
        "scale": scale,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": {
            "n_domains": n_dom,
            "cores_per_domain": cores,
            "slots_per_domain": K,
            "threads_per_item": T,
            "affinity": (solo_sm.get("node") or {}).get("affinity"),
            "loadavg_start": (solo_sm.get("node") or {}).get("loadavg"),
        },
        "probe": (load_json(os.path.join(a.base, "probe", "probe.json")) or {}).get("results"),
        "probe_node_wide": (load_json(os.path.join(a.base, "probe", "probe.json")) or {}).get(
            "node_wide"
        ),
        "plan": {
            "n_items": plan.get("n_items", len(plan["items"])),
            "classes": n_cls,
            "est_total_s": plan.get("est_total_s"),
        },
        "solo": {
            "classes": solo,
            "t_serial_list_s": rnd(t_serial_plan, 1),
            "node_hours_of_list_on_one_domain": rnd(t_serial_plan / 3600.0, 2),
            "list_over_steady_window_capacity": rnd(
                t_serial_plan / (n_dom * (rounds[0]["wall_s"] / 2.0)), 2
            ),
        },
        "ledger": ledger,
        "reproducibility_across_rounds": repro,
        "rounds": rounds,
        "timeline_10s": tls,
    }
    if a.previous:
        prev = load_json(a.previous)
        if prev:
            out["previous_round"] = {
                "source": os.path.basename(a.previous),
                "n_items": prev["phases"]["conc_r1"]["n_items"],
                "wall_s": prev["phases"]["conc_r1"]["wall_s"],
                "utilisation": prev["phases"]["conc_r1"]["utilisation"]["cpu_weighted_busy"],
                "waste_core_s": prev["waste_ledger"]["conc_r1"]["waste_core_s"],
                "waste_pct": prev["waste_ledger"]["conc_r1"]["waste_pct"],
                "n_cpus_denominator": prev["waste_ledger"]["conc_r1"]["n_cpus"],
            }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)

    print(
        "SCALE %s  domains=%d cores/domain=%d slots/domain=%d threads/item=%d"
        % (scale, n_dom, cores, K, T)
    )
    print(
        "single-domain cost of the list: %.0f s (%.2f h); list / steady-window capacity = %.2f"
        % (t_serial_plan, t_serial_plan / 3600.0, out["solo"]["list_over_steady_window_capacity"])
    )
    print(
        "probe: "
        + json.dumps(
            [
                {k: p.get(k) for k in ("K", "threads", "busy_fraction", "mlups_domain")}
                for p in (out["probe"] or [])
            ]
        )
    )
    print(
        "probe node-wide: "
        + json.dumps(
            [
                {
                    k: p.get(k)
                    for k in ("K", "threads", "busy_fraction", "mlups_node", "mlups_per_domain")
                }
                for p in (out["probe_node_wide"] or [])
            ]
        )
    )
    print(
        "%-6s %8s %6s %6s %8s %8s %8s %8s %8s %8s"
        % ("round", "wall_s", "done", "ok", "util", "util_st", "eff", "waste%", "idle%", "foreign")
    )
    for r in rounds:
        print(
            "%-6d %8.1f %6d %6d %8.4f %8.4f %8.4f %8.2f %8.2f %8.4f"
            % (
                r["round"],
                r["wall_s"],
                r["n_done"],
                r["n_ok"],
                r["utilisation"] or -1,
                r["utilisation_steady_first_half"] or -1,
                r["effective_efficiency"] or -1,
                r["waste_pct_of_allocated"] or -1,
                100 * r["waste_components_domain_s"]["idle"] / r["allocated_domain_s"],
                r["foreign_load_sampled"] or 0.0,
            )
        )
    print("ledger: " + json.dumps(ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
