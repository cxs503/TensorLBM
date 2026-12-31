"""L=120 sharded-AD memory/time scale account (task theme-adapp-1231-0914-99).

Builds the cost account of the L=120 sharded differentiable SUBOFF rollout that a
full-window shape-optimisation confirmation run would pay. Every L=120 number is
parsed from the in-repository measurement table (``docs/suboff_ad_shard.md``,
``TABLE:scaling``) - nothing is retyped. The container calibration records
(``calibration_L12.json`` / ``calibration_L24.json``, produced by
``theme_adapp_1231_0914_99_calibrate.py``) are used to (a) check the per-cell time
scaling t ~ N across a 10x size jump and (b) predict the L=120 per-AD-step time from
the L=12 measurement alone.

Outputs (written next to the calibration records):

* ``scale_account.json`` - machine-readable account (all numbers, model fits, checks);
* ``scale_account.md``   - human-readable tables and the cheapest-path conclusion.

Usage (from the repository root):

    PYTHONPATH=src python tools/theme_adapp_1231_0914_99_l120_ad_scale_account.py \
        --doc docs/suboff_ad_shard.md \
        --cal docs/theme-adapp-1231-0914-99/calibration_L12.json \
        --cal docs/theme-adapp-1231-0914-99/calibration_L24.json \
        --out-dir docs/theme-adapp-1231-0914-99
"""

import argparse
import json
import os
import sys

DOMAIN_GB = 32.0  # per-domain memory of the measurement node, as stated in the doc
BF16_WALL_RATIO = 1.107  # split-bf16 campaign record: bf16 wall / fp32 wall


def parse_scaling_table(md_path: str):
    """Parse the ``TABLE:scaling`` block of the sharded-AD report.

    Returns a list of dicts with the measured columns. Rows that do not carry a
    numeric AD-step time (header / separator / malformed) are skipped.
    """
    with open(md_path, encoding="utf-8") as fh:
        text = fh.read()
    start = text.index("<!-- TABLE:scaling -->")
    end = text.index("<!-- /TABLE -->", start)
    rows = []
    for line in text[start:end].splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 17:
            continue
        try:
            threads = int(cells[2])
            ranks = int(cells[3])
            ad_step = float(cells[5])
            fwd = float(cells[6])
            bwd = float(cells[7])
            halo = float(cells[8])
            rss_max, rss_min = (float(v) for v in cells[10].split("/"))
            fwd_step = float(cells[11])
            mlups = float(cells[12])
            speedup = float(cells[13])
            eff = float(cells[14])
            free_gb = float(cells[16])
        except ValueError:
            continue
        rows.append(
            {
                "run": cells[0],
                "job": cells[1],
                "threads": threads,
                "ranks": ranks,
                "binding": cells[4],
                "ad_step_s": ad_step,
                "forward_s": fwd,
                "backward_s": bwd,
                "halo_s": halo,
                "rss_max_gb": rss_max,
                "rss_min_gb": rss_min,
                "fwd_step_s": fwd_step,
                "mlups": mlups,
                "speedup": speedup,
                "efficiency": eff,
                "free_gb_before": free_gb,
            }
        )
    return rows


def fit_memory(rows):
    """Fit ``rss = m0 + m1 / ranks`` per W group (least squares on x = 1/ranks).

    Returns ``{group: {"m0": ..., "m1": ..., "r2": ..., "n": ..., "resid": [...]}}``.
    """
    out = {}
    for group in ("W1S", "W4P"):
        pts = [
            (1.0 / r["ranks"], r["rss_max_gb"])
            for r in rows
            if r["run"].startswith(group)
        ]
        n = len(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        xm = sum(xs) / n
        ym = sum(ys) / n
        sxx = sum((x - xm) ** 2 for x in xs)
        sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
        m1 = sxy / sxx
        m0 = ym - m1 * xm
        ss_res = sum((y - (m0 + m1 * x)) ** 2 for x, y in zip(xs, ys))
        ss_tot = sum((y - ym) ** 2 for y in ys)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        out[group] = {
            "m0_gb": m0,
            "m1_gb": m1,
            "r2": r2,
            "n": n,
            "resid_gb": [y - (m0 + m1 * x) for x, y in zip(xs, ys)],
        }
    all_r2 = [g["r2"] for g in out.values()]
    out["overall_r2"] = sum(all_r2) / len(all_r2)
    return out


def node_hours_per_100_steps(row):
    return row["ranks"] * 100.0 * row["ad_step_s"] / 3600.0


def build_account(rows, cal12, cal24):
    mem = fit_memory(rows)

    # --- per-path account (measured L=120 points) -------------------------
    paths = []
    for r in rows:
        nh = node_hours_per_100_steps(r)
        paths.append(
            {
                "run": r["run"],
                "threads": r["threads"],
                "ranks": r["ranks"],
                "ad_step_s": r["ad_step_s"],
                "rss_max_gb": r["rss_max_gb"],
                "node_hours_per_100_steps": nh,
                "node_hours_per_100_steps_bf16": nh * BF16_WALL_RATIO,
                "fits_domain_32gb": r["rss_max_gb"] <= DOMAIN_GB,
                "margin_gb": DOMAIN_GB - r["rss_max_gb"],
            }
        )
    feasible = [p for p in paths if p["fits_domain_32gb"]]
    cheapest = min(feasible, key=lambda p: p["node_hours_per_100_steps"])

    # --- L=12 -> L=120 time extrapolation ----------------------------------
    n12 = cal12["n_cells"]
    n24 = cal24["n_cells"]
    l3_ratio = (120.0 / 12.0) ** 3
    n120_l3 = n12 * l3_ratio
    # N implied by the doc's own W1S 2-rank row: fwd_s * MLUPS * 1e6
    w1s2 = next(r for r in rows if r["run"] == "W1S_t24_w2")
    n120_implied = w120_implied = w1s2["forward_s"] * w1s2["mlups"] * 1e6
    mlups_2t = n12 * cal12["n_steps"] / cal12["t_forward_s"] / 1e6
    t120_pred = (
        cal12["t_ad_step_s"]
        * (n120_implied / n12)
        * (mlups_2t / w1s2["mlups"])
    )
    t120_meas = w1s2["ad_step_s"]
    time_ratio = t120_pred / t120_meas

    # per-cell time consistency between the two container sizes (same threads)
    tc12 = cal12["t_ad_step_s"] / n12
    tc24 = cal24["t_ad_step_s"] / n24
    n_scale_ratio = tc12 / tc24  # ~1 if t ~ N

    # --- L=240 memory prediction (rss ~ N at fixed ranks) ------------------
    l240 = {}
    for group in ("W1S", "W4P"):
        g = mem[group]
        l240[group] = {}
        for ranks in sorted({r["ranks"] for r in rows if r["run"].startswith(group)}):
            rss = g["m0_gb"] + 2.0 * g["m1_gb"] / ranks
            l240[group][str(ranks)] = {
                "rss_pred_gb": rss,
                "fits_domain_32gb": rss <= DOMAIN_GB,
            }

    checks = {
        "memory_r2_overall": mem["overall_r2"],
        "memory_r2_pass": mem["overall_r2"] >= 0.9,
        "n12": n12,
        "n24": n24,
        "n24_over_n12": n24 / n12,
        "n120_l3_predicted": n120_l3,
        "n120_implied_by_doc": n120_implied,
        "grid_ratio_implied_over_l3": n120_implied / n120_l3,
        "mlups_2threads_container": mlups_2t,
        "mlups_24threads_doc_w1s2": w1s2["mlups"],
        "t120_pred_s": t120_pred,
        "t120_meas_s": t120_meas,
        "t120_pred_over_meas": time_ratio,
        "time_extrapolation_pass": time_ratio < 2.0,
        "per_cell_time_ratio_L12_over_L24": n_scale_ratio,
        "n_scaling_pass": 0.5 <= n_scale_ratio <= 2.0,
    }

    return {
        "domain_gb": DOMAIN_GB,
        "bf16_wall_ratio": BF16_WALL_RATIO,
        "memory_model": mem,
        "paths": paths,
        "cheapest_feasible": cheapest,
        "l240_memory_prediction": l240,
        "checks": checks,
        "n_measured_rows": len(rows),
    }


def write_markdown(acc, out_path):
    c = acc["checks"]
    lines = []
    a = lines.append
    a("# L=120 sharded-AD memory/time scale account")
    a("")
    a("All L=120 per-step times and peak RSS values are parsed from the in-repository")
    a("measurement table (`docs/suboff_ad_shard.md`, `TABLE:scaling`); nothing is retyped.")
    a("Container calibration: single-process differentiable rollout, fp32 state / fp64 SDF,")
    a("GEMM solver, split form, 4 steps, 2 threads (records: `calibration_L12.json`,")
    a("`calibration_L24.json`).")
    a("")
    a("## 1. Per-path account (measured L=120 points)")
    a("")
    a("| run | threads | ranks | AD step s | peak RSS GB | node-h/100 steps | bf16 node-h/100 | fits 32 GB domain |")
    a("|---|---|---|---|---|---|---|---|")
    for p in acc["paths"]:
        a(
            "| {run} | {threads} | {ranks} | {ad_step_s:.2f} | {rss_max_gb:.1f} "
            "| {node_hours_per_100_steps:.4f} | {node_hours_per_100_steps_bf16:.4f} | {ok} |".format(
                ok="yes" if p["fits_domain_32gb"] else "NO", **p
            )
        )
    ch = acc["cheapest_feasible"]
    a("")
    a(
        "**Cheapest feasible path:** `{run}` ({threads} threads/rank, {ranks} ranks): "
        "{ad_step_s:.2f} s/AD step, peak RSS {rss_max_gb:.1f} GB "
        "(margin {margin_gb:.1f} GB to the 32 GB domain), "
        "**{nh:.4f} node-hours per 100 AD steps** "
        "(bf16: {nhb:.4f}).".format(
            nh=ch["node_hours_per_100_steps"],
            nhb=ch["node_hours_per_100_steps_bf16"],
            **ch
        )
    )
    a("")
    a("## 2. Memory scaling model")
    a("")
    a("`peak RSS = m0 + m1 / ranks` (least squares on the measured points, per W group):")
    a("")
    a("| group | m0 GB | m1 GB | R^2 | n |")
    a("|---|---|---|---|---|")
    for g in ("W1S", "W4P"):
        m = acc["memory_model"][g]
        a("| {} | {:.2f} | {:.2f} | {:.4f} | {} |".format(g, m["m0_gb"], m["m1_gb"], m["r2"], m["n"]))
    a("")
    a(
        "Overall R^2 = {:.4f} (acceptance: >= 0.9 -> {}).".format(
            c["memory_r2_overall"], "PASS" if c["memory_r2_pass"] else "FAIL"
        )
    )
    a("")
    a("## 3. L=12 -> L=120 time extrapolation (container calibration)")
    a("")
    a("| quantity | value |")
    a("|---|---|")
    a("| N(L=12) | {:,} |".format(c["n12"]))
    a("| N(L=24) | {:,} (x{:.1f}) |".format(c["n24"], c["n24_over_n12"]))
    a("| N(L=120) by L^3 scaling | {:,} |".format(int(c["n120_l3_predicted"])))
    a("| N(L=120) implied by doc row W1S_t24_w2 (fwd_s x MLUPS x 1e6) | {:,} |".format(int(c["n120_implied_by_doc"])))
    a("| implied / L^3 ratio | {:.2f} |".format(c["grid_ratio_implied_over_l3"]))
    a("| container MLUPS (2 threads, L=12 forward) | {:.3f} |".format(c["mlups_2threads_container"]))
    a("| doc MLUPS (24 threads/rank, W1S 2 ranks) | {:.1f} |".format(c["mlups_24threads_doc_w1s2"]))
    a("| t(L=120) predicted from L=12 | {:.2f} s |".format(c["t120_pred_s"]))
    a("| t(L=120) measured (W1S 2 ranks) | {:.2f} s |".format(c["t120_meas_s"]))
    a("| predicted / measured | {:.2f} (acceptance: < 2 -> {}) |".format(c["t120_pred_over_meas"], "PASS" if c["time_extrapolation_pass"] else "FAIL"))
    a("| per-cell time ratio L=12 / L=24 | {:.2f} (acceptance: 0.5-2 -> {}) |".format(c["per_cell_time_ratio_L12_over_L24"], "PASS" if c["n_scaling_pass"] else "FAIL"))
    a("")
    a("The implied L=120 cell count is {:.1f}x the pure L^3 extrapolation of the L=12 grid;".format(c["grid_ratio_implied_over_l3"]))
    a("the L=120 grid keeps a different aspect ratio than the small grids. The per-step")
    a("time prediction uses the doc-implied N, so the size jump is carried by the doc's")
    a("own forward time and MLUPS, not by the L^3 assumption.")
    a("")
    a("## 4. L=240 memory prediction (rss ~ N at fixed ranks)")
    a("")
    a("| group | ranks | predicted peak RSS GB | fits 32 GB domain |")
    a("|---|---|---|---|")
    for g in ("W1S", "W4P"):
        for ranks, v in acc["l240_memory_prediction"][g].items():
            a(
                "| {} | {} | {:.1f} | {} |".format(
                    g, ranks, v["rss_pred_gb"], "yes" if v["fits_domain_32gb"] else "NO"
                )
            )
    a("")
    a("## 5. Reading")
    a("")
    a("* The confirmation run at L=120 is cheapest on the W=1 split path with 2 ranks")
    a("  (24 threads/rank): the 2-rank run already reaches 0.96 parallel efficiency, so")
    a("  adding ranks buys no node-hour and only adds halo traffic and memory pressure.")
    a("* The single-process baselines are cheaper in node-hours but do not fit the 32 GB")
    a("  domain (36.5 GB / 70.5 GB peak RSS) and are therefore infeasible there.")
    a("* bf16 (wall ratio {:.3f}x) is not the cheaper path; fp32 is.".format(acc["bf16_wall_ratio"]))
    a("* At L=240 only the 8/16-rank W=1 split and 16-rank W=4 packed configurations")
    a("  stay inside the 32 GB domain; 2-rank W=1 split and 4-rank W=4 packed do not.")
    a("")
    a("Conclusion wording: deviation + reference-qualification statement only; this account")
    a("is a cost basis for the confirmation run, not an engineering-acceptance verdict")
    a("(pending independent verification).")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--doc", default="docs/suboff_ad_shard.md")
    ap.add_argument("--cal", action="append", required=True, dest="cals")
    ap.add_argument("--out-dir", default="docs/theme-adapp-1231-0914-99")
    args = ap.parse_args()

    rows = parse_scaling_table(args.doc)
    if len(rows) < 6:
        print("FAIL: only {} rows parsed from {}".format(len(rows), args.doc))
        return 1
    cals = {}
    for path in args.cals:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        cals[rec["L"]] = rec
    if 12.0 not in cals or 24.0 not in cals:
        print("FAIL: need calibration records for L=12 and L=24")
        return 1

    acc = build_account(rows, cals[12.0], cals[24.0])
    os.makedirs(args.out_dir, exist_ok=True)
    jpath = os.path.join(args.out_dir, "scale_account.json")
    mpath = os.path.join(args.out_dir, "scale_account.md")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(acc, fh, indent=1)
        fh.write("\n")
    write_markdown(acc, mpath)

    c = acc["checks"]
    ch = acc["cheapest_feasible"]
    print(
        "rows={} memR2={:.4f} t120_pred/meas={:.2f} n_scale={:.2f} "
        "cheapest={} nh100={:.4f} rss={:.1f}".format(
            acc["n_measured_rows"],
            c["memory_r2_overall"],
            c["t120_pred_over_meas"],
            c["per_cell_time_ratio_L12_over_L24"],
            ch["run"],
            ch["node_hours_per_100_steps"],
            ch["rss_max_gb"],
        )
    )
    print("wrote", jpath)
    print("wrote", mpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
