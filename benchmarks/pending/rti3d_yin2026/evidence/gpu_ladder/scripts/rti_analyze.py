"""Summarise RTI3D CAC run directories: ladder table, FP32-vs-FP64 check, grid-convergence table.

Usage: python rti_analyze.py <workdir> <run1> [<run2> ...] [--compare A B] [--conv NL_A:runA NL_B:runB ...]
Prints plain text; exit code 0 always (reporting tool, not a gate).
"""

import csv
import json
import math
import os
import sys

HIST_KEYS = (
    "spike_z_over_w",
    "bubble_z_over_w",
    "mixing_width_over_w",
    "mode_amplitude",
    "kinetic",
)


def load(work, name):
    d = os.path.join(work, name)
    r = json.load(open(os.path.join(d, "result.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "history.csv"))))
    return r, rows


def summary(work, name):
    r, rows = load(work, name)
    f = r["final"]
    m = r["meta"]
    cfg = m["config"]
    print(
        f"{name}: NL={cfg['nl']} shape={m['shape']} cells={m['shape'][0] * m['shape'][1] * m['shape'][2]} "
        f"dtype={m['dtype']} coll={cfg['collision']} dsm={cfg['dsm']} At={cfg['atwood']} Re={cfg['re']} "
        f"seed={cfg['seed']} steps={r['actual_steps']} wall={r['wall_seconds']:.1f}s "
        f"mlups={r['mlups_including_diagnostics_io']:.4f} ms/step={1000 * r['wall_seconds'] / max(r['actual_steps'], 1):.2f}"
    )
    print(
        f"   mem: estimate={m['memory_estimate_bytes'] / 2**30:.4f} GiB peak_alloc={r['gpu_peak_allocated'] / 2**30:.4f} GiB "
        f"peak_reserved={r['gpu_peak_reserved'] / 2**30:.4f} GiB  gpu={r['gpu_name']} cuda={r['cuda_version']} torch={m['torch']}"
    )
    print(
        f"   gates: health={r['health_pass']} failures={r['failures']} max_ma={r['max_ma']:.4e} "
        f"mass_rel_err={r['max_mass_error']:.2e} phi=[{min(float(x['phi_min']) for x in rows):.2e},"
        f"{max(float(x['phi_max']) for x in rows):.6f}] rho_min={min(float(x['rho_min']) for x in rows):.6f}"
    )
    print(
        f"   final t*={f['t_star']}: spike_z/w={f['spike_z_over_w']:.5f} bubble_z/w={f['bubble_z_over_w']:.5f} "
        f"width/w={f['mixing_width_over_w']:.5f} amp={f['mode_amplitude']:.5f} KE={f['kinetic']:.4e} "
        f"c_dsm={f['c_dsm']:.4e} nu_t_max={f['nu_t_max']:.3e}"
    )
    c = [float(x["c_dsm"]) for x in rows]
    k = [float(x["kinetic"]) for x in rows]
    print(
        f"   c_dsm range [{min(c):.3e}, {max(c):.3e}]  KE max {max(k):.4e} at t*={rows[k.index(max(k))]['t_star']}"
    )
    by_t = {round(float(x["t_star"]), 6): float(x["mode_amplitude"]) for x in rows}
    if all(t in by_t for t in (0.5, 1.0, 1.5)) and min(by_t.values()) > 0:
        s1 = math.log(by_t[1.0] / by_t[0.5]) / 0.5
        s2 = math.log(by_t[1.5] / by_t[1.0]) / 0.5
        print(
            f"   mode growth rate per t*: {s1:.4f} (t* 0.5-1.0), {s2:.4f} (t* 1.0-1.5); amp(0.5)={by_t[0.5]:.4f}"
        )
    for row in rows:
        if (
            abs(float(row["t_star"]) * 2 - round(float(row["t_star"]) * 2)) < 1e-9
            and float(row["t_star"]) > 0
        ):
            print(
                f"   t*={float(row['t_star']):.2f} spike={float(row['spike_z_over_w']):.4f} "
                f"bubble={float(row['bubble_z_over_w']):.4f} width={float(row['mixing_width_over_w']):.4f} "
                f"amp={float(row['mode_amplitude']):.4f} KE={float(row['kinetic']):.3e} c_dsm={float(row['c_dsm']):.3e}"
            )


def by_step(rows):
    return {int(round(float(x["step"]))): x for x in rows}


def compare(work, a, b, tol):
    ra, rowsa = load(work, a)
    rb, rowsb = load(work, b)
    sa, sb = by_step(rowsa), by_step(rowsb)
    common = sorted(set(sa) & set(sb))
    print(
        f"== FP check {a} ({ra['meta']['dtype']}) vs {b} ({rb['meta']['dtype']}), common samples={len(common)}, tol={tol:.0%}"
    )
    print(f"   final steps {ra['final']['step']} vs {rb['final']['step']}")
    ok_all = True
    for k in HIST_KEYS:
        scale = max(abs(float(sa[s][k])) for s in common if s > 0) or 1.0
        worst = max(
            (
                (abs(float(sa[s][k]) - float(sb[s][k])) / max(scale * 1e-3, abs(float(sa[s][k])))),
                s,
            )
            for s in common
            if s > 0
        )
        d0 = abs(float(sa[0][k]) - float(sb[0][k]))
        fa, fb = float(ra["final"][k]), float(rb["final"][k])
        dfinal = abs(fa - fb) / max(abs(fa), scale * 1e-3)
        ok = worst[0] <= tol and dfinal <= tol
        ok_all &= ok
        print(
            f"   {k:20s} max_hist_rel={worst[0]:.3e} @step {worst[1]}  final_rel={dfinal:.3e} "
            f"(final {fa:.6e} vs {fb:.6e})  init_absdiff={d0:.2e}  {'PASS' if ok else 'FAIL'}"
        )
    print(f"   overall: {'PASS' if ok_all else 'FAIL'}")
    print(
        f"   gates: {a} health={ra['health_pass']} mass={ra['max_mass_error']:.2e} ma={ra['max_ma']:.3e} | "
        f"{b} health={rb['health_pass']} mass={rb['max_mass_error']:.2e} ma={rb['max_ma']:.3e}"
    )
    print(
        f"   cost: {a} wall={ra['wall_seconds']:.1f}s peak={ra['gpu_peak_allocated'] / 2**30:.3f} GiB | {b} wall={rb['wall_seconds']:.1f}s peak={rb['gpu_peak_allocated'] / 2**30:.3f} GiB"
    )


def convergence(work, pairs):
    print(
        "== grid convergence (dimensionless histories at common t*; difference relative to the finer run)"
    )
    for pa, pb in pairs:
        ra, rowsa = load(work, pa)
        rb, rowsb = load(work, pb)
        ta = {round(float(x["t_star"]), 6): x for x in rowsa}
        tb = {round(float(x["t_star"]), 6): x for x in rowsb}
        common = sorted(set(ta) & set(tb))
        nla, nlb = ra["meta"]["config"]["nl"], rb["meta"]["config"]["nl"]
        print(
            f"-- NL={nla} ({pa}) vs NL={nlb} ({pb}): common t* samples={len(common)} range [{common[0] if common else None}, {common[-1] if common else None}]"
        )
        for t in (0.5, 1.0, 1.5):
            if t not in ta or t not in tb:
                continue
            line = f"   t*={t:.2f}:"
            for k in (
                "spike_z_over_w",
                "bubble_z_over_w",
                "mixing_width_over_w",
                "mode_amplitude",
                "kinetic",
            ):
                va, vb = float(ta[t][k]), float(tb[t][k])
                rel = abs(va - vb) / max(abs(vb), 1e-12)
                line += f" {k.split('_')[0]} {va:.4f}/{vb:.4f} ({rel:+.1%})"
            c1, c2 = float(ta[t]["c_dsm"]), float(tb[t]["c_dsm"])
            line += f" c_dsm {c1:.3e}/{c2:.3e}"
            print(line)
        for k in ("spike_z_over_w", "bubble_z_over_w", "mixing_width_over_w"):
            worst = max(
                (
                    abs(float(ta[t][k]) - float(tb[t][k])) / max(abs(float(tb[t][k])), 1e-12),
                    t,
                )
                for t in common
                if t >= 0.25
            )
            print(f"   max |Δ|/fine over t*>=0.25 for {k}: {worst[0]:.1%} at t*={worst[1]}")


def main():
    args = sys.argv[1:]
    work = args[0]
    names, comps, conv = [], [], []
    i = 1
    while i < len(args):
        if args[i] == "--compare":
            comps.append((args[i + 1], args[i + 2]))
            i += 3
        elif args[i] == "--conv":
            i += 1
            toks = []
            while i < len(args) and ":" in args[i] and not args[i].startswith("--"):
                toks.append(args[i].split(":", 1)[1])
                i += 1
            conv.extend((toks[j], toks[j + 1]) for j in range(0, len(toks) - 1, 2))
        else:
            if not args[i].startswith("--"):
                names.append(args[i])
            i += 1
    for n in names:
        try:
            summary(work, n)
        except Exception as e:  # report, do not hide
            print(f"{n}: cannot summarise: {type(e).__name__}: {e}")
    for a, b in comps:
        compare(work, a, b, 0.01)
    if conv:
        convergence(work, conv)


if __name__ == "__main__":
    main()
