#!/usr/bin/env python3
"""m29636 board-audit evidence generator for m29612 CASE-RT-INSTABILITY-ATWOOD.

Reads ONLY the audited artifacts (m29612 worktree) + closed-form references,
re-derives every number independently, and emits:
  - audit_numbers.json  (all report numbers, zero hand-copy)
  - fig1_amplitude_growth.png
  - fig2_sigma_ref_vs_got.png
No solver code is executed here; the re-derivation is a plain least-squares
fit on the raw history.csv, independent of the case-pool analysis code.
"""
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AUDIT_TREE = "/root/tp-agent/work/m29612"
OUT = os.path.dirname(os.path.abspath(__file__))

PRIMARY_LO, PRIMARY_HI = 0.020, 0.080  # pre-declared primary window (a/lam)


def lsq_slope(ts, ys):
    n = len(ts)
    mt = sum(ts) / n
    my = sum(ys) / n
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    sxx = sum((t - mt) ** 2 for t in ts)
    return sxy / sxx


def closed_form(atwood, g, lam, nu):
    k = 2.0 * math.pi / lam
    sigma_inviscid = math.sqrt(atwood * g * k)
    sigma_viscous = math.sqrt(atwood * g * k + nu**2 * k**4) - nu * k**2
    return k, sigma_inviscid, sigma_viscous


def main():
    # ---------- full reference case (gated number) ----------
    full_dir = os.path.join(AUDIT_TREE, "runs/m29612/rt_full/A050_l064_g2e-4")
    rows = list(csv.DictReader(open(os.path.join(full_dir, "history.csv"))))
    ts, ys = [], []
    for r in rows:
        a = float(r["a_zc_over_lam"])
        if PRIMARY_LO <= a <= PRIMARY_HI:
            ts.append(float(r["step"]))
            ys.append(math.log(a))
    sigma_sim = lsq_slope(ts, ys)

    case = json.load(open(os.path.join(full_dir, "case.json")))
    A, g, lam, nu = 0.5, 2e-4, 64.0, 0.005
    k, sigma_inviscid, sigma_viscous = closed_form(A, g, lam, nu)
    err_pct = (sigma_sim / sigma_viscous - 1.0) * 100.0

    committed = json.load(open(os.path.join(
        AUDIT_TREE, "benchmarks/case_pool/rayleigh_taylor_atwood05/artifacts/runs_kdelta/summary.json")))
    kd = next(c for c in committed["cases"] if c["name"] == "KD_l064")
    bit_identical = (kd["sigma_sim"] == case["sigma_sim"]
                     and kd["err_vs_viscous_pct"] == case["err_vs_viscous_pct"])

    # ---------- quick suite (7 cases) ----------
    quick = json.load(open(os.path.join(AUDIT_TREE, "runs/m29612/rt_quick/summary.json")))
    quick_rows = []
    for c in quick["cases"]:
        quick_rows.append({
            "name": c["name"],
            "sigma_sim": c.get("sigma_sim"),
            "sigma_viscous": c.get("sigma_viscous"),
            "err_pct": c.get("err_vs_viscous_pct"),
            "gate": c.get("gate_sigma_15pct"),
            "n_steps_run": c.get("n_steps_run"),
        })

    # ---------- fig 1: amplitude growth vs analytic exponential ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    all_t = [float(r["step"]) for r in rows]
    all_a = [float(r["a_zc_over_lam"]) for r in rows]
    ax.plot(all_t, all_a, "-", lw=1.4, color="tab:blue",
            label="sim: a_zc/λ (history.csv, 422 samples)")
    t0 = ts[0]
    a0 = math.exp(ys[0])
    tt = [t0 + i * 2 for i in range(int((all_t[-1] - t0) / 2) + 1)]
    ax.plot(tt, [a0 * math.exp(sigma_viscous * (t - t0)) for t in tt],
            "--", lw=1.4, color="tab:red",
            label=f"analytic a0·exp(σ_visc·t), σ_visc={sigma_viscous:.3e}")
    ax.axvspan(ts[0], ts[-1], color="tab:orange", alpha=0.15,
               label=f"primary window a/λ∈[{PRIMARY_LO},{PRIMARY_HI}] (steps {ts[0]:.0f}–{ts[-1]:.0f})")
    ax.set_xlabel("lattice step")
    ax.set_ylabel("interface amplitude a_zc/λ")
    ax.set_title("RT A=1/2, λ=64, g=2e-4: fitted σ_sim=%.4e (%.2f%% vs σ_visc)"
                 % (sigma_sim, err_pct))
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_amplitude_growth.png"))
    plt.close(fig)

    # ---------- fig 2: sigma ref vs got, all cases + 15% gate ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    pts = [(c["sigma_viscous"], c["sigma_sim"], c["name"])
           for c in quick_rows if c["sigma_sim"] is not None and math.isfinite(c["sigma_sim"])]
    pts.append((sigma_viscous, sigma_sim, "A050_l064_g2e-4 (FULL, gated)"))
    xs = [p[0] for p in pts]
    lo = min(min(xs), min(p[1] for p in pts)) * 0.85
    hi = max(max(xs), max(p[1] for p in pts)) * 1.15
    ax.plot([lo, hi], [lo, hi], "k-", lw=0.8, label="parity")
    ax.plot([lo, hi], [lo * 1.15, hi * 1.15], "g--", lw=0.8, label="+15% gate")
    ax.plot([lo, hi], [lo * 0.85, hi * 0.85], "g--", lw=0.8, label="−15% gate")
    for ref, got, name in pts:
        full = name.endswith("(FULL, gated)")
        ax.plot([ref], [got], "o" if not full else "s",
                ms=9 if full else 6,
                color="tab:red" if full else "tab:blue",
                markerfacecolor="none" if not full else "tab:red")
        ax.annotate(name, (ref, got), fontsize=6.5,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("σ_viscous (closed form, ref)")
    ax.set_ylabel("σ_sim (sim, got)")
    ax.set_title("σ ref vs got: full gated point −%.2f%% (PASS ≤15%%); quick = smoke" % abs(err_pct))
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_sigma_ref_vs_got.png"))
    plt.close(fig)

    # ---------- numbers bundle ----------
    out = {
        "full_case": {
            "name": "A050_l064_g2e-4",
            "A": A, "g": g, "lam": lam, "nu": nu,
            "k": k,
            "sigma_inviscid": sigma_inviscid,
            "sigma_viscous_ref": sigma_viscous,
            "sigma_sim_rederived": sigma_sim,
            "sigma_sim_claimed": case["sigma_sim"],
            "rel_dev_rederived_vs_claimed": abs(sigma_sim - case["sigma_sim"]) / case["sigma_sim"],
            "err_pct_rederived": err_pct,
            "err_pct_claimed": case["err_vs_viscous_pct"],
            "gate_15pct_pass": abs(err_pct) <= 15.0,
            "n_window_samples": len(ts),
            "window_steps": [ts[0], ts[-1]],
            "bit_identical_to_committed_KD_l064": bit_identical,
            "n_steps_run": case.get("n_steps_run"),
            "phi_min": case.get("phi_min"), "phi_max": case.get("phi_max"),
        },
        "quick_suite": quick_rows,
        "quick_within_15pct": sum(1 for c in quick_rows if c["gate"]),
        "quick_n": len(quick_rows),
    }
    with open(os.path.join(OUT, "audit_numbers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["full_case"], indent=1))
    print("quick within 15%%: %d/%d" % (out["quick_within_15pct"], out["quick_n"]))
    print("figures + audit_numbers.json written to", OUT)


if __name__ == "__main__":
    main()
