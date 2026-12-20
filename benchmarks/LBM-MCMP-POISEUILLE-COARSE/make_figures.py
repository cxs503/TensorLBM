"""Figures for LBM-MCMP-POISEUILLE-COARSE (mission 33658, round 2).

All data injected from JSON artifacts (no hand-copied numbers):
  runs/mcmp_poiseuille_coarse.json, runs/m33658_diagnostics.json, verdict.json

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_figures.py
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(_ROOT, "runs", "mcmp_poiseuille_coarse.json"))
    ap.add_argument("--diag", default=os.path.join(_ROOT, "runs", "m33658_diagnostics.json"))
    ap.add_argument("--verdict", default=os.path.join(_HERE, "verdict.json"))
    ap.add_argument("--out", default=os.path.join(_HERE, "figures", "results.png"))
    args = ap.parse_args(argv)

    run = json.load(open(args.run))
    diag = json.load(open(args.diag))
    verdict = json.load(open(args.verdict))

    ny = run["params"]["ny"]
    rows = list(range(ny))
    ycoord = [j - 0.5 for j in rows]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # ---- (a) velocity profile: analytic vs scored arm vs R1 arm ----------
    ax = axes[0][0]
    ref_prof = run["ref"]["profile"]
    got_prof = run["got"]["u_profile_mix"]
    ax.plot(ref_prof, ycoord, "k-", lw=1.8, label="analytic two-layer")
    ax.plot(got_prof, ycoord, "o-", ms=3, lw=1.2, label="MCMP self/shift (scored)")
    d1 = {a["tag"]: a for a in diag["D1"]["arms"]}
    if "viscous_guo" in d1:
        ax.plot(
            d1["viscuous_guo" if "viscuous_guo" in d1 else "viscous_guo"]["u_profile_mix"],
            ycoord,
            "s--",
            ms=3,
            lw=1.0,
            label="MCMP viscous/guo (R1 arm)",
        )
    ax.set_xlabel("u_x,mix")
    ax.set_ylabel("y (wall coord, row j - 0.5)")
    ax.set_title(
        f"(a) velocity profile, H=16, M=3 (Q err {run['got']['Q_mix_rel_error'] * 100:+.1f}%)"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # ---- (b) alpha profile and interface position -----------------------
    ax = axes[0][1]
    alpha = run["got"]["alpha_profile"]
    ax.plot(rows, alpha, "o-", ms=3, lw=1.2, label="alpha (heavy fraction)")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.axvline(
        run["got"]["interface_crossing_initial_rows"],
        color="g",
        lw=1.0,
        ls="--",
        label=f"initial {run['got']['interface_crossing_initial_rows']:.2f} rows",
    )
    ax.axvline(
        run["got"]["interface_crossing_rows"],
        color="r",
        lw=1.0,
        ls="-.",
        label=f"final {run['got']['interface_crossing_rows']:.3f} rows",
    )
    ax.set_xlabel("row j")
    ax.set_ylabel("alpha")
    ax.set_title(
        f"(b) interface shift {run['got']['drift_rows']:+.3f} rows "
        f"({verdict['rel_error']['interface_position'] * 100:.2f}% > 5%)"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # ---- (c) spurious current ratio vs 0.005 bound (log) ----------------
    ax = axes[1][0]
    labels, vals = [], []
    for tag in ("viscous_guo", "self_shift", "self_guo", "viscous_shift"):
        if tag in d1:
            labels.append("D1 " + tag.replace("_", "/"))
            vals.append(d1[tag]["S_over_umax"])
    for a in diag["D3"]["arms"]:
        labels.append("D3 " + a["tag"].lower())
        vals.append(a["S_over_umax"])
    d4 = diag["D4"]
    labels.append("D4 free-energy")
    vals.append(d4["S_over_umax"])
    colors = ["tab:gray", "tab:red", "tab:orange", "tab:brown", "tab:blue", "tab:cyan", "tab:green"]
    xs = range(len(labels))
    ax.bar(xs, vals, color=colors[: len(vals)])
    ax.set_yscale("log")
    ax.axhline(0.005, color="k", lw=1.2, ls="--", label="bound 0.005")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("S / u_max,mix")
    ax.set_title("(c) spurious transverse current ratio")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    # ---- (d) interface position rel error vs 5% tol ---------------------
    ax = axes[1][1]
    labels2, vals2 = [], []
    for tag in ("viscous_guo", "self_shift", "self_guo", "viscous_shift"):
        if tag in d1:
            labels2.append("D1 " + tag.replace("_", "/"))
            vals2.append(d1[tag]["interface_rel_error"] * 100.0)
    for a in diag["D3"]["arms"]:
        labels2.append("D3 " + a["tag"].lower())
        vals2.append(a["interface_rel_error"] * 100.0)
    labels2.append("D4 free-energy")
    vals2.append(d4["interface_rel_error"] * 100.0)
    xs2 = range(len(labels2))
    ax.bar(xs2, vals2, color=colors[: len(vals2)])
    ax.axhline(5.0, color="k", lw=1.2, ls="--", label="tol 5%")
    ax.set_xticks(list(xs2))
    ax.set_xticklabels(labels2, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("interface position rel error [%]")
    ax.set_title("(d) interface position error (scored arm FAIL)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    fig.suptitle(
        f"LBM-MCMP-POISEUILLE-COARSE R2 (m{verdict['mission_id']}) verdict={verdict['verdict']}: "
        "SC-MCMP BGK + G_12=-2.5 cannot meet the spurious-current gate",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
