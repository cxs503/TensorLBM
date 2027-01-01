#!/usr/bin/env python3
"""X325 figures: viscosity-recovery error vs deviation amplitude (operator probe) and the
full-step periodic shear-wave comparison.  Reads only the archived evidence JSON.

Usage::

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x325_make_figures.py \
        --evidence docs/suboff_accuracy/X325_shifted_bgk_precision.json --out /tmp/x325_figure.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="docs/suboff_accuracy/X325_shifted_bgk_precision.json")
    ap.add_argument("--out", default="/tmp/x325_figure.png")
    args = ap.parse_args(argv)

    d = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    rows = {r["config"]: r for r in d["probe"]["rows"]}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    for cname, color in (("anchor_L60", "tab:blue"), ("anchor_L40", "tab:orange")):
        r = rows[cname]
        eps = np.array([v["eps"] for v in r["arms"]["direct"].values()])
        for arm, ls, marker, lbl in (("direct", "-", "o", f"{cname} direct fp32"),
                                     ("shifted", "--", "s", f"{cname} shifted fp32")):
            e = np.array([abs(v["e"]) if v["e"] is not None else np.nan for v in r["arms"][arm].values()])
            mask = np.isfinite(e)
            ax.loglog(eps[mask], np.maximum(e[mask], 1e-6), ls, marker=marker, ms=4, color=color,
                      label=lbl)
        ax.axhline(0.05, color="gray", lw=1, ls=":")
        ax.text(1.2e-6, 0.055, "5% gate", fontsize=8, color="gray")
    ax.set_xlabel("deviation stress-moment amplitude eps")
    ax.set_ylabel("|viscosity recovery error e|")
    ax.set_title("Operator probe (one-cell collision): tau-0.5 = 6.2e-7 / 9.3e-7")
    ax.invert_xaxis()
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    labels, direct, shifted = [], [], []
    for row in d["shear_wave"]["rows"]:
        labels.append(f"{row['config']}\namp={row['amp']:.0e}")
        direct.append(abs(row["arms"]["direct"].get("e_vs_fp64") or np.nan))
        shifted.append(abs(row["arms"]["shifted"].get("e_vs_fp64") or np.nan))
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, direct, w, label="direct fp32", color="tab:red")
    ax.bar(x + w / 2, shifted, w, label="shifted fp32", color="tab:green")
    ax.set_yscale("log")
    ax.axhline(0.05, color="gray", lw=1, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("|e_vs_fp64| (full-step shear wave)")
    ax.set_title("Full-step periodic shear wave (collision + streaming)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(json.dumps({"figure": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
