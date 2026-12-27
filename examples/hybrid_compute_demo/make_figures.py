"""Figures for the hybrid compute demo report (generated from the evidence JSONs).

  fig_utilisation.svg   per-domain busy fraction over time, solo vs concurrent
  fig_ledger.svg        utilisation / effective efficiency / wasted core-seconds

Usage:
  python3 make_figures.py --evidence <dir> --out-dir <dir> [--png]
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"solo": "#888888", "conc_r1": "#1f77b4", "conc_r2": "#2ca02c",
          "conc_r3": "#d62728"}


def load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def scales(ev: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(ev)):
        if name.startswith("p2_") and name.endswith("_metrics.json"):
            out.append(name[3:-13])
    return out


def fig_utilisation(ev: str, out_dir: str, png: bool, dpi: int = 140) -> bool:
    sc = scales(ev)
    if not sc:
        return False
    fig, axes = plt.subplots(1, len(sc), figsize=(5.2 * len(sc), 3.6), squeeze=False)
    for ax, s in zip(axes[0], sc):
        m = load(os.path.join(ev, "p2_%s_metrics.json" % s))
        if not m:
            continue
        for phase, ph in sorted(m.get("phases", {}).items()):
            series = ph.get("util_series_10s") or {}
            if not series:
                continue
            xs = sorted(series, key=lambda k: int(k))
            mean = [sum(series[b].values()) / max(1, len(series[b])) for b in xs]
            ax.plot([int(b) * 10 for b in xs], mean, label=phase,
                    color=COLORS.get(phase), linewidth=1.4)
        ax.set_title("scale: %s" % s, fontsize=10)
        ax.set_xlabel("time in the window (s)")
        ax.set_ylabel("mean busy fraction of the sampled domains")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_utilisation.svg"))
    if png:
        fig.savefig(os.path.join(out_dir, "fig_utilisation.png"), dpi=dpi)
    plt.close(fig)
    return True


def fig_ledger(ev: str, out_dir: str, png: bool, dpi: int = 140) -> bool:
    sc = scales(ev)
    if not sc:
        return False
    labels, util, waste, eff = [], [], [], []
    for s in sc:
        m = load(os.path.join(ev, "p2_%s_metrics.json" % s))
        if not m:
            continue
        for phase, w in sorted(m.get("waste_ledger", {}).items()):
            labels.append("%s\n%s" % (s, phase))
            util.append(w.get("cpu_weighted_util") or 0.0)
            waste.append(w.get("waste_core_s") or 0.0)
        ee = m.get("effective_efficiency", {})
        for phase, groups in sorted(ee.items()):
            for g, v in sorted(groups.items()):
                eff.append((("%s %s %s" % (s, phase, g)), v.get("efficiency") or 0.0))
    if not labels:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    axes[0].bar(range(len(labels)), util, color="#1f77b4")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("cpu-weighted utilisation")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(range(len(labels)), [w / 3600.0 for w in waste], color="#d62728")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("wasted compute (core-hours)")
    axes[1].grid(alpha=0.3, axis="y")
    if eff:
        axes[2].bar(range(len(eff)), [v for _, v in eff], color="#2ca02c")
        axes[2].set_xticks(range(len(eff)))
        axes[2].set_xticklabels([k for k, _ in eff], fontsize=6, rotation=90)
        axes[2].set_ylabel("effective efficiency (conc / solo)")
        axes[2].axhline(0.85, color="k", linestyle="--", linewidth=0.8)
        axes[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_ledger.svg"))
    if png:
        fig.savefig(os.path.join(out_dir, "fig_ledger.png"), dpi=dpi)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--png", action="store_true", help="also write .png copies")
    ap.add_argument("--dpi", type=int, default=140, help="dpi of the .png copies")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ok1 = fig_utilisation(a.evidence, a.out_dir, a.png, a.dpi)
    ok2 = fig_ledger(a.evidence, a.out_dir, a.png, a.dpi)
    print("figures: utilisation=%s ledger=%s" % (ok1, ok2))
    return 0 if (ok1 or ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
