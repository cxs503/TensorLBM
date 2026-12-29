#!/usr/bin/env python3
"""Render the X96 figure (three panels) from the evidence JSON files.

Usage::

    PYTHONPATH=$PWD/src python tools/suboff_accuracy/x96_figures.py \
        --dir docs/suboff_accuracy --out /tmp/x96_figure.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KERNEL_LABEL = {
    "bgk": "BGK",
    "bgk_smag": "BGK-Smagorinsky",
    "mrt": "MRT",
    "cumulant": "cumulant",
}
KERNEL_STYLE = {
    "bgk": ("o", "#1f77b4"),
    "bgk_smag": ("s", "#17becf"),
    "mrt": ("^", "#d62728"),
    "cumulant": ("D", "#ff7f0e"),
}


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tau_map = _load(args.dir / "X96_tau_map.json")
    seeded = _load(args.dir / "X96_seeded.json")
    smoke = _load(args.dir / "X96_production_smoke.json")
    if tau_map is None or seeded is None or smoke is None:
        raise SystemExit("missing evidence files")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    for kernel in ("bgk", "bgk_smag", "mrt", "cumulant"):
        rows = [r for r in tau_map["tau_map"] if r["kernel"] == kernel]
        marker, color = KERNEL_STYLE[kernel]
        ax.plot(
            [r["tau"] for r in rows],
            [max(r["max_growth_per_step"], 0.0) for r in rows],
            marker=marker,
            color=color,
            label=KERNEL_LABEL[kernel],
        )
    ax.axhspan(0.0, 1.0e-9, color="0.85", label="finite-difference noise floor")
    for tau, nu in ((0.50075, 2.5e-4), (0.5015, 5.0e-4), (0.503, 1.0e-3)):
        ax.axvline(tau, color="0.6", linestyle=":", linewidth=1.0)
    ax.set_xlabel("relaxation time tau")
    ax.set_ylabel("max |lambda| - 1 per step")
    ax.set_title("a) stability map, u=0.06, grid 80x32x32")
    ax.set_ylim(-5.0e-4, 1.05e-2)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    values = [r["predicted_rate_per_step"] for r in seeded["seeded"]]
    lo, hi = min(values) - 2.0e-3, max(values) + 2.0e-3
    ax.plot([lo, hi], [lo, hi], color="0.5", linestyle="--", label="identity")
    for kernel in ("bgk", "bgk_smag", "mrt", "cumulant"):
        rows = [r for r in seeded["seeded"] if r["kernel"] == kernel]
        marker, color = KERNEL_STYLE[kernel]
        ax.plot(
            [r["predicted_rate_per_step"] for r in rows],
            [r["measured_rate_per_step"] for r in rows],
            marker=marker,
            color=color,
            linestyle="none",
            label=KERNEL_LABEL[kernel],
        )
    ax.set_xlabel("predicted ln|lambda| per step")
    ax.set_ylabel("measured rate per step (seeded run)")
    ax.set_title("b) seeded validation, production collide+stream")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[2]
    for row in smoke["rows"]:
        marker, color = KERNEL_STYLE[row["kernel"]]
        blocks = row["ct_cv"]["blocks"]
        ax.semilogy(
            [b["start_step"] for b in blocks],
            [max(b["relative"], 1.0e-6) for b in blocks],
            marker=marker,
            color=color,
            label=KERNEL_LABEL[row["kernel"]],
        )
    ax.set_xlabel("first step of the 100-step block")
    ax.set_ylabel("period-2 amplitude / block mean")
    ax.set_title("c) production smoke, 32x16x16, 400 steps")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(json.dumps({"out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
