#!/usr/bin/env python3
"""Figures for the X73 root-cause report, generated from the lane artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy"


def load(name: str) -> dict:
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def peak_speed_figure(output: Path, dpi: int = 130) -> None:
    sweep = load("X73_kernel_sweep.json")
    long_runs = load("X73_kernel_long_runs.json")["runs"]
    series: dict[str, list[float]] = {}
    for case in sweep["nested_finest"]["cases"]:
        if case["label"] in {"base_slip_activation1", "slip_activation0", "stationary_mode",
                             "frozen_wall_velocity", "pure_bounce_back_q_half"}:
            series[case["label"]] = [record["peak_speed"] for record in case["records"]]
    for name, run in long_runs.items():
        series[name] = [record["peak_speed"] for record in run["records"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for label, values in sorted(series.items()):
        ax.plot(range(1, len(values) + 1), values, label=label, linewidth=1.6)
    ax.axhline(0.06, color="black", linestyle=":", linewidth=1.0, label="inflow speed")
    ax.set_xlabel("step")
    ax.set_ylabel("peak lattice speed")
    ax.set_title("Single-level wall-kernel probe at the finest-level parameters")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def field_figure(output: Path, dpi: int = 130) -> None:
    fields = load("X73_kernel_fields.json")["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 4.6), sharex=True, sharey=True)
    for column, (name, run) in enumerate(sorted(fields.items())):
        slice_data = run["final_slice"]
        density = slice_data["density"]
        speed = slice_data["speed"]
        solid = slice_data["solid"]
        extent = [0, len(density[0]), 0, len(density)]
        for row, (field, title) in enumerate(((density, "density"), (speed, "speed"))):
            ax = axes[row][column]
            image = ax.imshow(field, origin="lower", extent=extent, aspect="auto", cmap="viridis")
            ax.contour(solid, levels=[0.5], colors="white", linewidths=0.8, origin="lower",
                       extent=extent)
            ax.set_title(f"{name}: {title} at step {run['steps_completed']}", fontsize=8)
            fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    peak_speed_figure(args.outdir / "x73_peak_speed.png", dpi=args.dpi)
    field_figure(args.outdir / "x73_fields.png", dpi=args.dpi)
    print("wrote", sorted(p.name for p in args.outdir.glob("x73_*.png")))


if __name__ == "__main__":
    main()
