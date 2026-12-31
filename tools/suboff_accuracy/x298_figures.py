#!/usr/bin/env python3
"""Figures for the X298 resolution audit of the X04 longitudinal phase claim.

All plotted numbers are read from the committed artifact
``docs/suboff_accuracy/X298_phase_resolution_audit.json``; the mask panels are
rebuilt from the production mask builder with the same placement rule as the
audit tool.  PNG files are written to ``--out-dir`` (outside the repository by
default) because they are report material, not committed evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, SuboffHullType, build_suboff_mask

ARTIFACT = Path("docs/suboff_accuracy/X298_phase_resolution_audit.json")
METRICS = ("volume_ratio", "area_proj_ratio", "area_face_ratio")
LABELS = {
    "volume_ratio": "volume ratio",
    "area_proj_ratio": "normal-corrected area ratio",
    "area_face_ratio": "staircase face-count area ratio",
}
COLORS = {
    "volume_ratio": "#1f77b4",
    "area_proj_ratio": "#d62728",
    "area_face_ratio": "#2ca02c",
}


def _mask(length: float, offset_x: float, offset_y: float, offset_z: float) -> np.ndarray:
    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    cx = 0.35 * nx + offset_x
    cy = ny / 2.0 + offset_y
    cz = nz / 2.0 + offset_z
    mask, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=length,
        device="cpu",
        config=SuboffConfig(),
    )
    return np.asarray(mask.numpy(), dtype=bool)


def _summaries(audit: dict[str, Any]) -> dict[str, dict[float, dict[str, Any]]]:
    table: dict[str, dict[float, dict[str, Any]]] = {metric: {} for metric in METRICS}
    for item in audit["summaries"]:
        table[item["metric"]][float(item["length_lu"])] = item
    return table


def figure_spread_decay(audit: dict[str, Any], path: Path) -> None:
    table = _summaries(audit)
    lengths = sorted(table["volume_ratio"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    for metric in METRICS:
        spreads = [table[metric][length]["spread"] for length in lengths]
        exponent = audit["verdicts"]["decay_exponents"][metric]
        ax.loglog(
            lengths,
            spreads,
            marker="o",
            color=COLORS[metric],
            label=f"{LABELS[metric]} (8-phase, slope -{exponent:.2f})",
        )
    fine = audit["exploratory_robustness"]["fine_x_sweep"]
    for length_key, block in sorted(fine.items()):
        length = float(length_key)
        for metric in METRICS:
            ax.loglog(
                [length],
                [block["spreads"][metric]],
                marker="s",
                markerfacecolor="none",
                color=COLORS[metric],
                linestyle="none",
            )
    threshold = audit["constants"]["material_spread"]
    ax.axhline(threshold, color="k", linestyle="--", linewidth=1.0)
    ax.text(
        lengths[0],
        threshold * 1.15,
        f"pre-registered materiality threshold {threshold:g}",
        fontsize=8,
    )
    transverse = audit["transverse_context_L240"]
    ax.plot(
        [240.0],
        [transverse["area_proj_spread"]],
        marker="^",
        color="#9467bd",
        linestyle="none",
    )
    ax.annotate(
        "transverse y/z spread at L=240\n(X94 grid, cross-referenced)",
        xy=(240.0, transverse["area_proj_spread"]),
        xytext=(70.0, transverse["area_proj_spread"] * 1.2),
        fontsize=8,
        color="#9467bd",
        arrowprops={"arrowstyle": "->", "color": "#9467bd"},
    )
    ax.set_xlabel("hull length L (lattice cells)")
    ax.set_ylabel("x-phase spread of the metric (ratio units)")
    ax.set_title("Longitudinal lattice-phase lever versus resolution (squares: 32-phase sweep)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_phase_profiles(audit: dict[str, Any], path: Path) -> None:
    rows = audit["rows"]
    lengths = sorted({float(row["length_lu"]) for row in rows})
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), dpi=140, sharex=True)
    for metric, ax in zip(("area_proj_ratio", "volume_ratio"), axes):
        for length in lengths:
            selected = sorted(
                (row for row in rows if float(row["length_lu"]) == length),
                key=lambda row: float(row["offset_x"]),
            )
            ax.semilogy(
                [float(row["offset_x"]) for row in selected],
                [abs(float(row[metric]) - 1.0) for row in selected],
                marker="o",
                markersize=3,
                label=f"L={length:.0f}",
            )
        ax.axhline(
            audit["constants"]["material_spread"],
            color="k",
            linestyle="--",
            linewidth=1.0,
        )
        ax.set_ylabel(f"|{LABELS[metric]} - 1|")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8, ncol=5)
    axes[1].set_xlabel("longitudinal lattice phase (cells)")
    axes[0].set_title(
        "Absolute deviation from the analytic reference versus x-phase at y=z=0 "
        "(dashed: materiality threshold)"
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_mask_phase(length: float, path: Path) -> None:
    phases = (0.0, 0.5)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), dpi=140)
    for ax, phase in zip(axes, phases):
        mask = _mask(length, phase, 0.0, 0.0)
        section = mask[:, mask.shape[1] // 2, :]
        ax.imshow(section, origin="lower", cmap="Greys", interpolation="nearest")
        columns = np.nonzero(section.any(axis=0))[0]
        ax.axvline(float(columns[0]) - 0.5, color="#d62728", linewidth=0.8)
        ax.set_title(
            f"solid mask x-z section, L={length:.0f}, x-phase {phase:.3f} "
            f"(first solid column {int(columns[0])})",
            fontsize=9,
        )
        ax.set_ylabel("z index")
    axes[1].set_xlabel("x index")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/x298_figs"))
    parser.add_argument("--mask-length", type=float, default=120.0)
    args = parser.parse_args(argv)
    audit = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_spread_decay(audit, args.out_dir / "x298_fig1_spread_decay.png")
    figure_phase_profiles(audit, args.out_dir / "x298_fig2_phase_profiles.png")
    figure_mask_phase(args.mask_length, args.out_dir / "x298_fig3_mask_phase.png")
    print(f"wrote 3 figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
