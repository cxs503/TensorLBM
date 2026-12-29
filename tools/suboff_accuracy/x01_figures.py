#!/usr/bin/env python3
"""Figures for the X01 SUBOFF geometry-fidelity / C_T-normalisation audit.

Reads the audit JSON produced by ``x01_geometry_fidelity.py`` and writes two
PNG figures.  No number is typed by hand: every curve comes from the JSON or
from in-repo functions.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x01_figures.py \
        --json docs/suboff_accuracy/X01_geometry_fidelity.json --out /tmp/x01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tensorlbm.suboff_reference_data import compute_ittc1957_cf  # noqa: E402


def figure_geometry(audit: dict, path: Path) -> None:
    rows = audit["voxel_ladder"]
    length = np.array([r["length_lu"] for r in rows])
    vol = np.array([r["volume_ratio"] for r in rows])
    face = np.array([r["area_face_ratio"] for r in rows])
    proj = np.array([r["area_proj_ratio"] for r in rows])
    rough = np.array([r["rough_rms_over_diameter"] for r in rows]) * 100.0
    closed = rows[0]["area_face_ratio_closed_form"]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    ax = axes[0]
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.plot(length, vol, "o-", label="displacement $V_{vox}/V_{an}$")
    ax.plot(length, proj, "s-", label="normal-corrected area $A_{proj}/A_{an}$")
    ax.plot(length, face, "^-", label="staircase face area $A_{face}/A_{an}$")
    ax.axhline(closed, color="C2", ls="--", lw=0.9, label=f"closed form {closed:.4f}")
    for key, prows in audit["phase_scan"].items():
        xs = [r["length_lu"] for r in prows if abs(r["phase_offset"] - 0.25) < 1e-9]
        ys = [r["volume_ratio"] for r in prows if abs(r["phase_offset"] - 0.25) < 1e-9]
        if xs:
            ax.plot(xs, ys, "o", mfc="none", color="C0", label="displacement, axis offset 0.25")
    ax.set_xlabel("hull length L (cells)")
    ax.set_ylabel("ratio to the analytic hull")
    ax.set_title("voxel geometry vs analytic hull")
    ax.legend(fontsize=6, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(length, rough, "o-", color="C3")
    ax.set_xlabel("hull length L (cells)")
    ax.set_ylabel("staircase roughness RMS / D (%)")
    ax.set_title("staircase roughness amplitude")
    ax.grid(alpha=0.3)
    for x, y in zip(length, rough):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), fontsize=7,
                    ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def figure_anchor(audit: dict, path: Path) -> None:
    ladder = audit["anchor"]["table14_bare_hull_ladder"]
    re = np.array([row["reynolds"] for row in ladder])
    ct_frozen = np.array([row["ct_exp_frozen_wsa"] for row in ladder])
    ct_analytic = np.array([row["ct_exp_analytic_wsa"] for row in ladder])
    re_grid = np.logspace(np.log10(re.min() * 0.9), np.log10(re.max() * 1.1), 200)
    cf = np.array([compute_ittc1957_cf(float(r)) for r in re_grid])

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(re_grid, cf, "--", color="0.4", label="ITTC-1957 friction line $C_F$ (no form factor)")
    ax.plot(re, ct_frozen, "o-", label="Table 14 bare hull, frozen WSA 5.998 m$^2$")
    ax.plot(re, ct_analytic, "s", mfc="none", label="same points, analytic WSA 5.9916 m$^2$")
    ax.set_xscale("log")
    ax.set_xlabel("Re$_L$")
    ax.set_ylabel("resistance coefficient")
    ax.set_title("in-repo Table 14 anchor ladder and the area convention")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    audit = json.loads(args.json.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    figure_geometry(audit, args.out / "x01_geometry_error_vs_L.png")
    figure_anchor(audit, args.out / "x01_anchor_ladder.png")
    print("wrote", args.out / "x01_geometry_error_vs_L.png")
    print("wrote", args.out / "x01_anchor_ladder.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
