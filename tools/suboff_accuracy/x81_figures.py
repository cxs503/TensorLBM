#!/usr/bin/env python3
"""Figures for the X81 viscosity-floor minimal reproduction evidence.

Reads the evidence JSON written by ``x81_floor_minimal_repro.py build`` and
writes one PNG with two panels: the total force coefficient across the floor
ladder (with the 95 % interval of the block means) and the split of the total
into the wall-law friction component and the remaining bulk part.

    python3 x81_figures.py --evidence X81_floor_minimal_repro.json --out figure.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ONE_PLUS_K = 1.075


def ittc_cf(reynolds: float) -> float:
    return 0.075 / (np.log10(reynolds) - 2.0) ** 2


def _stationary(case: dict) -> bool:
    return bool(case["summary"]["stationarity"]["stationary"])


def _ci_half_width(case: dict) -> float:
    stat = case["summary"]["stationarity"]
    if stat["ci95_pct"] is None or stat["mean"] is None:
        return 0.0
    return abs(stat["mean"]) * stat["ci95_pct"] / 100.0


def make_figure(
    evidence: dict,
    out: Path,
    evidence_b: dict | None = None,
    label_a: str = "default kernel",
    label_b: str = "second run set",
    panel_b: str = "split",
) -> None:
    cases = [case for case in evidence["cases"] if not case.get("missing")]
    cases.sort(key=lambda case: (case["wall_mode"], case["wall_law"], -case["collision_nu"]))
    cases_b = [case for case in (evidence_b or {}).get("cases", []) if not case.get("missing")]
    cases_b.sort(key=lambda case: (case["wall_mode"], case["wall_law"], -case["collision_nu"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    ax = axes[0]
    for mode, law, marker, colour, label in (
        ("wall_model_slip", "musker", "o", "#1f77b4", "wall model, musker"),
        ("wall_model_slip", "log", "s", "#2ca02c", "wall model, log"),
        ("stationary", "musker", "^", "#d62728", "no wall law (no-slip)"),
    ):
        picked = [c for c in cases if c["wall_mode"] == mode and c["wall_law"] == law]
        if not picked:
            continue
        xs = [c["collision_nu"] for c in picked]
        ys = [c["summary"]["ct"] for c in picked]
        err = [_ci_half_width(c) for c in picked]
        ok = [_stationary(c) for c in picked]
        ax.errorbar(
            xs,
            ys,
            yerr=err,
            marker=marker,
            color=colour,
            capsize=3,
            label=label,
            linestyle="-" if mode == "wall_model_slip" and law == "musker" else "none",
        )
        for x, y, good in zip(xs, ys, ok):
            if not good:
                ax.plot([x], [y], marker="x", color="black", markersize=9)
    grid = evidence["grid"]
    re_axis = np.logspace(np.log10(2.0e-4), np.log10(1.2e-3), 40)
    re_res = grid["lattice_speed"] * grid["hull_length"] / re_axis
    ax.plot(re_axis, ONE_PLUS_K * ittc_cf(re_res), "--", color="grey", linewidth=1.0, label="ITTC-1957 (1+k) at Re_res")
    for case in cases_b:
        ax.errorbar(
            [case["collision_nu"]],
            [case["summary"]["ct"]],
            yerr=[_ci_half_width(case)],
            marker="*",
            color="#9467bd",
            capsize=3,
            linestyle="none",
            label=label_b,
        )
        if not _stationary(case):
            ax.plot([case["collision_nu"]], [case["summary"]["ct"]], marker="x", color="black", markersize=9)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("collision viscosity (lattice units)")
    ax.set_ylabel("C_T (analytic wetted area)")
    ax.set_title("Total force coefficient across the floor ladder")
    ax.grid(alpha=0.3)

    ax = axes[1]
    if panel_b == "period2":
        for run_cases, colour, style, name in ((cases, "#1f77b4", "--", label_a), (cases_b, "#9467bd", "-", label_b)):
            for case in run_cases:
                period2 = case["summary"].get("period2")
                if not period2:
                    continue
                values = period2["ct_cv"]
                ax.plot([1, 2, 3, 4], values, style, color=colour, marker="o", markersize=3, linewidth=1.0)
        ax.set_yscale("log")
        ax.set_xlabel("quarter of the sample window")
        ax.set_ylabel("period-2 amplitude of C_T")
        ax.set_title("Period-2 force mode (dashed: " + label_a + ", solid: " + label_b + ")")
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return
    labels = [c["run_id"].replace("x81_", "") for c in cases]
    friction = [c["summary"]["ct_fric"] or 0.0 for c in cases]
    total = [c["summary"]["ct"] or 0.0 for c in cases]
    bulk = [t - f for t, f in zip(total, friction)]
    positions = np.arange(len(cases))
    ax.bar(positions, friction, label="wall-law friction component", color="#ff7f0e")
    ax.bar(positions, bulk, bottom=friction, label="bulk part (C_T - ct_fric)", color="#1f77b4")
    for index, case in enumerate(cases):
        if not _stationary(case):
            ax.text(index, total[index], "not stationary", rotation=90, fontsize=7, ha="center", va="bottom")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("coefficient")
    ax.set_title("Component split of the total force")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--evidence-b", default="")
    parser.add_argument("--label-a", default="default kernel")
    parser.add_argument("--label-b", default="second run set")
    parser.add_argument("--panel-b", choices=["split", "period2"], default="split")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    evidence_b = json.loads(Path(args.evidence_b).read_text(encoding="utf-8")) if args.evidence_b else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_figure(evidence, out, evidence_b, args.label_a, args.label_b, args.panel_b)
    print(json.dumps({"out": str(out), "cases": len(evidence["cases"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
