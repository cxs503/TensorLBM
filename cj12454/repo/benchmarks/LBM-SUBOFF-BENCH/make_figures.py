#!/usr/bin/env python3
"""Figures for the LBM-SUBOFF-BENCH report (all numbers read from results.json)."""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
CASE = REPO / "benchmarks/LBM-SUBOFF-BENCH"
FIG = CASE / "figures"


def ittc57(re_: float) -> float:
    return 0.075 / (math.log10(re_) - 2.0) ** 2


def load():
    res = json.loads((CASE / "results.json").read_text())
    case = json.loads((CASE / "case.json").read_text())
    return res, case


def fig_ct_curve(res, case):
    paths = res["reference_recomputation"]["paths"]
    rows = [r for r in res["solver_runs"] if r["role"] == "primary"]
    rows.sort(key=lambda r_: r_["speed_kn"])
    p1 = paths["P1"]["points"]
    speeds = sorted(p1, key=float)
    v = [p1[s]["V_ms"] for s in speeds]
    ct = [p1[s]["CT"] for s in speeds]
    cf = [ittc57(p1[s]["Re"]) for s in speeds]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=90)
    ax.plot(v, ct, "o-", color="#1f77b4", lw=2, label="experiment AFF-1 (bare hull), C_T")
    ax.plot(v, cf, "--", color="#7f7f7f", lw=1.5, label="ITTC-1957 C_F at anchor Re")
    if rows:
        ax.plot(
            [r_["V_ms"] for r_ in rows],
            [r_["Ct_sim_primary"] for r_ in rows],
            "s--",
            color="#d62728",
            lw=2,
            ms=6,
            label="TensorLBM LES (this case)",
        )
    ax.set_xlabel("tow-tank speed [m/s]")
    ax.set_ylabel("coefficient (wetted-area basis)")
    ax.set_title("SUBOFF S0 bare hull: measured vs simulated total resistance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_ct_vs_speed.png")
    plt.close(fig)


def fig_error(res, case):
    rows = [r for r in res["solver_runs"] if "err_pct_M1" in r]
    rows.sort(key=lambda r_: r_["run_id"])
    thr = case["predeclared_thresholds"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=90)
    names = [r_["run_id"] for r_ in rows]
    errs = [r_["err_pct_M1"] for r_ in rows]
    colors = ["#2ca02c" if abs(e) <= thr["M1_pass_pct"] else "#d62728" for e in errs]
    ax.bar(names, errs, color=colors)
    for lvl, st in (
        (thr["M1_pass_pct"], "-"),
        (thr["M1_hard_gate_pct"], "--"),
        (thr["M1_strict_band_pct"], ":"),
    ):
        ax.axhline(lvl, color="k", ls=st, lw=1)
        ax.axhline(-lvl, color="k", ls=st, lw=1)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("M1 error vs experiment [%] (symlog)")
    ax.set_title("Per-anchor error against the 5 % / 15 % / 3 % gates")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_error_bars.png")
    plt.close(fig)


def fig_field(res, case):
    rundir = CASE / "solver_runs"
    picked = None
    for path in sorted(rundir.glob("*.json")):
        blob = json.loads(path.read_text())
        fs = blob.get("field_slice")
        if fs and "u_x_midplane" in fs:
            picked = (path.name, fs)
            if path.stem == "S0-A1":  # prefer the first declared anchor
                break
    if picked is None:
        return None
    name, fs = picked
    u = np.asarray(fs["u_x_midplane"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=90)
    im = ax.imshow(u.T, origin="lower", aspect="auto", cmap="RdBu_r")
    ax.set_xlabel("streamwise lattice index x")
    ax.set_ylabel("cross-stream lattice index y")
    ax.set_title(f"streamwise velocity on the hull mid-plane ({name})")
    fig.colorbar(im, ax=ax, label="u_x [lattice units]")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_field_midplane.png")
    plt.close(fig)
    return name


def fig_geometry(res, case):
    rows = res["geometry_gate"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=90)
    names = list(rows)
    dev = [rows[n]["dev_pct"] for n in names]
    bands = [rows[n]["band_pct"] for n in names]
    axes[0].bar(
        names, dev, color=["#2ca02c" if abs(d) <= b else "#d62728" for d, b in zip(dev, bands)]
    )
    axes[0].axhline(0, color="k", lw=1)
    axes[0].set_ylabel("deviation [%]")
    axes[0].set_title("geometry gate G1 (analytic vs experimental)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(alpha=0.3, axis="y")

    paths = res["reference_recomputation"]["paths"]
    labels = sorted(paths["P1"]["points"], key=float)
    for name, p in paths.items():
        axes[1].plot(
            [p["points"][s]["CT"] for s in labels],
            [float(s) for s in labels],
            "o-",
            ms=4,
            label=name,
        )
    axes[1].set_xlabel("C_T (bare hull)")
    axes[1].set_ylabel("speed [kn]")
    axes[1].set_title("four-way reference recomputation")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_geometry_and_reference.png")
    plt.close(fig)


def fig_decomposition(res, case):
    """Friction vs form decomposition and the grid probe."""
    rows = [r for r in res["solver_runs"] if "err_pct_M1" in r]
    prim = [r for r in rows if r["role"] == "primary"]
    diag = [r for r in rows if r["role"] == "diagnostic"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=90)
    labels = [r["run_id"] for r in rows]
    x = np.arange(len(rows))
    cf = [r["Ct_fric_sim_post_warmup"] for r in rows]
    ct = [r["Ct_sim_primary"] for r in rows]
    cfr = [r["CF_ITTC57_at_anchor"] for r in rows]
    axes[0].bar(x - 0.2, cf, 0.4, label="LBM C_F (post-warmup)", color="#1f77b4")
    axes[0].bar(x + 0.2, cfr, 0.4, label="ITTC-1957 C_F at anchor Re", color="#7f7f7f")
    for i, r in enumerate(rows):
        axes[0].plot([i, i], [0, ct[i]], color="#d62728", lw=1, alpha=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("C_F  (log scale)")
    axes[0].set_title("friction level: LBM vs ITTC-1957 (red = total C_T)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    names = [r["run_id"] for r in rows]
    errs = [r["err_pct_M1"] for r in rows]
    cols = ["#2ca02c" if r["role"] == "primary" else "#ff7f0e" for r in rows]
    axes[1].barh(names, errs, color=cols)
    axes[1].axvline(15.0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("M1 error vs experiment [%]")
    axes[1].set_title("grid probe: G0 (orange) vs G1 (green)")
    axes[1].grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_decomposition.png")
    plt.close(fig)


def _shrink(path) -> None:
    """Palette-quantise the PNG so the report payload stays below the API limit."""
    try:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        img = img.quantize(colors=96, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG)
        img.save(path, optimize=True)
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"note: could not shrink {path.name}: {exc}")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    res, case = load()
    fig_ct_curve(res, case)
    fig_error(res, case)
    field = fig_field(res, case)
    fig_geometry(res, case)
    fig_decomposition(res, case)
    for png in sorted(FIG.glob("*.png")):
        _shrink(png)
    print(
        json.dumps(
            {
                "figures": sorted(p.name for p in FIG.glob("*.png")),
                "field_from": field,
                "sizes_kb": {
                    p.name: round(p.stat().st_size / 1024, 1) for p in sorted(FIG.glob("*.png"))
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
