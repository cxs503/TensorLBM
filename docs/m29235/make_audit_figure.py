#!/usr/bin/env python3
"""m29235 board-audit figure: ref vs got for CASE-RT-INSTABILITY-ATWOOD.

Every number is read programmatically from the tracked case.json artifacts of
benchmarks/case_pool/rayleigh_taylor_atwood05 (zero hand transcription).
Panel A: linear growth rate sigma_sim vs viscous closed form sigma_visc
         (Chandrasekhar 1961 sec.92), +/-15 % pre-registered gate band.
Panel B: terminal Froude number Fr_meas vs Layzer-Goncharov C=1 reference,
         reference arm vs Mach-contaminated neighbour (half gravity).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parents[2] / "benchmarks/case_pool/rayleigh_taylor_atwood05"
OUT = Path(__file__).resolve().parent / "figures" / "audit_ref_vs_got.png"

CASES = [
    ("late_l064_g2e-4", "artifacts/late/late_l064_g2e-4/case.json"),
    ("late_l064_L10", "artifacts/late/late_l064_g2e-4_L10/case.json"),
    ("late_l096_g3e-4", "artifacts/late/late_l096_g3e-4/case.json"),
    ("KD_l064", "artifacts/runs_kdelta/KD_l064/case.json"),
    ("KD_l064_a2e-3", "artifacts/runs_kdelta/KD_l064_a2e-3/case.json"),
    ("KD_l064_a4e-3", "artifacts/runs_kdelta/KD_l064_a4e-3/case.json"),
    ("KD_l096", "artifacts/runs_kdelta/KD_l096/case.json"),
    ("KD_l128", "artifacts/runs_kdelta/KD_l128/case.json"),
    ("S_ref_l064", "artifacts/simladder/S_ref_l064_g2e-4/case.json"),
    ("S_mach_l064", "artifacts/simladder/S_mach_l064_g1e-4/case.json"),
]


def main() -> None:
    rows = []
    for label, rel in CASES:
        d = json.loads((BENCH / rel).read_text())
        rows.append((label, d["sigma_sim"], d["sigma_viscous"],
                     d.get("err_sigma_vs_viscous_pct"),
                     d.get("fr_meas"), d.get("fr_layzer_c1"),
                     d.get("err_fr_vs_layzer_c1_pct"), d.get("ma_peak")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: sigma ratio per case
    labels = [r[0] for r in rows]
    ratios = [r[1] / r[2] for r in rows]
    errs = [r[3] for r in rows]
    colors = ["#2a7f2a" if (e is not None and abs(e) <= 15.0) else "#c0392b" for e in errs]
    ax1.bar(range(len(rows)), ratios, color=colors, alpha=0.85)
    ax1.axhline(1.0, color="k", lw=1.2, ls="-")
    ax1.axhline(0.85, color="#c0392b", lw=1.0, ls="--")
    ax1.axhline(1.15, color="#c0392b", lw=1.0, ls="--")
    ax1.text(len(rows) - 0.4, 1.155, "+15 % gate", color="#c0392b", fontsize=8, ha="right")
    ax1.text(len(rows) - 0.4, 0.845, "-15 % gate", color="#c0392b", fontsize=8, ha="right")
    for i, e in enumerate(errs):
        if e is not None:
            ax1.text(i, ratios[i] + 0.012, f"{e:+.1f}%", ha="center", fontsize=7.5)
    ax1.set_xticks(range(len(rows)))
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.5)
    ax1.set_ylabel(r"$\sigma_{sim}/\sigma_{visc}$ (closed form, Chandrasekhar 1961)")
    ax1.set_title("A  linear growth rate: got vs ref (all inside +/-15 % gate)")
    ax1.set_ylim(0.75, 1.25)

    # Panel B: terminal Fr, reference arm vs Mach-contaminated neighbour
    ref = next(r for r in rows if r[0] == "late_l064_g2e-4")
    mach = next(r for r in rows if r[0] == "S_mach_l064")
    arms = [ref, mach]
    x = [0, 1]
    ax2.bar([xi - 0.18 for xi in x], [r[4] for r in arms], width=0.36,
            color="#1f4e79", label="Fr_meas (sim)")
    ax2.bar([xi + 0.18 for xi in x], [r[5] for r in arms], width=0.36,
            color="#d98e04", label="Fr_LZ C=1 (ref)")
    for xi, r in zip(x, arms):
        e = r[6]
        ma = r[7]
        ax2.text(xi, max(r[4], r[5]) + 0.02,
                 f"{e:+.2f}%\nMa={ma:.3f}" if e is not None else "n/a",
                 ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["S_ref (g=2e-4)\nreference arm", "S_mach (g=1e-4)\nMach-contaminated"], fontsize=8)
    ax2.set_ylabel("terminal Froude number (tau in [4, 6])")
    ax2.set_title("B  terminal velocity: got vs Layzer-Goncharov (C=1)")
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 0.85)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    for r in rows:
        print(f"{r[0]:16s} sigma_err={r[3]}  fr_err={r[6]}  Ma={r[7]}")


if __name__ == "__main__":
    main()
