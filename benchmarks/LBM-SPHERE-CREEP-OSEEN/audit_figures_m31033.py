#!/usr/bin/env python3
"""Audit figures for m31033 (independent re-verification of LBM-SPHERE-CREEP-OSEEN).

Fig 1: Cd vs Re - closed-form references (Stokes 24/Re, Oseen (24/Re)(1+3Re/8))
       vs previous-round and audit-rerun values (both arms).
Fig 2: Re=0.1 arm cd_mem time series - three runs: prev round (n315, cj9172),
       audit rerun (n330, cj9423, diverged @~1250), audit retry (n330, cj9455,
       stable, bit-identical to prev round).

All numbers read from the committed evidence CSVs / results.json (zero hand-copy).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CASE = Path(__file__).resolve().parent
FIGDIR = CASE / "figures"
FIGDIR.mkdir(exist_ok=True)


def stokes_cd(re: float) -> float:
    return 24.0 / re


def oseen_cd(re: float) -> float:
    return (24.0 / re) * (1.0 + 3.0 * re / 8.0)


def load_csv(p: Path):
    rows = []
    for line in p.read_text().splitlines()[1:]:
        c = line.split(",")
        rows.append((int(c[0]), float(c[8])))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def main() -> None:
    prev = json.loads((CASE / "evidence/fixed_r3/results.json").read_text())
    fresh = json.loads((CASE / "evidence/audit_r3_m31033/results.json").read_text())
    retry = json.loads((CASE / "evidence/audit_r3_m31033_re01_retry/results.json").read_text())
    prev_by = {c["case"]: c for c in prev["cases"]}
    fresh_by = {c["case"]: c for c in fresh["cases"]}
    retry_by = {c["case"]: c for c in retry["cases"]}

    # ── Fig 1: Cd vs Re ────────────────────────────────────────────────
    re_grid = np.linspace(0.05, 0.8, 200)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=110)
    ax.plot(re_grid, [stokes_cd(r) for r in re_grid], "k--", lw=1.2, label="Stokes  Cd = 24/Re")
    ax.plot(
        re_grid, [oseen_cd(r) for r in re_grid], "k-", lw=1.2, label="Oseen  Cd = (24/Re)(1+3Re/8)"
    )

    for re, mk, col in ((0.1, "o", "tab:blue"), (0.5, "s", "tab:red")):
        pv = prev_by[f"Re{re:g}_D20"]["got"]["Cd_MEM_window_mean"]
        fv = fresh_by[f"Re{re:g}_D20"]["got"]["Cd_MEM_window_mean"]
        rv = retry_by.get(f"Re{re:g}_D20", {}).get("got", {}).get("Cd_MEM_window_mean")
        ax.plot(
            [re],
            [pv],
            mk,
            ms=9,
            mfc="none",
            mew=1.8,
            color=col,
            label=f"prev round (n315) Re={re}: {pv:.2f}",
        )
        if fresh_by[f"Re{re:g}_D20"]["diverged"]:
            ax.plot(
                [re],
                [fv],
                mk,
                ms=9,
                mfc="none",
                mec="tab:gray",
                ls="",
                color="tab:gray",
                label=f"rerun (n330) Re={re}: DIVERGED @~1250",
            )
            if rv is not None:
                ax.plot(
                    [re],
                    [rv],
                    mk,
                    ms=9,
                    mfc=col,
                    color=col,
                    label=f"retry (n330) Re={re}: {rv:.2f} (bit-identical)",
                )
        else:
            ax.plot(
                [re],
                [fv],
                mk,
                ms=9,
                mfc=col,
                color=col,
                label=f"rerun (n330) Re={re}: {fv:.2f} (bit-identical)",
            )
    ax.set_xlabel("Re")
    ax.set_ylabel("Cd")
    ax.set_title("Creeping-flow sphere drag: refs vs LBM (D=20, 6000 steps, wet-node MEM)")
    ax.legend(fontsize=7.0, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "audit_fig1_cd_vs_re.png")
    plt.close(fig)

    # ── Fig 2: Re=0.1 time series, three runs ─────────────────────────
    sp, vp = load_csv(CASE / "evidence/fixed_r3/re0.1_d20/forces.csv")
    sr, vr = load_csv(CASE / "evidence/audit_r3_m31033/re0.1_d20/forces.csv")
    st, vt = load_csv(CASE / "evidence/audit_r3_m31033_re01_retry/re0.1_d20/forces.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=110)
    ax.plot(
        sp, vp, "-", lw=1.0, color="tab:blue", label="prev round (n315, cj9172): stable to 6000"
    )
    ax.plot(
        st,
        vt,
        "-",
        lw=0.8,
        color="tab:green",
        alpha=0.8,
        label="audit retry (n330, cj9455): stable, bit-identical to prev",
    )
    ax.plot(sr, vr, "-", lw=1.0, color="tab:red", label="audit rerun (n330, cj9423): NaN at ~1250")
    ax.axhline(oseen_cd(0.1), color="k", ls="--", lw=0.8, label="Oseen 249.0")
    ax.axhline(stokes_cd(0.1), color="k", ls=":", lw=0.8, label="Stokes 240.0")
    ax.set_xlabel("step")
    ax.set_ylabel("Cd (wet-node MEM)")
    ax.set_title("Re=0.1 arm: period-2 mode on the stability boundary (1 of 3 runs diverged)")
    ax.legend(fontsize=7.0)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "audit_fig2_re01_timeseries.png")
    plt.close(fig)
    print("figures ->", FIGDIR)


if __name__ == "__main__":
    main()
