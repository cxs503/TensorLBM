#!/usr/bin/env python3
"""LADDER2 report figures — Cd vs Re ladder (got vs ref) and per-arm convergence.

Reads the per-arm result JSONs (runs/sphere_ladder2_re*.json) and the verified
registers, and writes:
  * figures/cd_vs_re_ladder.png   — Cd(Re) ladder: got vs Schiller-Naumann ref
  * figures/cd_vs_step_re500.png  — Re=500 Cd convergence history
  * figures/cd_vs_step_re10.png   — Re=10 Cd convergence history
  * figures/cd_vs_step_re1000.png — Re=1000 Cd convergence history
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
FIG = REPO_ROOT / "benchmarks" / "LBM-SPHERE-DRAG-SN-LADDER2" / "figures"


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def load_arm(re: int) -> dict | None:
    # R2 naming (r2_re{N}) takes precedence over R1 (sphere_ladder2_re{N}).
    for name in [
        f"r2_re{re}.json", f"r2_re{re}_re{re}.json",
        f"sphere_ladder2_re{re}.json", f"sphere_ladder2_re{re}_re{re}.json",
    ]:
        p = RUNS / name
        if p.exists():
            try:
                d = json.loads(p.read_text())
                # combined file: {"arms": {"Re10": {...}}}; single: {...}
                if "arms" in d and f"Re{re}" in d["arms"]:
                    return d["arms"][f"Re{re}"]
                return d
            except Exception:
                pass
    return None


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    re_list = [10, 50, 100, 500, 1000]
    refs = {re: cd_ref(re) for re in re_list}

    # ---- ladder plot: got vs ref ----
    got = {}
    for re in re_list:
        rec = load_arm(re)
        if rec is not None and "Cd" in rec:
            got[re] = float(rec["Cd"])
        elif rec is not None and "Cd_window" in rec:
            got[re] = float(rec["Cd_window"])

    fig, ax = plt.subplots(figsize=(7, 5))
    xs = list(refs.keys())
    ax.plot(xs, [refs[r] for r in xs], "k--", lw=1.5, label="Schiller-Naumann ref")
    if got:
        ax.plot(list(got.keys()), [got[r] for r in got], "ro-", lw=1.5, ms=6,
                label="LBM got (this run)")
    ax.set_xscale("log")
    ax.set_xlabel("Re")
    ax.set_ylabel("Cd (drag coefficient)")
    ax.set_title("LBM-SPHERE-DRAG-SN-LADDER2 — Cd(Re) ladder vs S-N correlation")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "cd_vs_re_ladder.png", dpi=100)
    print(f"wrote {FIG / 'cd_vs_re_ladder.png'}")

    # ---- per-arm convergence (Cd vs step) ----
    for re in [500, 10, 1000]:
        rec = load_arm(re)
        if rec is None:
            print(f"[skip] no result for Re={re}")
            continue
        hist = rec.get("history") or []
        if not hist:
            print(f"[skip] no history for Re={re}")
            continue
        steps = [e.get("step", i) for i, e in enumerate(hist)]
        cds = [e.get("cd", e.get("cd_total", float("nan"))) for e in hist]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, cds, "b-", lw=1)
        ax.axhline(refs[re], color="k", ls="--", lw=1.2, label=f"S-N ref {refs[re]:.4f}")
        if got.get(re):
            ax.axhline(got[re], color="r", ls=":", lw=1.2, label=f"window-mean {got[re]:.4f}")
        ax.set_xlabel("step")
        ax.set_ylabel("Cd")
        ax.set_title(f"Re={re} — Cd convergence (D={rec.get('D')}, "
                      f"steps={rec.get('steps')})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"cd_vs_step_re{re}.png", dpi=100)
        print(f"wrote {FIG / f'cd_vs_step_re{re}.png'}")


if __name__ == "__main__":
    main()
