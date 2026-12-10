"""R3 figures for LBM-SPHERE-RE1000-SN (mission 30560).

Generates:
  1. cd_vs_step_r3.png  — instantaneous C_D vs step (fresh R3 run) with the
     Schiller-Naumann reference line and the 8% gate window shaded.
  2. convergence_r3.png — C_D error vs step-count / resolution (R1+R2+R3 pilots),
     showing the under-converged trend.

Zero hand-transcription: every number is read from the run JSONs.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "evidence")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def sn(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


CD_REF = sn(1000.0)
LO, HI = CD_REF * 0.92, CD_REF * 1.08


def load_hist(path: str):
    with open(path) as fh:
        d = json.load(fh)
    return d["meta"], d["history"]


def fig_cd_vs_step() -> str:
    meta, hist = load_hist(os.path.join(EV, "r3_D24_3k.json"))
    steps = [h["step"] for h in hist]
    cds = [h["cd"] for h in hist]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=110)
    ax.axhspan(LO, HI, color="green", alpha=0.15, label="8% gate window")
    ax.axhline(CD_REF, color="green", lw=1.5, ls="--", label=f"S-N ref = {CD_REF:.4f}")
    ax.plot(
        steps,
        cds,
        color="tab:blue",
        lw=1.0,
        alpha=0.85,
        label=f"R3 D={meta['D']} (last-20% win mean = {meta['cd_mean']:.4f})",
    )
    ax.set_xlabel("step")
    ax.set_ylabel(r"$C_D$ (Ladd momentum exchange)")
    ax.set_title(
        "LBM-SPHERE-RE1000-SN R3 — instantaneous $C_D$ vs step\n"
        f"(D={meta['D']}, $\\tau$={meta['tau']}, Re_eff={meta['re_eff']:.0f}, "
        f"diverged={meta.get('diverged')})"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    out = os.path.join(FIG, "cd_vs_step_r3.png")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_convergence() -> str:
    # gather all pilots (R1 + R2 + R3) that have a finite cd_mean
    pilots = []
    for name in [
        "pilot_D16_12k.json",
        "pilot_D24_1k.json",
        "pilot_D24_3k.json",
        "pilot_D24_5k.json",
        "pilot_D32_1k.json",
        "r3_D24_3k.json",
    ]:
        p = os.path.join(EV, name)
        if not os.path.exists(p):
            continue
        meta, _ = load_hist(p)
        if meta.get("diverged") or meta.get("cd_mean") != meta.get("cd_mean"):
            continue
        pilots.append((meta["D"], meta["steps"], meta["cd_mean"], name))
    pilots.sort(key=lambda t: (t[0], t[1]))
    fig, ax = plt.subplots(figsize=(8, 5), dpi=110)
    ax.axhspan(LO, HI, color="green", alpha=0.15, label="8% gate window")
    ax.axhline(CD_REF, color="green", lw=1.5, ls="--", label=f"S-N ref = {CD_REF:.4f}")
    for D, steps, cd, name in pilots:
        err = (cd - CD_REF) / CD_REF * 100.0
        ax.scatter(
            [steps], [cd], s=70, zorder=3, color="tab:red" if not (LO <= cd <= HI) else "tab:green"
        )
        ax.annotate(
            f"D={D}/{steps // 1000}k\n{err:+.1f}%",
            (steps, cd),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("steps (log)")
    ax.set_ylabel(r"$C_D$ (last-20% window mean)")
    ax.set_title(
        "LBM-SPHERE-RE1000-SN — $C_D$ convergence (R1+R2+R3 pilots)\n"
        "all points outside the 8% gate; error dominated by\n"
        "under-resolved boundary layer + unsteady wake"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    out = os.path.join(FIG, "convergence_r3.png")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    a = fig_cd_vs_step()
    b = fig_convergence()
    print("wrote", a)
    print("wrote", b)
