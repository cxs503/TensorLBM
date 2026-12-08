#!/usr/bin/env python3
"""Render the report figures for LBM-SPHERE-CREEP-OSEEN.

Every figure is generated from machine-written artefacts:

* ``evidence/fixed_u001_wet/results.json``    -- the scored configuration
* ``evidence/prefix_u005_standard/results.json`` -- the pre-fix baseline
* ``evidence/fixed_u001_all/results.json``    -- the estimator matrix
* ``evidence/diagnose_matrix.json``           -- the controlled u_lb / pad sweeps
* an optional macroscopic field (``--field final_field.npz``) for the field cloud

Usage::

    PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/make_figures.py \
        --evidence benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence \
        --field  /tmp/creep_field/final_field.npz \
        --outdir benchmarks/LBM-SPHERE-CREEP-OSEEN/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = REPO_ROOT / "benchmarks" / "LBM-SPHERE-CREEP-OSEEN"


def _load(p: Path):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _arm(payload, re):
    if not payload:
        return None
    for c in payload.get("cases", []):
        if abs(float(c["Re"]) - re) < 1e-12:
            return c
    return None


def fig_cd_vs_re(ev: Path, out: Path) -> str | None:
    fixed = _load(ev / "fixed_u001_wet" / "results.json")
    prefix = _load(ev / "prefix_u005_standard" / "results.json")
    if not fixed:
        return None
    res = [0.1, 0.5]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=90)
    w = 0.26
    xs = np.arange(len(res))
    stokes = [24.0 / r for r in res]
    oseen = [24.0 / r * (1 + 3 * r / 8) for r in res]
    cd_fix = [_arm(fixed, r)["got"]["Cd_MEM_window_mean"] for r in res]
    cd_pre = [(_arm(prefix, r) or {}).get("got", {}).get("Cd_MEM_window_mean") for r in res]
    err_fix = [
        abs(
            (_arm(fixed, r)["got"]["Cd_MEM_window_mean"] - 24.0 / r * (1 + 3 * r / 8))
            / (24.0 / r * (1 + 3 * r / 8))
        )
        * 100
        for r in res
    ]
    ax.bar(xs - w, stokes, w, label="Stokes 24/Re (closed form)", color="#8ecae6")
    ax.bar(xs, oseen, w, label="Oseen (24/Re)(1+3Re/8) (closed form)", color="#219ebc")
    ax.bar(
        xs + w,
        cd_fix,
        w,
        yerr=err_fix,
        capsize=4,
        label="LBM (R1 fixed: u_lb=0.01, wet-node MEM)",
        color="#023047",
    )
    if any(c is not None for c in cd_pre):
        ax.plot(
            xs + w,
            cd_pre,
            "rx",
            ms=9,
            mew=2.5,
            label="LBM pre-fix (u_lb=0.05, standard MEM)",
        )
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Re = {r}" for r in res])
    ax.set_ylabel("$C_d$ (dimensionless)")
    ax.set_title("Creeping-flow sphere drag: LBM vs closed form")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def fig_u_lb_sweep(ev: Path, out: Path) -> str | None:
    rows = _load(ev / "diagnose_matrix.json")
    if not rows:
        return None
    rows = [r for r in rows if r["group"] == "A_u_lb_sweep"]
    if not rows:
        return None
    rows.sort(key=lambda r: r["u_lb"])
    u = np.array([r["u_lb"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=90)
    for key, lbl, c in (
        ("Cd_standard", "Ladd sum MEM (pre-fix estimator)", "#e76f51"),
        ("Cd_wet_node", "wet-node MEM (exact BB transfer)", "#023047"),
        ("Cd_pair", "pair MEM (momentum-budget identity)", "#8d99ae"),
    ):
        ax.plot(u, [r[key] for r in rows], "o-", label=lbl, color=c)
    ax.axhline(240.0, ls="--", color="#2a9d8f", label="Stokes 24/Re = 240")
    ax.axhline(249.0, ls=":", color="#2a9d8f", label="Oseen = 249")
    ax.set_xscale("log")
    ax.set_xlabel(r"lattice velocity $u_{lb}$  (Re = 0.1 fixed, $\nu_{lb}=u_{lb}D/Re$)")
    ax.set_ylabel("$C_d$")
    ax.set_title("Compressibility limit of LBM creeping flow (D = 8)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def fig_pad_sweep(ev: Path, out: Path) -> str | None:
    rows = _load(ev / "diagnose_matrix.json")
    if not rows:
        return None
    rows = [r for r in rows if r["group"] == "B_pad_sweep"]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=90)
    for re, c in ((0.1, "#023047"), (0.5, "#e76f51")):
        sel = sorted(
            [r for r in rows if abs(r["Re"] - re) < 1e-12], key=lambda r: r["pad_D"]
        )
        if not sel:
            continue
        w = 1.0 / (1.0 + 2.0 * np.array([r["pad_D"] for r in sel]))
        ax.plot(
            w,
            [r["Cd_wet_node"] for r in sel],
            "o-",
            color=c,
            label=f"Re = {re} (wet-node MEM)",
        )
        ax.axhline(
            24.0 / re * (1 + 3 * re / 8),
            ls="--",
            color=c,
            alpha=0.5,
            label=f"Re = {re}: Oseen reference",
        )
    ax.set_xlabel("transverse blockage ratio D/domain")
    ax.set_ylabel("$C_d$")
    ax.set_title("Spurious confinement of the far-field BC in creeping flow")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def fig_estimators(ev: Path, out: Path) -> str | None:
    allv = _load(ev / "fixed_u001_all" / "results.json")
    if not allv:
        return None
    names = [
        "cd_mem_standard",
        "cd_mem_bgsub",
        "cd_mem_galilean",
        "cd_mem_wet_node",
        "cd_mem_pair",
    ]
    res = [0.1, 0.5]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=90)
    width = 0.15
    xs = np.arange(len(res))
    for i, n in enumerate(names):
        vals, errs = [], []
        for r in res:
            rec = _arm(allv, r)
            alt = rec["got"].get("Cd_MEM_alt_estimators", {}) if rec else {}
            cd = alt.get(n, {}).get("window_mean", float("nan"))
            ref = 24.0 / r * (1 + 3 * r / 8)
            vals.append(cd)
            errs.append(abs(cd - ref) / ref * 100)
        ax.bar(xs + (i - 2) * width, vals, width, yerr=errs, capsize=3, label=n.replace("cd_mem_", ""))
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Re = {r}" for r in res])
    ax.set_ylabel("$C_d$")
    ax.set_title("Momentum-exchange estimators on the same state (D = 20, u_lb = 0.01)")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def fig_field(field_path: Path, out: Path, u_lb: float = 0.01) -> str | None:
    field_path = Path(field_path)
    if not field_path.exists():
        return None
    d = np.load(field_path)
    rho, ux, uy, uz = d["rho"], d["ux"], d["uy"], d["uz"]
    nz, ny, nx = rho.shape
    cx = nx // 2
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), dpi=90)
    # (a) |u| cloud in the mid-plane
    speed = np.sqrt(ux**2 + uy**2 + uz**2)
    mid = speed[:, ny // 2, :]
    im = axes[0].imshow(mid.T, origin="lower", cmap="viridis")
    axes[0].set_title(r"$|u|$ mid-plane (lattice units)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    # (b) u_x centreline: LBM vs analytic Stokes
    u_in = u_lb
    a = nx * 0.25  # sphere radius in cells (D/2 with D = nx/4)
    prof_x = np.arange(nx)
    r = np.abs(prof_x - cx)
    u_ana = u_in * (1.0 - (a / np.maximum(r, a)) ** 3)
    u_ana[r < a] = np.nan
    axes[1].plot(prof_x, ux[nz // 2, ny // 2, :], label="LBM $u_x$", lw=1.6)
    axes[1].plot(prof_x, u_ana, "--", label="analytic Stokes $u_x$", lw=1.4)
    axes[1].axvspan(cx - a, cx + a, color="0.85", label="sphere")
    axes[1].set_xlabel("x (cells)")
    axes[1].set_ylabel("$u_x$")
    axes[1].legend(fontsize=8)
    axes[1].set_title("centreline profile")
    axes[1].grid(alpha=0.3)
    # (c) density anomaly
    im2 = axes[2].imshow((rho[:, ny // 2, :] - 1.0).T, origin="lower", cmap="coolwarm")
    axes[2].set_title(r"$\rho - 1$ mid-plane")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    for ax_ in axes[:2]:
        ax_.set_xlim(0, nx)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=str(CASE_DIR / "evidence"))
    ap.add_argument("--outdir", default=str(CASE_DIR / "figures"))
    ap.add_argument("--field", default="")
    ap.add_argument("--u-lb", default=0.01, type=float)
    args = ap.parse_args()
    ev = Path(args.evidence)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn in (
        ("fig1_cd_vs_re.png", fig_cd_vs_re),
        ("fig2_u_lb_sweep.png", fig_u_lb_sweep),
        ("fig3_pad_sweep.png", fig_pad_sweep),
        ("fig4_estimators.png", fig_estimators),
    ):
        p = fn(ev, outdir / name)
        if p:
            made.append(p)
    if args.field:
        p = fig_field(Path(args.field), outdir / "fig5_field.png", u_lb=args.u_lb)
        if p:
            made.append(p)
    for m in made:
        print(f"figure -> {m}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
