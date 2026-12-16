"""Figures for the 3-D validation suite (mid-plane slices + curves)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from tensorlbm.modelh_entry.config import FluidConfig, GasEOSConfig, NumericsConfig
from tensorlbm.modelh_entry.config3d import BodyConfig3D, CaseConfig3D
from tensorlbm.modelh_entry.solver3d import ModelH3D

EVIDENCE = Path(__file__).resolve().parent / "evidence"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "outputs" / "modelh_entry_3d"


def laplace_field(radius=12.0, eta=3.0, n=78, steps=60):
    case = CaseConfig3D(
        nx=n,
        ny=n,
        nz=n,
        fluid=FluidConfig(1.0, 1.0, 0.02, 0.02, 0.02, eta, 0.0),
        body=BodyConfig3D(radius=0.0, depth=n, z_start=1e6),
        gas=GasEOSConfig(enabled=False),
        numerics=NumericsConfig(dt=0.05, gravity=0.0, solid_bc=0, pressure_iters=20),
    )
    s = ModelH3D(case)
    r = torch.sqrt((s.X - n / 2) ** 2 + (s.Y - n / 2) ** 2 + (s.Z - n / 2) ** 2)
    s.phi = torch.tanh((r - radius) / eta)
    for _ in range(steps):
        s.step()
    return s, r


def piston_fields(side=6, steps=800, every=200):
    case = CaseConfig3D(
        nx=side,
        ny=side,
        nz=100,
        fluid=FluidConfig(1.0, 0.5, 0.02, 0.02, 0.0, 3.0, 0.0),
        body=BodyConfig3D(radius=0.0, depth=200, z_start=1e6, lid=(70.0, -0.06)),
        gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
        numerics=NumericsConfig(
            dt=0.05, gravity=0.0, solid_bc=1, no_prepcorr=True, phi_fix=True, phi_fix_mode="normal"
        ),
    )
    s = ModelH3D(case)
    s.phi = torch.tanh((s.Z - 20.0) / s.fluid.eta)
    s.enable_gas_eos()
    s.p = torch.full_like(s.p, s.pg0)
    zz = torch.arange(s.uz.shape[0]).reshape(-1, 1, 1)
    s.uz = torch.where(zz >= 20, torch.full_like(s.uz, -0.06), torch.zeros_like(s.uz))
    snaps, curves = [], []
    v0 = float(torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0).sum())
    p0 = float(s.pg.mean())
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
            v = float(fg.sum())
            curves.append(
                (k * 0.05, v, float(s.pg[fg > 0.5].mean()), p0 * v0 / v, float(s.mg.sum()))
            )
            snaps.append((k * 0.05, s.phi.clone(), s.pg.clone()))
    return s, v0, curves, snaps


def main(stage: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if stage in ("all", "lap"):
        laplace_stage(78, output_dir)
    if stage in ("all", "pis"):
        piston_stage(output_dir)
    if stage in ("all", "scan"):
        scan_stage(output_dir)


def laplace_stage(n: int, output_dir: Path) -> None:
    sl = n // 2
    s, r = laplace_field()
    phi = s.phi.numpy()
    p = s.p.numpy()

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    im0 = ax[0].imshow(phi[sl], cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_title("phi, mid plane, R=12, eta=3")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].imshow(p[sl], cmap="viridis")
    ax[1].set_title("pressure p")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)

    rad = r[sl].numpy()
    prof = p[sl]
    bins = torch.linspace(0, n / 2 - 2, 30)
    mid, avg = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (rad >= float(a)) & (rad < float(b))
        if m.sum() > 3:
            mid.append(0.5 * (float(a) + float(b)))
            avg.append(float(prof[m].mean()))
    ax[2].plot(mid, avg, "o-", ms=3, label="p(r)")
    inside = [m for m in mid if m < 12 - 3]
    if inside:
        ax[2].axhline(sum(avg[: len(inside)]) / len(inside), ls="--", c="k", label="p_in")
    ax[2].axhline(avg[-1], ls=":", c="C3", label="p_out")
    ax[2].set_xlabel("r")
    ax[2].set_title("radial pressure profile")
    ax[2].legend(fontsize=7)
    for a in ax[:2]:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_dir / "laplace3d_slices.png", dpi=160)
    plt.close(fig)


def piston_stage(output_dir: Path) -> None:
    _, v0, curves, snaps = piston_fields()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    t = [c[0] for c in curves]
    ax[0].plot(t, [c[1] / v0 for c in curves], "o-", label="gas volume V/V0")
    pc0, pi0 = curves[0][2], curves[0][3]
    ax[0].plot(t, [c[2] / pc0 for c in curves], "--", label="p_EOS / p0 (local)")
    ax[0].plot(t, [c[3] / pi0 for c in curves], ":", label="p_iso / p0")
    ax[0].set_xlabel("t")
    ax[0].legend(fontsize=7)
    ax[0].set_title("piston compression, 3-D, side=6")

    t_s, phi_s, _ = snaps[-1]
    im = ax[1].imshow(
        phi_s[:, 3, :].numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", extent=[0, 6, 0, 100]
    )
    ax[1].set_title("phi, mid slice, t=%.0f" % t_s)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(output_dir / "piston3d_slices.png", dpi=160)
    plt.close(fig)


def scan_stage(output_dir: Path) -> None:
    with (EVIDENCE / "laplace3d_scan.json").open(encoding="utf-8") as fh:
        scan = json.load(fh)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    rr = [s["R"] / s["eta"] for s in scan]
    ax.plot(rr, [s["ratio"] for s in scan], "o")
    ax.axhline(1.0, color="k", ls="--")
    ax.set_xlabel("R / eta")
    ax.set_ylabel("dp / (2 sigma / R)")
    ax.set_title("3-D Laplace law")
    fig.tight_layout()
    fig.savefig(output_dir / "laplace3d_scan.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "lap", "pis", "scan"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.stage, args.output_dir)
