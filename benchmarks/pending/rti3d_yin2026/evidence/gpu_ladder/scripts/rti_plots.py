"""Figures for the RTI3D GPU ladder: histories, phase-field evolution, 3-D interface, profiles, cost scaling.

Usage:
  python rti_plots.py <workdir> <outdir> --ladder RUN=LABEL [RUN=LABEL ...] [--fp RUN32 RUN64]
                       [--group NAME=RUN:LABEL,RUN:LABEL ...]
Every figure is best effort: a failing panel is reported on stdout and the rest is still written.
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

HIST = (
    ("spike_z_over_w", "spike front z/w"),
    ("bubble_z_over_w", "bubble front z/w"),
    ("mixing_width_over_w", "mixing-layer thickness h/w"),
    ("mode_amplitude", "mode amplitude"),
    ("kinetic", "mean kinetic energy"),
    ("c_dsm", "DSM coefficient c"),
)


def load(work, run):
    d = os.path.join(work, run)
    r = json.load(open(os.path.join(d, "result.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "history.csv"))))
    h = {k: np.array([float(x[k]) for x in rows]) for k in rows[0]}
    return d, r, h


def hist_panel(work, runs, title):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, label) in zip(axes.flat, HIST):
        for run, lab in runs:
            d, r, h = load(work, run)
            ax.plot(h["t_star"], h[k], label=f"{lab} ({r['meta']['dtype']})")
        ax.set_xlabel("t*")
        ax.set_ylabel(label)
        if k in ("kinetic", "c_dsm"):
            ax.set_yscale("symlog", linthresh=1e-12)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def ladder_hist(work, out, runs):
    fig = hist_panel(
        work,
        runs,
        "RTI3D CAC (TRT+DSM, At=0.5, Re=5000, linear mode): resolution ladder",
    )
    fig.savefig(os.path.join(out, "ladder_hist.png"), dpi=140)
    plt.close(fig)


def group_hist(work, out, name, runs):
    fig = hist_panel(work, runs, f"RTI3D CAC variants: {name.replace('_', ' ')}")
    fig.savefig(os.path.join(out, f"group_{name}.png"), dpi=140)
    plt.close(fig)


def fp_compare(work, out, run32, run64):
    d32, r32, h32 = load(work, run32)
    d64, r64, h64 = load(work, run64)
    n = min(len(h32["t_star"]), len(h64["t_star"]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, label) in zip(axes.flat, HIST):
        a, b = h32[k][:n], h64[k][:n]
        ax.plot(h64["t_star"][:n], b, label="fp64")
        ax.plot(h32["t_star"][:n], a, "--", label="fp32")
        ax.set_xlabel("t*")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-3 * np.max(np.abs(b[1:])))
        rel2 = np.max(np.abs(a[1:] - b[1:])) / max(np.max(np.abs(b[1:])), 1e-300)
        ax.set_title(
            f"{label}  max rel {np.max(rel[1:]):.2e}  (max|d|/max|y| {rel2:.1e})",
            fontsize=9,
        )
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        f"FP32 vs FP64 at identical settings: {run32} vs {run64} (pre-registered tolerance 1%)"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fp32_vs_fp64.png"), dpi=140)
    plt.close(fig)


def ladder_fields(work, out, runs, max_cols=6, name="ladder_fields"):
    d0, r0, _ = load(work, runs[0][0])
    w0, u0 = r0["meta"]["shape"][-1], r0["meta"]["config"]["u_star"]
    steps = sorted(int(f[6:14]) for f in os.listdir(d0) if f.startswith("slice_"))
    if len(steps) > max_cols:
        keep = {steps[int(round(k))] for k in np.linspace(0, len(steps) - 1, max_cols)}
        steps = sorted(keep)
    times = [st * u0 / w0 for st in steps]
    fig, axes = plt.subplots(
        len(runs),
        len(times),
        figsize=(3.6 * len(times), 3.0 * len(runs)),
        squeeze=False,
    )
    for i, (run, lab) in enumerate(runs):
        d, r, h = load(work, run)
        w = r["meta"]["shape"][-1]
        files = set(os.listdir(d))
        for j, t in enumerate(times):
            ax = axes[i][j]
            step = int(round(t * w / r["meta"]["config"]["u_star"]))
            sname = f"slice_{step:08d}.npz"
            if sname not in files:
                ax.set_title(f"{lab} t*={t:.2f}: no slice", fontsize=8)
                continue
            z = np.load(os.path.join(d, sname))
            f = z["fields"]
            nz, nx = f.shape[1:]
            im = ax.imshow(
                f[0],
                origin="lower",
                extent=(0, nx, 0, nz),
                cmap="RdBu_r",
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="nearest",
            )
            k = int(np.argmin(np.abs(h["t_star"] - t)))
            if "spike_z_over_w" in h and not np.isnan(h["spike_z_over_w"][k]):
                ax.axhline(h["spike_z_over_w"][k] * w, color="k", lw=0.8, ls="--")
                ax.axhline(h["bubble_z_over_w"][k] * w, color="k", lw=0.8, ls=":")
            ax.set_title(f"{lab} t*={t:.2f} step {step} (x-z mid-plane, phi)", fontsize=8)
            ax.set_xlabel("x [cells]")
            if j == 0:
                ax.set_ylabel(f"{lab}\nz [cells]")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(
        "Phase field evolution (heavy fluid phi=1 on top, light phi=0 below; dashed=spike front, dotted=bubble front)"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=130)
    plt.close(fig)


def ladder_3d(work, out, runs):
    fig = plt.figure(figsize=(5.6 * len(runs), 5.2))
    for i, (run, lab) in enumerate(runs):
        d, r, h = load(work, run)
        vols = sorted(f for f in os.listdir(d) if f.startswith("volume_"))
        if not vols:
            continue
        z = np.load(os.path.join(d, vols[-1]))
        phi, s = z["phi"], int(z["stride"])
        nz, ny, nx = r["meta"]["shape"]
        ax = fig.add_subplot(1, len(runs), i + 1, projection="3d")
        # interface height per column: number of light-fluid cells below phi=0.5;
        # the periodic domain is rolled by half a period so the bubble sits at the panel centre
        # and the spike (originally at the domain centre) at the four corners.
        hgt = (phi < 0.5).sum(axis=0)
        hgt = np.roll(hgt, (hgt.shape[0] // 2, hgt.shape[1] // 2), axis=(0, 1)) * s
        yy, xx = np.mgrid[0 : hgt.shape[0], 0 : hgt.shape[1]]
        norm = cm.colors.Normalize(vmin=hgt.min(), vmax=hgt.max())
        ax.plot_surface(
            (xx + 0.5) * s,
            (yy + 0.5) * s,
            hgt,
            cmap="coolwarm",
            norm=norm,
            linewidth=0,
            antialiased=False,
            shade=False,
        )
        k = -1
        spike = h["spike_z_over_w"][k] * nx
        bubble = h["bubble_z_over_w"][k] * nx
        for zz in (spike, bubble):
            yy2, xx2 = np.mgrid[0:2, 0:2]
            ax.plot_surface(
                xx2 * nx,
                yy2 * ny,
                np.full((2, 2), zz),
                color="k",
                alpha=0.15,
                shade=False,
            )
        ax.set_title(
            f"{lab}: step {int(z['step'])} (t*={float(z['t_star']):.2f}), stride {s}, rolled by half a period\n"
            f"interface z {hgt.min()}-{hgt.max()} cells (mid {nz / 2:.0f}); "
            f"spike front {spike:.1f} / bubble front {bubble:.1f} (grey planes)",
            fontsize=8,
        )
        ax.set_xlabel("x [cells]")
        ax.set_ylabel("y [cells]")
        ax.set_zlabel("z [cells]")
        mid = nz / 2
        ax.set_zlim(mid - 0.6 * nx, mid + 0.6 * nx)
        ax.set_box_aspect((nx, ny, 1.2 * nx))
        ax.view_init(elev=32, azim=-60)
    fig.suptitle(
        "phi=0.5 interface height z(x,y) from volume_*.npz "
        "(heavy fluid phi=1 above, light phi=0 below; bubble at panel centre, spike at the corners)"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ladder_3d.png"), dpi=130)
    plt.close(fig)


def ladder_profiles(work, out, runs):
    fig, axes = plt.subplots(2, len(runs), figsize=(5 * len(runs), 7.6), squeeze=False)
    for i, (run, lab) in enumerate(runs):
        d, r, h = load(work, run)
        files = sorted(f for f in os.listdir(d) if f.startswith("slice_"))
        nz, nx = r["meta"]["shape"][0], r["meta"]["shape"][-1]
        for name in files:
            z = np.load(os.path.join(d, name))
            step = int(name[6:14])
            t = step * r["meta"]["config"]["u_star"] / nx
            prof = z["profile"][0]
            zz = np.arange(prof.shape[0]) + 0.5
            axes[0][i].plot(prof, zz, label=f"t*={t:.2f}")
            axes[1][i].plot(4 * prof * (1 - prof), zz, label=f"t*={t:.2f}")
        for ax, xl in (
            (axes[0][i], "horizontal mean phi"),
            (axes[1][i], "4<phi>(1-<phi>)  [mixing-width integrand / nx]"),
        ):
            ax.set_xlabel(xl, fontsize=8)
            ax.set_ylabel("z [cells]")
            ax.set_ylim(nz / 2 - 0.45 * nx, nz / 2 + 0.45 * nx)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        axes[0][i].set_title(f"{lab}: horizontally averaged profiles (slice_*.npz)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ladder_profiles.png"), dpi=130)
    plt.close(fig)


def cost_scaling(work, out, runs):
    nls, cells, wall, mlups, pa, pr, est = [], [], [], [], [], [], []
    for run, lab in runs:
        d, r, h = load(work, run)
        sh = r["meta"]["shape"]
        nls.append(r["meta"]["config"]["nl"])
        cells.append(sh[0] * sh[1] * sh[2])
        wall.append(r["wall_seconds"])
        mlups.append(r["mlups_including_diagnostics_io"])
        pa.append(r["gpu_peak_allocated"] / 2**30)
        pr.append(r["gpu_peak_reserved"] / 2**30)
        est.append(r["meta"]["memory_estimate_bytes"] / 2**30)
    steps = [load(work, run)[1]["actual_steps"] for run, _ in runs]
    ms = [1000 * w / max(s, 1) for w, s in zip(wall, steps)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].loglog(cells, ms, "o-", label="measured wall s/step")
    axes[0].loglog(
        cells,
        [c / m / 1e6 * 1000 for c, m in zip(cells, mlups)],
        "s--",
        label="cells/MLUPS",
    )
    axes[0].set_xlabel("cells")
    axes[0].set_ylabel("ms per step")
    axes[0].set_title("cost per step")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    axes[1].loglog(cells, mlups, "o-")
    axes[1].set_xlabel("cells")
    axes[1].set_ylabel("MLUPS (incl. diagnostics+IO)")
    axes[1].set_title("throughput")
    axes[1].grid(alpha=0.3, which="both")
    axes[2].loglog(cells, est, "o--", label="planner estimate")
    axes[2].loglog(cells, pa, "s-", label="measured peak allocated")
    axes[2].loglog(cells, pr, "^-", label="measured peak reserved")
    for c, p_, e in zip(cells, pa, est):
        axes[2].annotate(f"NL={nls[cells.index(c)]} x{p_ / e:.2f}", (c, p_), fontsize=7)
    axes[2].axhline(23.56, color="k", lw=0.8, ls=":")
    axes[2].text(cells[0], 24, "RTX 3090 total VRAM 23.56 GiB", fontsize=7)
    axes[2].set_xlabel("cells")
    axes[2].set_ylabel("GiB")
    axes[2].set_title("device memory")
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cost_scaling.png"), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--ladder", nargs="+", default=[])
    ap.add_argument("--fp", nargs=2, default=None)
    ap.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="NAME=RUN:LABEL,RUN:LABEL...",
        help="history + phase-field figures for a set of variant runs",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [(x.split("=", 1)[0], x.split("=", 1)[1] if "=" in x else x) for x in a.ladder]
    groups = []
    for g in a.group:
        gname, _, spec = g.partition("=")
        gruns = []
        for item in spec.split(","):
            run, _, lab = item.partition(":")
            gruns.append((run, lab or run))
        groups.append((gname, gruns))

    def group_figs():
        for gname, gruns in groups:
            group_hist(a.work, a.out, gname, gruns)
            ladder_fields(a.work, a.out, gruns, name=f"group_{gname}_fields")

    for fn in (
        lambda: ladder_hist(a.work, a.out, runs) if runs else None,
        lambda: ladder_fields(a.work, a.out, runs) if runs else None,
        lambda: ladder_3d(a.work, a.out, runs) if runs else None,
        lambda: ladder_profiles(a.work, a.out, runs) if runs else None,
        lambda: cost_scaling(a.work, a.out, runs) if runs else None,
        lambda: fp_compare(a.work, a.out, a.fp[0], a.fp[1]) if a.fp else None,
        group_figs if groups else None,
    ):
        try:
            fn()
        except Exception as e:  # best effort, report on stdout
            print("figure failed:", type(e).__name__, e)
    print("plots written to", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
