"""Re-plot the cloud figures from saved snapshots (no solver run)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "paper")

plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})


def panels(files, title, fname, nshow=4, mask=None, labels=None):
    files = files[:: max(1, len(files) // nshow)][:nshow]
    fig, axes = plt.subplots(1, len(files), figsize=(1.9 * len(files), 2.4))
    if len(files) == 1:
        axes = [axes]
    last = None
    for k, (ax, f) in enumerate(zip(axes, files)):
        phi = np.load(f)
        ny, nx = phi.shape
        last = ax.imshow(phi, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                         interpolation="nearest")
        if mask is not None:
            ax.imshow(np.where(mask, 0.0, np.nan), origin="lower", cmap="Greys",
                      vmin=-0.8, vmax=0.35, interpolation="nearest", alpha=0.9)
        ax.set_title(labels[k] if labels else
                     "step " + os.path.basename(f)[4:9].lstrip("0"), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
    fig.suptitle(title, fontsize=9, y=1.03)
    cb = fig.colorbar(last, ax=list(axes), fraction=0.022, pad=0.012)
    cb.set_label("φ")
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)
    print(" wrote", fname)


def porous_mask(nx=130, ny=64, radius=4.5, ncol=6, nrow=5, x0=22.0, dx=18.0,
                y0=8.0, dy=12.0):
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    m = np.zeros((ny, nx), bool)
    for k in range(ncol):
        cx = x0 + dx * k
        off = 0.0 if k % 2 == 0 else 0.5 * dy
        for j in range(nrow):
            cy = y0 + dy * j + off
            m |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
    return m


def branch_mask(nx=160, ny=44):
    yy, xx = np.mgrid[0:ny, 0:nx].astype(int)
    inlet = (xx < 12) & (yy >= 8) & (yy < 36)
    chA = (xx >= 12) & (xx < 120) & (yy >= 8) & (yy < 18)
    capA = (xx >= 120) & (xx < 150) & (yy >= 6) & (yy < 38)
    chB = (xx >= 12) & (xx < 80) & (yy >= 28) & (yy < 36)
    return ~(inlet | chA | capA | chB)


def main():
    for tag, sig in (("sigma0", "0.00"), ("sigma002", "0.02")):
        d = os.path.join(OUT, "snap_branch_" + tag)
        if not os.path.isdir(d):
            continue
        files = sorted(os.path.join(d, f) for f in os.listdir(d)
                       if f.endswith(".npy"))
        labs = ["t = %.0f" % (int(os.path.basename(f)[4:9]) * 0.05)
                for f in files[:: max(1, len(files) // 4)][:4]]
        panels(files, "water into gas: through branch and dead end (σ = %s)" % sig,
               "fig_branch_%s.png" % tag, nshow=4, mask=branch_mask(),
               labels=labs)

    d = os.path.join(OUT, "snap_porous")
    if os.path.isdir(d):
        files = sorted(os.path.join(d, f) for f in os.listdir(d)
                       if f.endswith(".npy"))
        labs = ["t = %.0f" % (int(os.path.basename(f)[4:9]) * 0.05)
                for f in files[:: max(1, len(files) // 4)][:4]]
        panels(files, "piston-driven gas displacement through a cylinder array",
               "fig_porous.png", nshow=4, mask=porous_mask(), labels=labs)


if __name__ == "__main__":
    main()
