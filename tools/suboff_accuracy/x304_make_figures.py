"""X304 -- figures for the boundary-factor audit (report material, not checked-in evidence).

Reads ``docs/suboff_accuracy/X304_boundary_factor.json`` and renders

* left panel: per-block rms amplitude of the roi-field ux Nyquist mode for the five arms
  (log scale, 40-step blocks);
* right panel: last-block peak Nyquist amplitude and run-averaged coherent Nyquist map
  maximum per arm (log scale).

The PNG is written to the path given by ``--out`` (the evidence-file policy keeps binary
artefacts out of the repository).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARM_ORDER = ("P0", "P1", "P2", "P3", "P4")
LABELS = {
    "P0": "P0 hull, far-field x2 (production)",
    "P1": "P1 hull, far-field x1",
    "P2": "P2 hull, sponge x- + far-field x1",
    "P3": "P3 channel, far-field x2",
    "P4": "P4 channel, sponge x- + far-field x1",
}
COLOURS = {"P0": "#1f77b4", "P1": "#ff7f0e", "P2": "#2ca02c", "P3": "#d62728", "P4": "#9467bd"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--evidence", default=str(ROOT / "docs/suboff_accuracy/X304_boundary_factor.json"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args(argv)

    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    arms = evidence["arms"]
    post = evidence["post_hoc_diagnostics"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    ax = axes[0]
    for arm in ARM_ORDER:
        rms = arms[arm]["field_ux_mode_rms_per_block"]
        if not rms:
            continue
        ax.semilogy(
            np.arange(1, len(rms) + 1),
            rms,
            marker="o",
            ms=3.5,
            lw=1.4,
            color=COLOURS[arm],
            label=LABELS[arm],
        )
    ax.set_xlabel("40-step block index")
    ax.set_ylabel("rms amplitude of the ux Nyquist mode")
    ax.set_title("field mode amplitude per block (fp64, L=20)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    width = 0.38
    positions = np.arange(len(ARM_ORDER))
    last = [post["last_block_mode_max"].get(arm) or np.nan for arm in ARM_ORDER]
    mean = [arms[arm]["full_domain_ux_nyquist_max"] or np.nan for arm in ARM_ORDER]
    ax.bar(positions - width / 2, last, width, label="last-block peak", color="#4c72b0")
    ax.bar(positions + width / 2, mean, width, label="run-averaged map max", color="#dd8452")
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels(ARM_ORDER)
    ax.set_ylabel("ux Nyquist amplitude")
    ax.set_title("amplitude metrics per arm")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
