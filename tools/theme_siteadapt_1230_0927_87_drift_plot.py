"""Comparison plot for the SUBOFF fast-path vs production-chain 100-step drift.

Reads the history JSON written by the verification script and draws:
(1) the x-force history of both paths, (2) the C_T history of both paths,
(3) the per-step relative difference of the force.  The figure is saved as
PNG for the report; all numbers come from the JSON (zero hand-copy).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HIST = REPO / "docs" / "theme_siteadapt_1230_0927_87_drift_verify_hist.json"
OUT = REPO / "docs" / "theme_siteadapt_1230_0927_87_drift_verify.png"


def main() -> int:
    d = json.loads(HIST.read_text())
    steps = d["steps"]
    fx_fast = np.array(d["fx_fast"])
    fx_ref = np.array(d["fx_ref"])
    ct_fast = np.array(d["ct_fast"])
    ct_ref = np.array(d["ct_ref"])
    rel = np.abs(fx_fast - fx_ref) / np.abs(fx_ref).max()

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    x = np.arange(1, steps + 1)

    axes[0].plot(x, fx_fast, label="fast path", lw=1.2)
    axes[0].plot(x, fx_ref, label="production chain", lw=1.2, ls="--")
    axes[0].set_ylabel("x-force (lattice)")
    axes[0].legend()
    axes[0].set_title("SUBOFF L=20/P=1, 100 steps: fast path vs production chain")

    axes[1].plot(x, ct_fast, label="fast path", lw=1.2)
    axes[1].plot(x, ct_ref, label="production chain", lw=1.2, ls="--")
    axes[1].set_ylabel("C_T")
    axes[1].legend()

    axes[2].plot(x, rel, lw=1.2)
    axes[2].axhline(1e-5, color="r", ls=":", label="pre-declared 1e-5")
    axes[2].set_ylabel("rel. force diff")
    axes[2].set_xlabel("step")
    axes[2].legend()
    axes[2].set_yscale("log")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"saved {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
