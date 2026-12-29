#!/usr/bin/env python3
"""Plot archived H2 force histories and force-closure diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nf1-fx", required=True)
    ap.add_argument("--nf5-fx", required=True)
    ap.add_argument("--nf1-summary", required=True)
    ap.add_argument("--nf5-summary", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s1, s5 = _load(args.nf1_summary), _load(args.nf5_summary)
    f1, f5 = np.loadtxt(args.nf1_fx, comments="#"), np.loadtxt(args.nf5_fx, comments="#")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for fx, s, label, color in ((f1, s1, "nu_floor=1e-3", "tab:blue"), (f5, s5, "nu_floor=5e-4", "tab:red")):
        q = 0.5 * float(s.get("rho0", 1.0)) * float(s["u_in"]) ** 2 * float(s["area"])
        ct = fx[:, 1] / q
        ax.plot(fx[:, 0], ct, color=color, linewidth=1.1, label=label)
        ax.axhline(ct.mean(), color=color, linestyle="--", alpha=0.7)
    ax.set_xlabel("post-warmup step")
    ax.set_ylabel("total-force C_T")
    ax.set_title("Archived H2 endpoint histories")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "H2_fig_archived_window.png", dpi=110)
    plt.close(fig)

    labels = ["total", "tangential ME", "normal ME", "wall-law friction", "wall-law sum"]
    vals1 = [f1[:, 1].mean() / (0.5 * s1["u_in"] ** 2 * s1["area"]), f1[:, 4].mean() / (0.5 * s1["u_in"] ** 2 * s1["area"]), f1[:, 7].mean() / (0.5 * s1["u_in"] ** 2 * s1["area"]), s1["cd_fric_law"], s1["cd_law"]]
    vals5 = [f5[:, 1].mean() / (0.5 * s5["u_in"] ** 2 * s5["area"]), f5[:, 4].mean() / (0.5 * s5["u_in"] ** 2 * s5["area"]), f5[:, 7].mean() / (0.5 * s5["u_in"] ** 2 * s5["area"]), s5["cd_fric_law"], s5["cd_law"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(x - 0.18, vals1, width=0.36, label="nu_floor=1e-3", color="tab:blue")
    ax.bar(x + 0.18, vals5, width=0.36, label="nu_floor=5e-4", color="tab:red")
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("force coefficient")
    ax.set_title("Archived H2 force-closure diagnostic")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "H2_fig_archived_force_closure.png", dpi=110)
    plt.close(fig)
    print(json.dumps({"figures": ["H2_fig_archived_window.png", "H2_fig_archived_force_closure.png"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
