#!/usr/bin/env python3
"""X308 figures: reference contamination and its remediation.

Renders a two-panel figure from the remediation record (zero hand-copied
numbers)::

    python3 tools/suboff_accuracy/x308_make_figures.py --out <path>.png

Panel A: stored vs corrected reference per unique artifact, with the blanket
literal applied by the merged X52 fix for comparison.
Panel B: stored vs corrected reference-derived error (log scale).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD = REPO_ROOT / "docs" / "suboff_accuracy" / "X308_reference_chain_remediation.json"
BLANKET_LITERAL = 0.003142


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dpi", type=int, default=90)
    args = parser.parse_args(argv)

    record = json.loads(RECORD.read_text(encoding="utf-8"))
    entries = [e for e in record["artifacts"] if e["scope"] == "consumer"]
    names = [Path(e["path"]).stem for e in entries]
    stored = [e["stored_ct_reference"] for e in entries]
    corrected = [e["corrected_ct_reference"] for e in entries]
    err_stored = [e["stored_reference_error_pct"] for e in entries]
    err_new = [e["corrected_reference_error_pct"] for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    width = 0.27
    xs = range(len(names))

    ax = axes[0]
    ax.bar([x - width for x in xs], stored, width, label="stored (appended hull)", color="#c0392b")
    ax.bar(list(xs), [BLANKET_LITERAL] * len(names), width, label="merged fix literal", color="#e67e22")
    ax.bar([x + width for x in xs], corrected, width, label="anchor-correct (this lane)", color="#27ae60")
    for x, (s, c) in enumerate(zip(stored, corrected)):
        ax.annotate(
            f"{(s - c) / c * 100:+.1f}%",
            xy=(x - width, s),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("ct_reference")
    ax.set_title("A. reference per artifact", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar([x - width / 2 for x in xs], err_stored, width, label="stored", color="#c0392b")
    ax.bar([x + width / 2 for x in xs], err_new, width, label="recomputed", color="#27ae60")
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("reference_error_pct (log)")
    ax.set_title("B. reference-derived error", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("X308: SUBOFF bare-hull reference chain (0 solver steps)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())