#!/usr/bin/env python3
"""Plot the X292 RANS reference band against the main-anchor reference.

Reads ``docs/suboff_accuracy/X292_sp1_reference_band.json`` and writes a PNG
outside the repository (the repository keeps only machine-readable evidence).
The figure is a reference comparison, not a field quantity: no solver was run.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "docs" / "suboff_accuracy" / "X292_sp1_reference_band.json"
DEFAULT_OUT = Path(tempfile.gettempdir()) / "x292_sp1_reference_band.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--entry", type=Path, default=ENTRY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args(argv)

    entry = json.loads(args.entry.read_text(encoding="utf-8"))
    anchor = entry["experimental_anchor"]
    recs = entry["rans_records"]
    tr = {r["record_id"]: r for r in entry["re_transfer"]["records"]}
    ref = anchor["C_T_ref_analytic"]
    strict = entry["reference_disagreement"]["strict_gate_pct"]
    gate = entry["reference_disagreement"]["gate_pct"]

    labels = [f"{r['record_id']} ({r['cells']} cells)" for r in recs]
    raw = [r["C_T_wetted_SP0"] for r in recs]
    model_a = [tr[r["record_id"]]["C_T_model_A_viscous_scaled"] for r in recs]
    model_b = [tr[r["record_id"]]["C_T_model_B_total_scaled"] for r in recs]
    y = list(range(len(recs)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)

    ax1.axvspan(ref * (1 - gate / 100), ref * (1 + gate / 100), color="#e8f0fe",
                label=f"anchor +/-{gate:g}% gate")
    ax1.axvspan(ref * (1 - strict / 100), ref * (1 + strict / 100), color="#c6dafc",
                label=f"anchor +/-{strict:g}% strict")
    ax1.axvline(ref, color="black", lw=1.4, label="experimental anchor (analytic basis)")
    ax1.plot(raw, y, "o", color="#1f77b4", label="raw RANS C_T (record Re)")
    ax1.plot(model_a, y, "s", color="#d62728", label="transferred, viscous-only scaling")
    ax1.plot(model_b, y, "^", color="#2ca02c", label="transferred, total scaling")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlabel("C_T (analytic bare-hull wetted-area basis)")
    ax1.set_title("RANS reference band vs main-anchor reference")
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(alpha=0.3)

    dev_raw = [100.0 * (v / ref - 1.0) for v in raw]
    dev_a = [100.0 * (v / ref - 1.0) for v in model_a]
    dev_b = [100.0 * (v / ref - 1.0) for v in model_b]
    ax2.axvspan(-gate, gate, color="#e8f0fe")
    ax2.axvspan(-strict, strict, color="#c6dafc")
    ax2.axvline(0.0, color="black", lw=1.4)
    ax2.plot(dev_raw, y, "o", color="#1f77b4")
    ax2.plot(dev_a, y, "s", color="#d62728")
    ax2.plot(dev_b, y, "^", color="#2ca02c")
    ax2.set_xlabel("deviation from the experimental anchor (%)")
    ax2.set_title("same data as deviation; shaded bands are the 3% and 5% windows")
    ax2.grid(alpha=0.3)

    fig.suptitle("X292: Reynolds transfer of the RANS reference band "
                 f"(transfer factor {entry['re_transfer']['transfer_factor']:.6f}, "
                 f"band spread {entry['reference_disagreement']['spread_all_records_pct']:.3f}%)",
                 fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
