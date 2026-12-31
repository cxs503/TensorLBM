"""Figures for the X299 fp32/fp64 period-2 control.

Everything is read from the committed evidence (arm JSONs + probe JSON); no number is typed
in.  The script writes two PNGs into ``--out-dir`` and prints a JSON list of
``{name, caption, png_base64}`` entries for the progress report.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"fp32": "#d1495b", "fp64": "#2e6f95"}
LABELS = {
    "X299_A_L20_fp32": "A fp32",
    "X299_B_L20_fp64": "B fp64",
    "X299_C_L20_fp64_sponge": "C fp64+sponge",
    "X299_D_L20_fp32_sponge": "D fp32+sponge",
}


def _arm(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def figure_one(arms: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=78)
    ax = axes[0]
    for data in arms:
        name = data["x299"]["arm"]["name"]
        if name not in LABELS:
            continue
        env = np.abs(np.asarray(data["x299"]["primary"]["envelope"], dtype=float))
        block = data["x299"]["primary"]["block"]
        steps = (np.arange(env.size) + 0.5) * block
        color = COLORS[data["x299"]["arm"]["dtype"]]
        style = "--" if data["x299"]["arm"]["inlet_sponge"] else "-"
        ax.semilogy(steps, np.maximum(env, 1e-12), style, color=color, lw=1.4, label=LABELS[name])
    ax.set_xlabel("step")
    ax.set_ylabel("|odd/even envelope| of the CV force")
    ax.set_title("(a) force alternation envelope")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    for data in arms:
        name = data["x299"]["arm"]["name"]
        if name not in ("X299_A_L20_fp32", "X299_B_L20_fp64"):
            continue
        prof = data["analysis"]["roi_field"]["ux"]["blocks"]["last_block_axial_rms_profile"]
        color = COLORS[data["x299"]["arm"]["dtype"]]
        ax.semilogy(np.arange(len(prof)), np.maximum(np.asarray(prof, dtype=float), 1e-12),
                    "-o", ms=2.5, lw=1.2, color=color, label=LABELS[name])
    ax.set_xlabel("x index (inlet at x=0)")
    ax.set_ylabel("Nyquist amplitude of ux (last block)")
    ax.set_title("(b) axial profile of the grid-scale mode")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, format="png")
    plt.close(fig)


def figure_two(probe: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=78)
    ax = axes[0]
    for operator, marker in (("smagorinsky_bgk", "o"), ("pure_bgk", "s"), ("gemm", "^")):
        key = {
            "smagorinsky_bgk": "clamp_ladder",
            "pure_bgk": "pure_bgk_ladder",
            "gemm": "gemm_ladder",
        }[operator]
        for dtype_name, style in (("fp64", "-"), ("fp32", ":")):
            rows = [r for r in probe[key] if r["dtype"] == dtype_name and r["cs"] == 0.0]
            if not rows:
                continue
            x = [r["delta"] for r in rows]
            y = [r["delta_eff"] for r in rows]
            ax.loglog(x, y, style + marker, ms=3, lw=1.1, color=COLORS[dtype_name],
                      label=f"{operator} {dtype_name}")
    lim = [1e-6, 2e-3]
    ax.loglog(lim, lim, color="0.5", lw=0.8, ls="--", label="delta_eff = delta")
    ax.set_xlabel("nominal delta = tau - 0.5")
    ax.set_ylabel("measured delta_eff")
    ax.set_title("(a) relaxation clamp of the collision operators")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, frameon=False)

    ax = axes[1]
    for operator, marker in (("smagorinsky_bgk", "o"), ("pure_bgk", "s")):
        for dtype_name, style in (("fp64", "-"), ("fp32", ":")):
            rows = [
                r
                for r in probe["traces"]
                if r["operator"] == operator
                and r["dtype"] == dtype_name
                and r["e_effective"] is not None
            ]
            if not rows:
                continue
            x = [r["eps"] for r in rows]
            y = [max(abs(r["e_effective"]), 1e-12) for r in rows]
            ax.loglog(x, y, style + marker, ms=3, lw=1.1, color=COLORS[dtype_name],
                      label=f"{operator} {dtype_name}")
    ax.axhline(0.20, color="0.4", ls="--", lw=0.8)
    ax.text(1.2e-5, 0.30, "stall (|e| >= 0.2)", fontsize=6)
    ax.set_xlabel("stress-mode amplitude eps")
    ax.set_ylabel("|viscosity error| at the operator delta_eff")
    ax.set_title("(b) fp32 stall threshold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out, format="png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [_arm(Path(p)) for p in args.arms]
    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))

    f1 = out_dir / "x299_fig1_envelope_and_profile.png"
    f2 = out_dir / "x299_fig2_clamp_and_stall.png"
    figure_one(arms, f1)
    figure_two(probe, f2)

    entries = []
    for path, caption in (
        (
            f1,
            "X299 field-level fp32/fp64 control: (a) magnitude of the 20-step odd/even envelope "
            "of the control-volume force for the four L=20 arms; (b) axial profile of the "
            "grid-scale (Nyquist) amplitude of ux in the last block, fp32 versus fp64.",
        ),
        (
            f2,
            "X299 operator probe: (a) measured effective relaxation delta_eff against the nominal "
            "delta for the runner's Smagorinsky-BGK kernel, pure BGK and the GEMM fast path; "
            "(b) viscosity-recovery error at the operator's delta_eff against the stress-mode "
            "amplitude, showing the fp32 stall threshold.",
        ),
    ):
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        entries.append({"name": path.stem, "caption": caption, "png_base64": data})
    print(json.dumps(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
