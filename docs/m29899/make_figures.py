"""Generate report figures for XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION (m29899).

All numbers are read from the run artifact (validation_result.json) — zero
hand copying.  Run from the repo root:

    python3 docs/m29899/make_figures.py <artifact_dir> <out_dir>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(artifact_dir: str, out_dir: str) -> None:
    art = Path(artifact_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((art / "validation_result.json").read_text())
    cal = data["calibration"]
    rows = data["test_results"]

    psi_l, psi_v = cal["psi_l"], cal["psi_v"]

    # ---- fig 1: calibration curve, measured vs Young ---------------------
    pts = [p for p in cal["points"] if p["status"] == "ok" and math.isfinite(p["theta_measured"])]
    fw = [p["f_w"] for p in pts]
    th = [p["theta_measured"] for p in pts]
    fw_grid = np.linspace(min(fw) - 0.05, max(fw) + 0.05, 200)
    cos_young = (fw_grid * psi_l - psi_v) / (psi_l - psi_v)
    cos_young = np.clip(cos_young, -1.0, 1.0)
    th_young = np.degrees(np.arccos(cos_young))

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=100)
    ax.plot(fw_grid, th_young, "k--", lw=1.5, label="Young relation (theory)")
    ax.plot(fw, th, "o-", color="tab:blue", lw=1.8, ms=6,
            label=f"measured $\\theta(f_w)$  ({cal['nx']}x{cal['ny']}, R={cal['radius']}, {cal['steps']} steps)")
    for r in rows:
        if math.isfinite(r.get("fw", float("nan"))):
            ax.axvline(r["fw"], color="tab:red", lw=0.7, alpha=0.5)
            ax.annotate(f"hold-out {r['theta_target']:.0f}$^\\circ$",
                        (r["fw"], 8), rotation=90, fontsize=7, color="tab:red", va="bottom")
    ax.set_xlabel("$f_w = \\psi_w / \\psi_l$ (wall wetting fraction)")
    ax.set_ylabel("equilibrium contact angle $\\theta$ [deg]")
    ax.set_title("Huang-2007 calibration curve vs Young relation\n"
                 f"slope ratio = {cal['slope_ratio']:.2f}x, neutral wall "
                 f"$f_w^*$: Young {cal['neutral_fw_young']:.3f} vs measured {cal['neutral_fw_measured']:.3f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig1_calibration_curve.png")
    plt.close(fig)

    # ---- fig 2: hold-out ref vs got --------------------------------------
    ok = [r for r in rows if math.isfinite(r.get("error_pct", float("nan")))]
    labels = [f"{r['theta_target']:.0f}$^\\circ$" for r in ok]
    got = [r["theta_measured"] for r in ok]
    ref = [r["theta_target"] for r in ok]
    err = [r["error_pct"] for r in ok]
    x = np.arange(len(ok))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.4), dpi=100,
                                 gridspec_kw={"height_ratios": [1.4, 1]})
    a1.plot(x, ref, "k--o", ms=7, label="target (ref)")
    a1.plot(x, got, "s-", color="tab:green", ms=7, label="measured (got)")
    for i, r in enumerate(ok):
        a1.annotate(f"{r['error_pct']:.1f}%", (i, max(ref[i], got[i]) + 2),
                    ha="center", fontsize=8,
                    color="tab:green" if r["error_pct"] < 15 else "tab:red")
    a1.axhline(0, color="none")
    a1.set_ylabel("contact angle [deg]")
    a1.set_title("Hold-out validation: prescribed vs measured\n"
                 "(angles not in the calibration sweep; 15% gate)")
    a1.set_xticks(x, labels)
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)

    colors = ["tab:green" if e < 15 else "tab:red" for e in err]
    a2.bar(x, err, color=colors)
    a2.axhline(15.0, color="k", ls="--", lw=1.2, label="15% gate")
    a2.set_ylabel("relative error [%]")
    a2.set_xticks(x, labels)
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig2_holdout_ref_vs_got.png")
    plt.close(fig)

    # ---- fig 3: density field snapshot (local 2000-step run) -------------
    repo_root = Path(__file__).resolve().parents[2]
    snap = repo_root / "runs" / "m29899" / "field_snapshot_fw05241.pt"
    snapshot_array = art / "field_snapshot_fw05241.npy"
    snapshot_meta = art / "field_meta_fw05241.json"
    if snapshot_array.is_file() and snapshot_meta.is_file():
        rho = np.load(snapshot_array, allow_pickle=False)
        snapshot = json.loads(snapshot_meta.read_text())
    elif snap.is_file():
        import torch

        snapshot = torch.load(snap, weights_only=False)
        rho = snapshot["rho"].numpy()
    else:
        rho = None
    if rho is not None:
        meas = snapshot["meas"]
        fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=100)
        im = ax.imshow(rho, origin="lower", cmap="viridis",
                       vmin=0.5 * (1.957 + 0.1596) - 0.35,
                       vmax=0.5 * (1.957 + 0.1596) + 0.35, aspect="auto")
        ax.set_title(f"Sessile drop density field, $f_w$={snapshot['fw']} "
                     f"(2000-step relaxation snapshot)\n"
                     f"measured $\\theta$ = {meas['theta_deg']:.1f}$^\\circ$, "
                     f"$R_{{fit}}$ = {meas['R_fit']:.1f} cells")
        ax.set_xlabel("x [cells]")
        ax.set_ylabel("y [cells]")
        fig.colorbar(im, ax=ax, label="$\\rho$ (lattice units)")
        fig.tight_layout()
        fig.savefig(out / "fig3_density_field.png")
        plt.close(fig)
    else:
        print(f"WARNING: snapshot missing in {art} and at {snap}; fig3 skipped")

    print("figures written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
