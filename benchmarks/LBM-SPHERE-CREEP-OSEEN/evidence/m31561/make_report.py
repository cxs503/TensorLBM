#!/usr/bin/env python3
"""Generate the paper-level progress report (markdown) for LBM-SPHERE-CREEP-OSEEN T1 rework2.

Reads ``runs/LBM-SPHERE-CREEP-OSEEN-convergence/postprocess/results.json`` (zero-hand-copy)
and writes ``report.md`` + ``report.json`` (for POST /tensor/reports).

Six elements:
  1. Case introduction (physics / geometry / parameter table)
  2. Method (solver chain / force estimator / key settings)
  3. Results (number tables, program-injected)
  4. Figures (convergence + error, embedded as base64)
  5. Caveats (pitfalls / limitations / applicability)
  6. Error verdict (per-quantity vs reference, explicit <3 % answer)
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
RUN_ROOT = REPO_ROOT / "runs" / "LBM-SPHERE-CREEP-OSEEN-convergence"


def b64_png(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=RUN_ROOT / "postprocess")
    output_dir = ap.parse_args().output_dir
    with (output_dir / "results.json").open() as f:
        rep = json.load(f)

    verdict = rep["verdict"]
    lines = []
    lines.append(
        "# LBM-SPHERE-CREEP-OSEEN T1 rework2 — Creeping-flow sphere drag grid-convergence scan"
    )
    lines.append("")
    lines.append(f"**Mission**: m31561 · **Job**: {rep['job_id']} · **Anchor**: {rep['anchor']}")
    lines.append(f"**Verdict**: {'PASS' if verdict['pass'] else 'HONEST FAIL'}")
    lines.append("")

    # 1. Case introduction
    lines.append("## 1. Case introduction")
    lines.append("")
    lines.append("Creeping-flow (Stokes/Oseen) drag on a sphere. The exact Stokes limit is")
    lines.append("`Cd = 24/Re` (Re → 0); Oseen's (1913) first-order inertial correction is")
    lines.append(
        "`Cd = (24/Re)(1 + 3Re/8)`. The LBM solver is validated against these closed forms"
    )
    lines.append("where the Schiller-Naumann correlation is used well outside its validated range.")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    lines.append("| Geometry | Sphere, D = 1 m (reference length) |")
    lines.append("| Fluid | Water-like, ρ = 1000 kg/m³, ν = 1e-6 m²/s |")
    lines.append("| Lattice | D3Q19 + BGK + half-way bounce-back |")
    lines.append("| Force | Momentum exchange (wet-node variant) |")
    lines.append("| Re range | 0.01 – 1.0 (this scan: representative Re) |")
    lines.append("")

    # 2. Method
    lines.append("## 2. Method")
    lines.append("")
    lines.append("Solver chain: `tensorlbm.general_sim` (GeneralSimEngine) — D3Q19 + BGK +")
    lines.append("half-way bounce-back + far-field BC. Force by Ladd (1994) momentum exchange,")
    lines.append("wet-node variant (exact half-way-BB momentum transfer over the complete")
    lines.append("fluid→solid link set). Lattice velocity `u_lb` set per arm to keep the density")
    lines.append("anomaly `12 u_lb²/Re` within the weakly-compressible budget; `nu_lb = u_lb D/Re`")
    lines.append("keeps the lattice Reynolds number (the physics) unchanged.")
    lines.append("")
    lines.append(
        "Grid-convergence model: `Cd(D) = Cd_inf + C·D^(-p)`. Richardson order from 3 grids:"
    )
    lines.append("`p = log[(Cd_coarse − Cd_mid)/(Cd_mid − Cd_fine)] / log(r)`, `r = D_mid/D_fine`.")
    lines.append("")

    # 3. Results
    lines.append("## 3. Results")
    lines.append("")
    for re_key, v in rep["per_re"].items():
        lines.append(f"### {re_key}")
        lines.append("")
        lines.append(
            f"Reference: Stokes = {v['ref_Stokes']:.4f}, Oseen = {v['ref_Oseen']:.4f}, "
            f"Schiller-Naumann = {v['ref_SchillerNaumann']:.4f}"
        )
        lines.append("")
        lines.append(
            "| D (cells) | Domain | Cells | τ | Cd | err vs Stokes | err vs Oseen | stab % | drift % |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for a in v["arms"]:
            dom = "×".join(str(int(x)) for x in a["domain_lu"])
            lines.append(
                f"| {a['D_cells']} | {dom} | {a['total_cells']:,} | {a['tau']:.2f} | "
                f"{a['Cd']:.4f} | {a['err_vs_Stokes_pct']:+.2f} % | {a['err_vs_Oseen_pct']:+.2f} % | "
                f"{a['window_stability_pct']:.3f} | {a['window_drift_pct']:.3f} |"
            )
        lines.append("")
        conv = v["convergence"]
        lines.append(
            f"Richardson order **p = {conv['order_richardson']:.3f}** "
            f"(two-grid: {conv['order_two_grid_coarse_mid']:.3f} / "
            f"{conv['order_two_grid_mid_fine']:.3f}); "
            f"extrapolated Cd_inf = {conv['Cd_extrapolated']:.4f}"
        )
        lines.append("")
        crit = v["criteria"]
        lines.append(
            f"Criteria: C1(≥3 grids converged)={'PASS' if crit['c1_ge3_grids_converged'] else 'FAIL'} · "
            f"C2(Stokes ≤15 %)={'PASS' if crit['c2_stokes_err_le_15pct'] else 'FAIL'} · "
            f"C2(Oseen ≤15 %)={'PASS' if crit['c2_oseen_err_le_15pct'] else 'FAIL'} · "
            f"C3(order ≥1.8)={'PASS' if crit['c3_order_ge_1p8'] else 'FAIL'}"
        )
        lines.append("")

    # 4. Figures
    lines.append("## 4. Figures")
    lines.append("")
    figures = []
    for re_key in rep["per_re"]:
        tag = re_key.replace("Re", "re")
        for prefix in ("fig_convergence", "fig_error"):
            p = output_dir / f"{prefix}_{tag}.png"
            if p.exists():
                lines.append(f"![{prefix} {re_key}]({p.name})")
                figures.append(
                    {"name": p.name, "caption": f"{prefix} {re_key}", "png_base64": b64_png(p)}
                )
    lines.append("")

    # 5. Caveats
    lines.append("## 5. Caveats")
    lines.append("")
    lines.append("- The wet-node MEM estimator is the exact half-way-BB momentum transfer; the")
    lines.append("  standard Ladd sum form pairs populations from two different steps and only")
    lines.append("  covers the 6 face-adjacent links (pre-fix baseline, known to under-predict).")
    lines.append(
        "- `u_lb` must be small enough that the density anomaly `12 u_lb²/Re` stays within"
    )
    lines.append("  the weakly-compressible budget; the per-arm value is set accordingly.")
    lines.append("- Confinement (blockage) is controlled by `pad` (domain = (2·pad+1)·D); the")
    lines.append("  transverse blockage is `1/(domain/D)` per arm (see results.json).")
    lines.append("- The convergence order is sensitive to the grid sequence (geometric ratio r);")
    lines.append("  a non-geometric sequence would bias the Richardson estimate.")
    lines.append("")

    # 6. Error verdict
    lines.append("## 6. Error verdict")
    lines.append("")
    lines.append("| Quantity | Reference | Got | Rel. error | <3 %? | ≤15 % gate |")
    lines.append("|---|---|---|---|---|---|")
    for re_key, v in rep["per_re"].items():
        for a in v["arms"]:
            for ref_name, ref_val, err_key in (
                ("Stokes", v["ref_Stokes"], "err_vs_Stokes_pct"),
                ("Oseen", v["ref_Oseen"], "err_vs_Oseen_pct"),
            ):
                err = a[err_key]
                lines.append(
                    f"| {re_key} D={a['D_cells']} Cd vs {ref_name} | {ref_val:.4f} | {a['Cd']:.4f} | "
                    f"{err:+.2f} % | {'yes' if abs(err) < 3 else 'no'} | "
                    f"{'PASS' if abs(err) <= 15 else 'FAIL'} |"
                )
    lines.append("")
    lines.append(f"**Overall verdict**: {'PASS' if verdict['pass'] else 'HONEST FAIL'}")
    lines.append("")

    md = "\n".join(lines)
    (output_dir / "report.md").write_text(md)

    report = {
        "title": "LBM-SPHERE-CREEP-OSEEN T1 rework2 — creeping-flow sphere drag grid-convergence scan",
        "summary": (
            f"Grid-convergence scan (D=8/16/32) of creeping-flow sphere drag vs Stokes (24/Re) and "
            f"Oseen (24/Re)(1+3Re/8). Verdict: {'PASS' if verdict['pass'] else 'HONEST FAIL'}."
        ),
        "scenario_key": "LBM-SPHERE-CREEP-OSEEN",
        "mission_id": 31561,
        "tags": ["lbm", "sphere", "creeping-flow", "stokes", "oseen", "grid-convergence", "m31561"],
        "markdown": md,
        "figures": figures,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {output_dir / 'report.md'} and {output_dir / 'report.json'}")
    print(f"verdict: {'PASS' if verdict['pass'] else 'HONEST FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
