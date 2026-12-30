#!/usr/bin/env python3
"""Render the X168 audit report and comparison figure from committed JSON."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/suboff_accuracy"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x168_x128_stairstep_audit as audit  # noqa: E402

DEFAULT_EVIDENCE = ROOT / "docs/suboff_accuracy/X168_x128_stairstep_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X168_x128_stairstep_audit.md"


def _figure(evidence: dict, path: Path) -> None:
    Ls = evidence["analysis"]["L"]
    hard_x128 = [evidence["cases"][f"L{int(L)}_eps1e-06"]["x128_style"]["C_T"] for L in Ls]
    hard_dense = [evidence["cases"][f"L{int(L)}_eps1e-06"]["dense_tail"]["C_T"] for L in Ls]
    soft_x128 = [evidence["cases"][f"L{int(L)}_eps0.5"]["x128_style"]["C_T"] for L in Ls]
    soft_dense = [evidence["cases"][f"L{int(L)}_eps0.5"]["dense_tail"]["C_T"] for L in Ls]
    period2 = [evidence["cases"][f"L{int(L)}_eps1e-06"]["period2"]["relative_amplitude_pct"] for L in Ls]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogy(Ls, hard_x128, "o-", label="hard: X128 final sample")
    axes[0].semilogy(Ls, hard_dense, "o--", label="hard: 50-sample tail mean")
    axes[0].semilogy(Ls, soft_x128, "s-", label="soft: X128 final sample")
    axes[0].semilogy(Ls, soft_dense, "s--", label="soft: 50-sample tail mean")
    axes[0].set_xlabel("hull length L (lattice units)")
    axes[0].set_ylabel("C_T (dimensionless)")
    axes[0].set_title("Single-sample vs dense-tail coefficient")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot(Ls, period2, "o-", color="tab:red")
    axes[1].axhline(100.0, color="black", linestyle=":", linewidth=1)
    axes[1].set_xlabel("hull length L (lattice units)")
    axes[1].set_ylabel("period-2 amplitude / tail mean (%)")
    axes[1].set_title("Hard-geometry alternating force mode")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    from PIL import Image

    with Image.open(path) as image:
        image.convert("RGB").quantize(colors=64).save(path, optimize=True)


def _markdown(evidence: dict) -> str:
    analysis = evidence["analysis"]
    hard_prior_diffs = [abs(evidence["cases"][key]["x128_style"]["C_T"] - prior) / abs(prior) for key, prior in evidence["prior_x128_reported"].items() if key.endswith("1e-06")]
    soft_long_diffs = [abs(evidence["cases"][key]["x128_style"]["C_T"] - prior) / abs(prior) for key, prior in evidence["prior_x128_reported"].items() if key.endswith("0.5")]
    default_diffs = [row["relative_difference"] for row in evidence["x128_default_reproduction"].values()]
    lines = [
        "# X168 — independent audit of the X128 stair-step experiment",
        "",
        "## 1. Case and reference qualification",
        "",
        "This audit reruns the X128 production SUBOFF micro-cases at Re=1000, u_in=0.06, L=20/30/40 lattice units, eps=1e-6/0.5, 500 steps, and 200 warm-up steps. These are diagnostic micro-runs, not AFF-1 main-anchor calculations. No experimental drag reference is used; the frozen main-anchor value is therefore not compared and no `<3%` accuracy claim is made.",
        "",
        "## 2. Method",
        "",
        "Every force sample is retained. The X128-style coefficient is independently recomputed from the final logged sample, while a second coefficient uses the mean of the last 50 samples. Stationarity is recomputed from the streamwise domain length with the frozen protocol: at least 2 flow-through warm-up, at least 20% sampling, two-half mean difference at most 2%, trend at most 1%, and at least 8 complete flow-through blocks for CI95. A period-2 diagnostic compares odd/even tail means. Power-law exponents are fitted under hard, soft, and symmetric relative-difference denominators with leave-one-out slopes.",
        "",
        "## 3. Results",
        "",
        "| L | eps | C_T X128-style | C_T dense tail | relative change | FTT total | warm-up FTT | complete FTT blocks | stationary | period-2 amplitude (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for key, case in evidence["cases"].items():
        cfg = case["config"]
        st = case["stationarity"]
        lines.append(
            f"| {cfg['L']:g} | {cfg['eps']:g} | {case['x128_style']['C_T']:.10g} | "
            f"{case['dense_tail']['C_T']:.10g} | {case['dense_tail']['relative_change_from_x128'] * 100:.6g}% | "
            f"{st['total_flow_through']:.6g} | {st['warmup_flow_through']:.6g} | {st['complete_ftt_blocks']} | "
            f"{'未定常' if not st['stationary'] else '定常'} | {case['period2']['relative_amplitude_pct']:.6g} |"
        )
    lines += [
        "",
        f"All {analysis['n_not_stationary']}/6 cases are 未定常. The largest dense-tail relative change from the X128-style value is {analysis['max_dense_tail_relative_change'] * 100:.6g}%. The hard-geometry period-2 amplitude exceeds 100% of the tail mean in {analysis['n_period2_relative_amplitude_gt_100pct']}/3 hard cases.",
        "",
        "| relative-difference denominator | p | R² | L for 2% | leave-one-out p |",
        "|---|---:|---:|---:|---|",
    ]
    for name, fit in analysis["fits"].items():
        loo = ", ".join(f"{value:.6g}" for value in analysis["leave_one_out_p"][name])
        threshold = "null" if fit["L_for_2pct"] is None else f"{fit['L_for_2pct']:.6g}"
        lines.append(f"| {name} | {fit['p']:.8g} | {fit['R2']:.8g} | {threshold} | {loo} |")
    lines += [
        "",
        f"The p range across denominators is {analysis['p_range']:.8g}; signs are {analysis['p_signs']}.",
        "",
        "### Reproduction of the prior X128 table",
        "",
        "| case | prior X128 C_T | X168 final-sample C_T | relative difference |",
        "|---|---:|---:|---:|",
    ]
    for key, prior in evidence["prior_x128_reported"].items():
        current = evidence["cases"][key]["x128_style"]["C_T"]
        lines.append(f"| {key} | {prior:.10g} | {current:.10g} | {abs(current - prior) / abs(prior) * 100:.6g}% |")
    lines += [
        "",
        "The three hard-case values reproduce the prior table within " + f"{max(hard_prior_diffs) * 100:.6g}%" + ", but the three soft-case long-run values differ by " + f"{min(soft_long_diffs) * 100:.6g}–{max(soft_long_diffs) * 100:.6g}%" + ".",
        "",
        "### Preregistered default-setting reproduction",
        "",
        "A predeclared follow-up ran the unchanged X128 helper at its actual defaults (70 steps, 20 warm-up). The prediction that these defaults would reproduce the prior soft-case table was falsified 3/3.",
        "",
        "| case | default C_T | prior X128 C_T | relative difference |",
        "|---|---:|---:|---:|",
    ]
    for key, row in evidence["x128_default_reproduction"].items():
        lines.append(f"| {key} | {row['C_T']:.10g} | {row['prior_x128_reported']:.10g} | {row['relative_difference'] * 100:.6g}% |")
    lines += [
        "",
        "Default-setting differences span " + f"{min(default_diffs) * 100:.6g}–{max(default_diffs) * 100:.6g}%" + "; the prior soft-case table is therefore not reproduced at either the documented 500/200 setting or the tool defaults.",
        "",
        "## 4. Figure",
        "",
        "The published report embeds a two-panel figure: X128-style versus dense-tail C_T, and the hard-case period-2 amplitude. No field cloud is produced because this audit retains force histories only, not population fields.",
        "",
        "## 5. Limitations and failure modes",
        "",
        "The audit uses the same production solver kernel as X128; independence is in the evidence reconstruction and acceptance logic, not in the numerical kernel. The runs are short transients at Re=1000 and cannot establish main-anchor accuracy or a production geometry-error exponent. The prior X128 table is used only as a reproducibility target, not as an experimental reference.",
        "",
        "## 6. Error judgment and disposition",
        "",
        "There is no qualified experimental baseline for these micro-runs, so the `<3%` question is not applicable. The relevant errors are internal: independent C_T recomputation from raw force is exact to the declared 1e-12 relative tolerance, while the X128 final-sample coefficient differs from the dense-tail coefficient by up to the percentage reported above. Request changes to the X128 H5 conclusion: the six runs are 未定常, three hard runs contain a dominant period-2 force mode, the prior soft-case table is not reproduced, and the geometry-error extrapolation is not supported. Status: 待独立复核。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--png", type=Path, default=Path("/tmp/X168_comparison.png"))
    parser.add_argument("--payload", type=Path, default=Path("/tmp/x168_report_payload.json"))
    args = parser.parse_args(argv)
    evidence = audit._strict_load(args.evidence)
    audit.validate_evidence(evidence)
    _figure(evidence, args.png)
    markdown = _markdown(evidence)
    args.markdown.write_text(markdown, encoding="utf-8")
    payload = {
        "title": "DONE — implementation complete, pending independent verification — X168: 6/6 non-stationary, 3 period-2 hard cases",
        "summary": "Independent rerun and raw-force audit of the X128 stair-step experiment; all six micro-runs are non-stationary and the hard cases are dominated by a period-2 force mode.",
        "scenario_key": "suboff",
        "mission_id": 36651,
        "tags": ["SUBOFF", "X168", "stationarity", "period-2", "adversarial-audit"],
        "markdown": markdown,
        "figures": [{"name": "X168_comparison", "caption": "X128-style final-sample C_T versus dense-tail C_T and hard-case period-2 amplitude.", "png_base64": base64.b64encode(args.png.read_bytes()).decode("ascii")}],
    }
    args.payload.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"markdown": str(args.markdown), "png": str(args.png), "payload": str(args.payload), "bytes": len(json.dumps(payload))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
