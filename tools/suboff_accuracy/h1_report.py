#!/usr/bin/env python3
"""Assemble the SUBOFF H1 report and figures from machine-readable evidence."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REFERENCE_CT = 0.003142
REFERENCE_RE = 1.1647e7


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _monotonic_error(runs: Sequence[dict[str, Any]]) -> bool | None:
    ordered = sorted(runs, key=lambda item: item["configuration"]["refinement_depth"])
    if len(ordered) < 2:
        return None
    errors = [item["statistics"]["rel_err_pct"] for item in ordered]
    return all(later <= earlier + 1.0e-12 for earlier, later in zip(errors, errors[1:]))


def build_payload(
    cell_budget: dict[str, Any],
    summaries: Sequence[dict[str, Any]],
    receipts: Sequence[dict[str, Any]],
    ledger_rows: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    receipt_by_run = {item["run_id"]: item for item in receipts}
    valid_summaries = [
        item for item in summaries
        if item.get("statistics") and item.get("configuration") and item.get("cell_budget")
    ]
    runs = []
    for summary in sorted(valid_summaries, key=lambda item: item["configuration"]["refinement_depth"]):
        run_id = summary["run_id"]
        receipt = receipt_by_run.get(run_id, {})
        runs.append(
            {
                "run_id": run_id,
                "receipt": {
                    "job_id": receipt.get("job_id"),
                    "cores": receipt.get("cores"),
                    "waited_s": receipt.get("waited_s"),
                    "wall_s": receipt.get("wall_s", summary["cost"]["wall_s"]),
                    "rc": receipt.get("rc"),
                    "submitted_at": receipt.get("submitted_at"),
                    "started_at": receipt.get("started_at"),
                    "finished_at": receipt.get("finished_at"),
                },
                "configuration": summary["configuration"],
                "cell_budget": summary["cell_budget"],
                "cost": summary["cost"],
                "statistics": summary["statistics"],
            }
        )
    deepest = max(runs, key=lambda item: item["configuration"]["refinement_depth"], default=None)
    monotonic = _monotonic_error(runs)
    cell_claim_falsified = (
        cell_budget["derived_findings"]["L120_eight_total_levels_cells_minimum_margin"] > 10_000_000
    )
    deepest_pass = bool(
        deepest
        and deepest["statistics"]["stationary"]
        and deepest["statistics"]["within_5pct"]
        and monotonic is True
    )
    if deepest_pass:
        verdict = "supported_for_tested_configuration"
    elif deepest and deepest["statistics"]["stationary"]:
        verdict = "falsified_for_tested_configuration"
    elif deepest:
        verdict = "not_demonstrated_deepest_point_not_stationary"
    else:
        verdict = "not_run_gpu_ladder_blocked_by_startup_failure"
    gpu_attempts = [row for row in ledger_rows if row.get("hardware") == "single 40 GB GPU"]
    return {
        "schema": "tensorlbm-suboff-h1-report-v1",
        "generated_at_utc": _utc_now(),
        "reference": cell_budget["reference"],
        "cell_budget": {
            "derived_findings": cell_budget["derived_findings"],
            "cases": cell_budget["cases"],
        },
        "runs": runs,
        "gpu_attempts": gpu_attempts,
        "job_receipts": list(receipts),
        "verdict": {
            "cell_claim_falsified_under_repository_rules": cell_claim_falsified,
            "deepest_point": deepest["run_id"] if deepest else None,
            "deepest_point_pass": deepest_pass,
            "monotonic_error_decrease": monotonic,
            "status": verdict,
            "independent_review": "pending",
        },
        "completion": {
            "cell_budget": {"level": "已实测", "evidence": "H1_cell_budget.json"},
            "gpu_chain": {"level": "已实测" if runs else ("阻塞" if gpu_attempts else "未做"), "evidence": "H1_results.json"},
            "depth_ladder": {"level": "部分实测（3/4 总层；6/8 总层因格数下界不可达）" if runs else "未做（GPU 启动失败）", "evidence": "H1_results.json"},
            "cost_curve": {"level": "已实测" if runs else "未做（无有效物理运行）", "evidence": "H1_results.json"},
            "independent_review": {"level": "未做", "evidence": "pending"},
            "L120_confirmation": {"level": "未做", "evidence": "not attempted after cell-budget falsification"},
        },
        "review": {
            "checks_performed": [
                "Exact planner cell counts with minimum legal margins",
                "Analytic deep extents checked against exact CAD masks through three refinement levels",
                "Two-step CPU wiring smoke",
                "GPU job receipt, return-code, and queue/wall-time audit",
                "Controlled GPU startup, wall-stress, sponge, placement, and scale diagnostics",
                "Frozen stationarity and 5% resistance gates",
            ],
            "checks_not_run": [
                "Independent adversarial review",
                "L=120 confirmation run",
                "Six- and eight-total-level CFD runs",
                "Pressure/friction decomposition as an acceptance quantity",
            ],
            "disposition": "submit_for_independent_review",
        },
        "limitations": [
            "The existing frontend supports three and four total levels (refinement depths 2 and 3); two total levels are planner-only.",
            "Six and eight total levels were not run because even the minimum-margin L=60 five-total-level plan exceeds 1e7 cells.",
            "The L=60 margins are budget-oriented adaptations, not a pre-existing scripted convergence sequence.",
            "The L=60 ladder is a feasibility and convergence probe, not a replacement for an L=120 confirmation run.",
            "Only total resistance is judged; pressure/friction decomposition is not used.",
            "No valid C_T(depth) point was produced: nested frontend probes failed with non-finite populations before the main-Re ladder could start.",
            "The final single-level control stopped before step 1 because its default auxiliary CV margin reached the AMR ghost/interface layer; mechanism localization remains incomplete.",
            "The GPU job budget was exhausted after ten submitted GPU jobs; no additional run was attempted.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    runs = payload["runs"]
    budget = payload["cell_budget"]
    findings = budget["derived_findings"]
    lines = [
        "# SUBOFF H1 — eight-level nested block-AMR claim",
        "",
        "**HONEST-FAIL — the eight-total-level ~1e7-cell claim is falsified under the repository rules; no valid GPU C_T(depth) curve was obtained because nested frontend probes failed during startup.**",
        "",
        "## 1. Case and frozen decision rule",
        "",
        "The object is the SUBOFF bare hull AFF-1, model length 4.356 m. The frozen main anchor is "
        "Re = 1.1647e7 with C_T_exp = 0.003142. The normalization is "
        "`C_T = R_T / (0.5 rho V^2 S_wetted)` with experimental wetted area 5.998 m², "
        "rho = 1000 kg/m³, and nu = 1.139e-6 m²/s. Only total resistance is judged.",
        "",
        "The claim's eight layers are interpreted as eight total hierarchy levels: the root plus "
        "seven 2:1 refinements, giving ratio 128. Refinement depth 8 (nine total levels, ratio 256) "
        "is also tabulated to remove ambiguity. The combined claim is supported only if the "
        "eight-total-level plan fits in about 1e7 allocated cells under the repository rules and the "
        "deepest stationary point is within 5% of C_T_exp with monotonic convergence. Statistical "
        "stationarity requires warmup ≥ 2 flow-through times, "
        "sampling ≥ 20% of all steps, half-window mean difference ≤ 2%, linear trend ≤ 1%, and an "
        "eight-block 95% confidence interval ≤ 1%.",
        "",
        "## 2. Method and preregistration",
        "",
        "The cell account uses the production `plan_suboff_static_amr` and "
        "`plan_nested_suboff_static_amr` planners with ratio 2 and one ghost cell. Minimum legal "
        "margins (2 parent cells, zero wake) give a lower bound; budget-oriented L=60 margins are "
        "4/50, 4/6, and 3/7. These are an adaptation for this probe, not a pre-existing "
        "grid-convergence sequence. Deep nonzero extents are computed from the same float32 CAD axial-profile "
        "and radial-disk predicates as the mask, without materialising enormous 3-D arrays. The first "
        "three levels were checked against exact mask regeneration. PR #3906 is a two-level "
        "D3Q19 block-AMR prototype, not an eight-level SUBOFF validation; the deepest existing "
        "SUBOFF frontend script builds four total levels.",
        "",
        "The planned GPU ladder holds L=60, Re, numerics, wall treatment, and sampling protocol "
        "fixed across refinement depths 2 and 3 (three and four total levels), with 10000 steps, "
        "4000 warmup steps, and 6000 sampled steps. The prediction and run plan were registered "
        "before remote execution. No valid physical ladder point was produced: controlled probes "
        "failed with non-finite populations during startup, including at Re=1e5 and across "
        "L=20/30/40/50/60 at fixed lattice viscosity. Independent review remains pending.",
        "",
        "## 3. Cell account",
        "",
        "### Minimum-margin lower bounds",
        "",
        "| L (cells) | depth | cumulative ratio | level cells | cumulative cells | fine shape (z,y,x) | buffer (fine cells) | delta/dx | one-cell shell cells |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for case_name in (
        "minimum_legal_margin_L60",
        "minimum_legal_margin_L90",
        "minimum_legal_margin_L120",
    ):
        case = budget["cases"][case_name]
        for record in case["records"]:
            lines.append(
                "| {L} | {d} | {r} | {lc} | {tc} | {shape} | {b} | {dd} | {sh} |".format(
                    L=case["hull_length_cells"],
                    d=record["refinement_depth"],
                    r=record["cumulative_refinement_ratio"],
                    lc=_fmt(record["level_allocated_cells"]),
                    tc=_fmt(record["cumulative_allocated_cells"]),
                    shape="×".join(str(value) for value in record["fine_physical_shape_zyx"]),
                    b=record["wall_buffer_finest_cells"],
                    dd=_fmt(record["delta_over_finest_cell"], 5),
                    sh=_fmt(record["one_finest_cell_shell_cells"], 6),
                )
            )
    lines.extend(
        [
            "",
            "The maximum refinement depth below 1e7 cells is "
            f"L=60: {findings['minimum_margin_max_depth_below_1e7']['minimum_legal_margin_L60']}, "
            f"L=90: {findings['minimum_margin_max_depth_below_1e7']['minimum_legal_margin_L90']}, "
            f"L=120: {findings['minimum_margin_max_depth_below_1e7']['minimum_legal_margin_L120']}. "
            f"At L=120, eight total levels need {_fmt(findings['L120_eight_total_levels_cells_minimum_margin'])} cells; "
            f"the ambiguity-check refinement depth 8 needs {_fmt(findings['L120_depth8_cells_minimum_margin'])} cells. "
            f"At L=60, refinement depth 4 already needs {_fmt(findings['L60_depth4_cells_minimum_margin'])} cells. "
            f"A one-finest-cell shell at L=120 eight total levels contains {_fmt(findings['one_cell_shell_at_L120_eight_total_levels'])} "
            "cells before curvature corrections. Explicitly, the CAD wetted area at L=120 is "
            f"{_fmt(budget['cases']['minimum_legal_margin_L120']['records'][0]['wetted_area_lu2'], 6)} lu²; "
            f"at ratio 128 this gives {_fmt(budget['cases']['minimum_legal_margin_L120']['records'][0]['wetted_area_lu2'], 6)} "
            f"× 128² = {_fmt(findings['one_cell_shell_at_L120_eight_total_levels'])} cells for only one cell of thickness. "
            f"The L=120 root alone already contains {_fmt(budget['cases']['minimum_legal_margin_L120']['root_allocated_cells'])} cells.",
            "",
            "### Budget-oriented L=60 ladder",
            "",
            "| depth | level cells | cumulative cells | finest L (cells) | shell thickness/L | delta/dx | estimated peak (GiB, 943 B/cell) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for record in budget["cases"]["production_like_L60"]["records"]:
        lines.append(
            "| {d} | {lc} | {tc} | {L} | {st} | {dd} | {mem} |".format(
                d=record["refinement_depth"],
                lc=_fmt(record["level_allocated_cells"]),
                tc=_fmt(record["cumulative_allocated_cells"]),
                L=_fmt(record["finest_hull_length_cells"], 5),
                st=_fmt(record["shell_thickness_over_L"], 5),
                dd=_fmt(record["delta_over_finest_cell"], 5),
                mem=_fmt(record["estimated_peak_gib_at_943_bytes_per_cell"], 5),
            )
        )
    lines.extend(
        [
            "",
            "## 4. GPU feasibility and C_T versus depth",
            "",
            "| run | refinement depth | total levels | cells | C_T | relative error | within 5% | stationary | half-window diff | trend | CI95 | wall s | s/step | peak GiB |",
            "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in runs:
        stationarity = run["statistics"]["stationarity"]
        lines.append(
            "| {run} | {d} | {levels} | {cells} | {ct} | {err}% | {w5} | {st} | {half}% | {trend}% | {ci}% | {wall} | {sps} | {peak} |".format(
                run=run["run_id"],
                d=run["configuration"]["refinement_depth"],
                levels=run["configuration"]["levels_including_root"],
                cells=_fmt(run["cell_budget"]["cells_total"]),
                ct=_fmt(run["statistics"]["C_T"], 8),
                err=_fmt(run["statistics"]["rel_err_pct"], 5),
                w5=_fmt(run["statistics"]["within_5pct"]),
                st=_fmt(run["statistics"]["stationary"]),
                half=_fmt(stationarity["half_window_mean_difference_pct"], 5),
                trend=_fmt(stationarity["linear_trend_over_window_pct"], 5),
                ci=_fmt(stationarity["ci95_pct"], 5),
                wall=_fmt(run["cost"]["wall_s"], 6),
                sps=_fmt(run["cost"]["s_per_step"], 6),
                peak=_fmt(run["cost"]["measured_peak_allocated_gib"], 6),
            )
        )
    if not runs:
        lines.extend(
            [
                "",
                "No valid C_T(depth) point was produced. The GPU attempts are startup/mechanism "
                "diagnostics only: natural-KBC and cumulant variants, wall-stress and sponge "
                "isolation, production hull placement, and an L=20/30/40/50/60 fixed-viscosity "
                "bracket all failed with non-finite populations before a stationary force window "
                "could be formed. These failures are not C_T measurements and are excluded from "
                "the accuracy verdict.",
            ]
        )
    lines.extend(
        [
            "",
            "C_T uses the experimental wetted area for the frozen comparison. The CAD-area value is "
            "retained in `H1_results.json` as `C_T_cad_area` for traceability.",
            "",
            "## 5. Cost curve",
            "",
            "| run | depth | cells | wall s | s/step | measured peak GiB | estimated peak GiB |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in runs:
        lines.append(
            "| {run} | {d} | {cells} | {wall} | {sps} | {peak} | {est} |".format(
                run=run["run_id"],
                d=run["configuration"]["refinement_depth"],
                cells=_fmt(run["cell_budget"]["cells_total"]),
                wall=_fmt(run["cost"]["wall_s"], 6),
                sps=_fmt(run["cost"]["s_per_step"], 6),
                peak=_fmt(run["cost"]["measured_peak_allocated_gib"], 6),
                est=_fmt(run["cell_budget"]["estimated_peak_gib"], 6),
            )
        )
    if not runs:
        lines.extend(
            [
                "",
                "No physical cost curve is reported because no valid force run completed. Job-level "
                "queue and wall times are retained in the machine-time account below.",
            ]
        )
    verdict = payload["verdict"]
    lines.extend(
        [
            "",
            "## 6. Verdict and mechanism",
            "",
            f"- Cell claim falsified under repository rules: **{_fmt(verdict['cell_claim_falsified_under_repository_rules'])}**.",
            f"- Deepest tested point: **{verdict['deepest_point']}**.",
            f"- Deepest point passes stationary + 5% + monotonic gates: **{_fmt(verdict['deepest_point_pass'])}**.",
            f"- Monotonic error decrease: **{_fmt(verdict['monotonic_error_decrease'])}**.",
            f"- Status: **{verdict['status']}**.",
            "",
            "The cell result is structural rather than statistical: with 2:1 refinement, a block that "
            "continues to cover the hull grows by approximately eight times in volume per added level. "
            "An eight-level ~1e7-cell claim is therefore incompatible with the repository's rectangular "
            "nested-block rule at L=120 unless the finest levels cover only a small local patch or use "
            "a different refinement factor. The GPU ladder tests whether the deepest sub-1e7 point can "
            "also meet the resistance gate; a non-stationary point is not promoted by reference proximity.",
            "",
            "## 7. Reproduction",
            "",
            "The following commands reproduce the intended ladder. On the audited snapshot they stop "
            "at the documented startup failure before producing a valid C_T point.",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py plan \\",
            "  --output docs/suboff_accuracy/H1_cell_budget.json",
            "PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py run \\",
            "  --run-id sah1_l60_d2 --depth 2 --hull-length 60 --device cuda:0 \\",
            "  --steps 10000 --warmup-steps 4000 --statistics-window-steps 6000 \\",
            "  --ramp-steps 3000 --full-output /tmp/sah1_l60_d2_full.json \\",
            "  --summary-output /tmp/sah1_l60_d2_summary.json \\",
            "  --checkpoint /tmp/sah1_l60_d2_checkpoint.pt",
            "PYTHONPATH=src python3 tools/suboff_accuracy/h1_claim.py run \\",
            "  --run-id sah1_l60_d3 --depth 3 --hull-length 60 --device cuda:0 \\",
            "  --steps 10000 --warmup-steps 4000 --statistics-window-steps 6000 \\",
            "  --ramp-steps 3000 --full-output /tmp/sah1_l60_d3_full.json \\",
            "  --summary-output /tmp/sah1_l60_d3_summary.json \\",
            "  --checkpoint /tmp/sah1_l60_d3_checkpoint.pt",
            "```",
            "",
            "## 8. Machine-time account",
            "",
            "| run | job | cores | waited s | wall s | rc |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    if runs:
        for run in runs:
            receipt = run["receipt"]
            lines.append(
                "| {run} | {job} | {cores} | {waited} | {wall} | {rc} |".format(
                    run=run["run_id"],
                    job=receipt.get("job_id") or "—",
                    cores=_fmt(receipt.get("cores")),
                    waited=_fmt(receipt.get("waited_s")),
                    wall=_fmt(receipt.get("wall_s")),
                    rc=_fmt(receipt.get("rc")),
                )
            )
    else:
        for receipt in payload["job_receipts"]:
            lines.append(
                "| {run} | {job} | {cores} | {waited} | {wall} | {rc} |".format(
                    run=receipt.get("run_id"),
                    job=receipt.get("job_id") or "—",
                    cores=_fmt(receipt.get("cores")),
                    waited=_fmt(receipt.get("waited_s")),
                    wall=_fmt(receipt.get("wall_s")),
                    rc=_fmt(receipt.get("rc")),
                )
            )
    lines.extend(
        [
            "",
            "## 9. Limitations and review status",
            "",
            "- The existing frontend supports three and four total levels (refinement depths 2 and 3); two total levels are planner-only.",
            "- Six and eight total levels were not run because even the minimum-margin L=60 five-total-level plan exceeds 1e7 cells.",
            "- The L=60 margins are budget-oriented adaptations, not a pre-existing scripted convergence sequence.",
            "- The L=60 ladder is a feasibility and convergence probe, not a replacement for an L=120 confirmation run.",
            "- Only total resistance is judged; pressure/friction decomposition is not used.",
            "- No valid C_T(depth) point was produced because nested frontend probes failed with non-finite populations during startup.",
            "- The final single-level control stopped before step 1 because its default auxiliary CV margin reached the AMR ghost/interface layer; mechanism localization remains incomplete.",
            "- The GPU budget was exhausted after ten submitted GPU jobs; no additional run was attempted.",
            "- Independent adversarial review: **pending**.",
            "- Checks performed: exact planner counts; deep-extent versus exact-mask checks through three refinement levels; two-step CPU wiring smoke; controlled GPU startup/wall/sponge/placement/scale diagnostics; frozen gate implementation.",
            "- Checks not run: independent review; L=120 confirmation; six- and eight-total-level CFD; pressure/friction decomposition as an acceptance quantity.",
            "- Disposition: **submit for independent review**; the executor does not self-approve.",
            "",
            "### 完成度",
            "",
            "| 项目 | 完成度 | 证据 |",
            "|---|---|---|",
            "| 格数账 | 已实测 | `H1_cell_budget.json` |",
            f"| GPU 链路 | {'已实测' if runs else '阻塞'} | `H1_results.json` |",
            f"| 深度阶梯 | {'部分实测（3/4 总层；6/8 总层因格数下界不可达）' if runs else '未做（GPU 启动失败）'} | `H1_results.json` |",
            f"| 成本曲线 | {'已实测' if runs else '未做（无有效物理运行）'} | `H1_results.json` |",
            "| 独立复核 | 未做 | pending |",
            "| L=120 确认算 | 未做 | cell-budget falsification |",
            "",
        ]
    )
    return "\n".join(lines)


def render_figures(payload: dict[str, Any], output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    runs = payload["runs"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for case_name, label in (
        ("minimum_legal_margin_L60", "L=60 minimum margin"),
        ("minimum_legal_margin_L90", "L=90 minimum margin"),
        ("minimum_legal_margin_L120", "L=120 minimum margin"),
        ("production_like_L60", "L=60 budget-oriented"),
    ):
        case = payload["cell_budget"]["cases"][case_name]
        ax.plot(
            [record["hierarchy_levels_including_root"] for record in case["records"]],
            [record["cumulative_allocated_cells"] for record in case["records"]],
            marker="o",
            label=label,
        )
    ax.set_yscale("log")
    ax.axhline(1.0e7, color="black", linestyle="--", label="1e7 cells")
    ax.set_xlabel("total hierarchy levels")
    ax.set_ylabel("allocated cells")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = output_dir / "h1_cells_vs_depth.png"
    fig.savefig(path, dpi=160, metadata={"Software": "TensorLBM H1 report"})
    plt.close(fig)
    paths.append(path)

    if runs:
        depths = [run["configuration"]["levels_including_root"] for run in runs]
        ct = [run["statistics"]["C_T"] for run in runs]
        ci = [
            run["statistics"]["stationarity"]["ci95_pct"] / 100.0 * abs(value)
            for run, value in zip(runs, ct)
        ]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.errorbar(depths, ct, yerr=ci, marker="o", capsize=4, label="H1 GPU ladder")
        ax.axhline(REFERENCE_CT, color="black", linestyle="--", label="C_T_exp")
        ax.axhspan(0.95 * REFERENCE_CT, 1.05 * REFERENCE_CT, color="grey", alpha=0.15, label="5% band")
        ax.set_xlabel("total hierarchy levels")
        ax.set_ylabel("C_T")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = output_dir / "h1_ct_vs_depth.png"
        fig.savefig(path, dpi=160, metadata={"Software": "TensorLBM H1 report"})
        plt.close(fig)
        paths.append(path)

        fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
        ax1.plot(depths, [run["cost"]["wall_s"] for run in runs], marker="o", label="wall time")
        ax1.set_xlabel("total hierarchy levels")
        ax1.set_ylabel("wall time (s)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(depths, [run["cost"]["s_per_step"] for run in runs], marker="s", color="tab:red", label="s/step")
        ax2.set_ylabel("s/step", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        fig.tight_layout()
        path = output_dir / "h1_cost_vs_depth.png"
        fig.savefig(path, dpi=160, metadata={"Software": "TensorLBM H1 report"})
        plt.close(fig)
        paths.append(path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-budget", type=Path, required=True)
    parser.add_argument("--summary", type=Path, action="append")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summaries = [_read_json(path) for path in args.summary] if args.summary else []
    receipts = _read_json(args.receipts)["receipts"] if args.receipts else []
    ledger_rows = _read_json(args.ledger)["rows"] if args.ledger else []
    payload = build_payload(_read_json(args.cell_budget), summaries, receipts, ledger_rows)
    _write_json(args.output_json, payload)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(payload), encoding="utf-8")
    if args.figures_dir:
        for path in render_figures(payload, args.figures_dir):
            print(path)
    print(json.dumps(payload["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
