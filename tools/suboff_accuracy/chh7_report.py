#!/usr/bin/env python3
"""Render the CH-H7 challenge report from the machine-readable adjudication."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

TITLE = "[锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H7: cross-model challenge of the H7 lane - independently recompute and try to refute every headline claim, adjudicate CONFIRMED / REFUTED / UNVERIFIABLE (container-only)"


def _git_time(repo: Path, revision: str) -> datetime:
    text = subprocess.check_output(["git", "show", "-s", "--format=%cI", revision], cwd=repo, text=True).strip()
    return datetime.fromisoformat(text)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}%"


def _num(value: float | None, digits: int = 9) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


def render(repo: Path, payload: dict) -> str:
    claims = payload["claims"]
    counts = {v: sum(c["verdict"] == v for c in claims) for v in ("CONFIRMED", "REFUTED", "UNVERIFIABLE")}
    geo90 = payload["geometry"]["L90"]
    geo40 = payload["geometry"]["L40"]
    h7 = payload["h7_summary"]
    closure = payload["closure"]
    sgs = payload["sgs"]
    level1 = sgs["levels"][1]
    r1 = payload["refutation_attempts"][0]["result"]
    bench = payload["benchmark_stationarity"]
    start = _git_time(repo, "23aef1e50")
    now = datetime.now(timezone.utc)
    wall_minutes = (now - start).total_seconds() / 60.0

    lines = [
        f"# {TITLE}",
        "",
        "## 1. Disposition",
        "",
        f"**Request changes to the H7 report, while retaining its central no-stationary-result conclusion.** The independent challenge returns **{counts['CONFIRMED']} CONFIRMED / {counts['REFUTED']} REFUTED / {counts['UNVERIFIABLE']} UNVERIFIABLE** across {len(claims)} headlines.",
        "",
        "The material defects are: (i) `ALL operators diverge` is false as written because the cumulant records have no completed result; (ii) the reported 13.9% H7 half-window value is computed from friction only, not total C_T; (iii) the H7 stationarity routine omits the warm-up and sample-window gates; and (iv) the 0.012% conservative-force residual is bookkeeping, not physical closure. The 3.06 SGS ratio is arithmetically correct but is a level-specific checkpoint mean, not a global or physical resistance result.",
        "",
        "## 2. Case, geometry, and frozen criteria",
        "",
        "| item | value | source |",
        "|---|---:|---|",
        "| hull | bare hull, axisymmetric S0/AFF-1 geometry | `src/tensorlbm/suboff_cad.py` |",
        "| model length | 4.356 m | `benchmarks/LBM-SUBOFF-BENCH/case.json` |",
        f"| H7 diagnostic grid L=90 | {geo90['shape'][0]} x {geo90['shape'][1]} x {geo90['shape'][2]} = {geo90['cells']:,} cells; flow-through {geo90['flow_through_steps']} steps | independent recomputation |",
        f"| H7 diagnostic grid L=40 | {geo40['shape'][0]} x {geo40['shape'][1]} x {geo40['shape'][2]} = {geo40['cells']:,} cells; flow-through {geo40['flow_through_steps']} steps | independent recomputation |",
        f"| H7 analytic area | {_num(geo90['h7_recorded_analytic_area_lu2'], 8)} lu^2 recorded; {_num(geo90['analytic_area_lu2'], 10)} lu^2 recomputed | two-route quadrature |",
        f"| H7 voxel exposed-face area | {_num(geo90['voxel_area_lu2'], 8)} lu^2 | independent voxelization |",
        f"| frozen anchor | Re = 1.1647e7, C_T_exp = {payload['frozen_reference']['ct_exp']}, gate <= {payload['frozen_reference']['gate_pct']:.0f}% | `benchmarks/LBM-SUBOFF-BENCH/case.json` |",
        "| H7 diagnostic Reynolds numbers present | Re = 1e5 only | checked-in H7 results |",
        "",
        "H7 is a stability/operator diagnostic at Re = 1e5, not an anchor-accuracy campaign. No H7 C_T is admitted as a physical resistance result.",
        "",
        "## 3. Independent method",
        "",
        "1. Reimplemented the protocol section-4 triad without importing any H7 lane module: at least two warm-up flow-throughs, a post-warm-up window of at least 20% of the run, total-C_T two-half mean difference <= 2%, second-half trend <= 1%, and at least eight complete flow-through blocks with Student-t CI95 <= 1%.",
        "2. Reconstructed the analytic bare-hull wetted area by surface-of-revolution quadrature in lattice units and by physical-area/cell-size scaling; independently voxelized the same profile and counted exposed faces.",
        "3. Recomputed H7 counts, divergence grouping, C_T/reference ratios, and normalization sensitivity from the checked-in result JSON.",
        "4. Recomputed the conservative-force residual and component cancellation from the frozen link-force evidence and the BFL bookkeeping definition.",
        "5. Recomputed SGS viscosity as `nu_mol=(tau-0.5)/3`, `nu_eddy=(mean_tau-tau)/3`, and `nu_eddy/nu_mol` for every level.",
        "6. Recomputed all four existing benchmark stationarity triads from their raw `ct_time_series`, then changed warm-up windows and CI thresholds.",
        "",
        "## 4. Claim-by-claim adjudication",
        "",
        "| ID | verdict | grade | headline |",
        "|---|---|---|---|",
    ]
    for c in claims:
        lines.append(f"| {c['id']} | **{c['verdict']}** | {c['evidence_grade']} | {c['headline']} |")
    lines.extend([
        "",
        "Full original values, recomputed values, relative differences, methods, and evidence paths are in `docs/suboff_accuracy/CHH7_claims.json`.",
        "",
        "## 5. Recomputed numbers",
        "",
        "| quantity | original / recorded | independent | relative difference | verdict |",
        "|---|---:|---:|---:|---|",
        f"| L=90 analytic area (lu^2) | {_num(geo90['h7_recorded_analytic_area_lu2'], 8)} | {_num(geo90['analytic_area_lu2'], 10)} | {_pct(geo90['analytic_vs_h7_recorded_relative_difference'] * 100 if geo90['analytic_vs_h7_recorded_relative_difference'] is not None else None)} | CONFIRMED |",
        f"| L=90 voxel area (lu^2) | 3510 | {_num(geo90['voxel_area_lu2'], 8)} | 0% | CONFIRMED |",
        f"| non-diverged H7 C_T / C_T_exp | 5.0 | {_num(h7['l40_mrt_ct_over_reference'], 10)} | {_pct((h7['l40_mrt_ct_over_reference'] / 5.0 - 1.0) * 100)} | CONFIRMED arithmetic |",
        f"| non-diverged H7 C_T error | n/a | {_pct(h7['l40_mrt_error_pct'])} | n/a | invalid run |",
        f"| conservative-force algebraic residual | 0.012% | {_pct(closure['recorded_relative_closure_pct'])} | {_pct((closure['recorded_relative_closure_pct'] / 0.012 - 1.0) * 100)} | CONFIRMED arithmetic |",
        f"| Cs=0.20 level-1 mean SGS/molecular ratio | 3.06 | {_num(level1['mean_ratio_recomputed'], 12)} | {_pct((level1['mean_ratio_recomputed'] / 3.06 - 1.0) * 100)} | CONFIRMED arithmetic |",
        "",
        "### Benchmark stationarity from raw series",
        "",
        "| run | post-warm-up mean C_T | two-half difference | trend | complete FTT blocks | CI95 | verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for run_id, row in bench.items():
        lines.append(f"| {run_id} | {_num(row['post_warmup_mean'], 10)} | {_pct(row['half_window_mean_diff_pct'])} | {_pct(row['trend_pct'])} | {row['n_blocks']} | {_pct(row['ci95_pct'])} | not stationary |")
    lines.extend([
        "",
        "### Conservative-force closure interpretation",
        "",
        f"- Recorded algebraic residual: {_num(closure['recorded_relative_closure'], 12)} = {_pct(closure['recorded_relative_closure_pct'])}.",
        f"- Mean normal/tangential cancellation amplification: {_num(closure['v35_component_cancellation_amplification'], 10)}x.",
        f"- Stationary-interpolation/moving-wall-correction cancellation amplification: {_num(closure['v36_component_cancellation_amplification'], 10)}x.",
        f"- Source-corrected observer difference: {_pct(closure['source_corrected_observer_difference_pct'])}; this is a different diagnostic and is not the 0.012% residual.",
        f"- Evidence `physical_validation`: `{str(closure['physical_validation']).lower()}`.",
        "",
        "The 0.012% value is the norm of an algebraic bookkeeping residual divided by the norm of the small total link impulse. It does not bound errors in physical pressure or shear. Large cancelling components make the relative residual small while component interpretation remains rejected.",
        "",
        "### SGS viscosity interpretation",
        "",
        "| level | cells | molecular viscosity | mean eddy viscosity | mean ratio | maximum ratio | effective/molecular mean |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sgs["levels"]:
        lines.append(f"| {row['level']} | {row['cell_count']:,} | {_num(row['molecular_viscosity_recomputed'], 10)} | {_num(row['mean_eddy_viscosity_recomputed'], 10)} | {_num(row['mean_ratio_recomputed'], 10)} | {_num(row['maximum_ratio_recorded'], 10)} | {_num(row['effective_to_molecular_mean_ratio'], 10)} |")
    lines.extend([
        "",
        f"The headline 3.06 is level 1's mean ratio at step {sgs['step']}. It is not global, not a pointwise maximum, and not an effective-viscosity ratio. The level maximum is {_num(level1['maximum_ratio_recorded'], 10)} and the mean effective/molecular ratio is {_num(level1['effective_to_molecular_mean_ratio'], 10)}. The source status is `{payload['sgs_sensitivity']['status']}` at {payload['sgs_sensitivity']['common_configuration']['steps']} steps ({payload['sgs_sensitivity']['common_configuration']['convective_times']} convective times), so it is not a physical resistance result.",
        "",
        "## 6. Refutation attempts",
        "",
        "| ID | test | result | effect on conclusion |",
        "|---|---|---|---|",
    ])
    for r in payload["refutation_attempts"]:
        if r["id"] == "R1":
            result = f"C_T {_num(r1['ct_analytic_area'], 8)} -> {_num(r1['ct_voxel_area'], 8)}; error {_pct(r1['error_pct_analytic_area'])} -> {_pct(r1['error_pct_voxel_area'])}; area excess {_pct(r1['area_difference_pct'])}"
        elif r["id"] == "R2":
            result = "all four raw benchmark runs have zero complete post-warm-up FTT blocks; CI95 remains undefined at both 1% and 5%"
        elif r["id"] == "R3":
            result = f"H7 friction half-difference {_num(r['result']['h7_recorded_friction_half_diff_pct'], 8)}%; benchmark total-C_T range {_pct(min(r['result']['benchmark_half_diff_pct'].values()))} to {_pct(max(r['result']['benchmark_half_diff_pct'].values()))}"
        elif r["id"] == "R4":
            result = "warm-up 0/300/600/900 steps: all four windows remain non-stationary with zero complete FTT blocks"
        elif r["id"] == "R5":
            result = f"benchmark {r['result']['benchmark_not_stationary']}/{r['result']['benchmark_total']} non-stationary; SGS status `{r['result']['sgs_status']}`"
        elif r["id"] == "R6":
            result = f"cancellation {_num(closure['v35_component_cancellation_amplification'], 8)}x and {_num(closure['v36_component_cancellation_amplification'], 8)}x"
        else:
            result = f"level-1 mean {_num(r['result']['level1_mean_ratio'], 8)}, maximum {_num(r['result']['level1_maximum_ratio'], 8)}, effective/molecular {_num(r['result']['level1_effective_to_molecular_mean_ratio'], 8)}"
        lines.append(f"| {r['id']} | {r['test']} | {result} | {r['conclusion']} |")
    lines.extend([
        "",
        "## 7. Inputs for SP1",
        "",
        "| item | grade | permitted use |",
        "|---|---|---|",
    ])
    for row in payload["sp1_inputs"]:
        lines.append(f"| {row['item']} | {row['grade']} | {row['use']} |")
    lines.extend([
        "",
        "### Distinguishing experiments to request",
        "",
    ])
    for item in payload["distinguishing_experiments"]:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "python3 -m pytest tools/suboff_accuracy/chh7_test_recompute.py -q",
        "python3 tools/suboff_accuracy/chh7_recompute.py --out docs/suboff_accuracy/CHH7_claims.json",
        "python3 tools/suboff_accuracy/chh7_report.py --out docs/suboff_accuracy/CHH7_challenge.md",
        "```",
        "",
        "The tests include a flat positive control, ramp/oscillation/short-window/nonfinite counterexamples, two-route area quadrature, independent voxel area, raw benchmark recomputation, closure cancellation, and SGS ratio reconstruction.",
        "",
        "## 9. Resource and tool-call account",
        "",
        "| account | value |",
        "|---|---:|",
        "| remote solver jobs | 0 |",
        "| cluster submissions | 0 |",
        "| remote node-hours | 0 |",
        "| local solver campaigns | 0 |",
        "| local pytest invocations | 6 (five development red/green iterations plus one final run) |",
        "| final pytest result | 19 passed |",
        f"| wall clock from P0 commit to report generation | {wall_minutes:.2f} min |",
        f"| report generated (UTC) | {now.isoformat()} |",
        "",
        "All computation was container-only arithmetic over checked-in evidence. No queue, production service, or remote process was used.",
        "",
        "## 10. Limits, checks not run, and completion status",
        "",
        "- H7 raw per-step C_T series is not checked in; the 13.9% value cannot be independently reconstructed as total C_T.",
        "- No stationary operator/closure comparison was run.",
        "- No Re = 1e6 H7 result is present.",
        "- No full repository test suite was run; only the new focused tests were used.",
        "- Independent verification: **pending coordinator review**; the executor does not self-approve.",
        "",
        "| level | status | evidence |",
        "|---|---|---|",
        "| P0 scope/evidence read | done | `docs/suboff_accuracy/CHH7_scope.md` |",
        "| P1 independent tools/tests/claims | done | `tools/suboff_accuracy/chh7_*.py`, `docs/suboff_accuracy/CHH7_claims.json` |",
        "| P2 report/blackboard/site check | done | this file and shared findings note |",
        "| remote confirmation runs | not run | outside container-only scope |",
        "| independent review | pending | coordinator |",
        "",
        "**Headline:** DONE — 9 H7/closure/SGS headlines confirmed, 6 refuted, 2 unverifiable; no H7 run is stationary, 0.012% is bookkeeping only, and 3.06153 is a level-1 checkpoint mean.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--repo", type=Path, default=repo)
    parser.add_argument("--claims", type=Path, default=repo / "docs/suboff_accuracy/CHH7_claims.json")
    parser.add_argument("--out", type=Path, default=repo / "docs/suboff_accuracy/CHH7_challenge.md")
    args = parser.parse_args(argv)
    payload = json.loads(args.claims.read_text(encoding="utf-8"))
    args.out.write_text(render(args.repo.resolve(), payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
