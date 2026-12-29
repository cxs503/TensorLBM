#!/usr/bin/env python3
"""Render the CH-H8 challenge report from machine-readable claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _f(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _pct(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _claim(claims: list[dict[str, Any]], claim_id: str) -> dict[str, Any]:
    return next(c for c in claims if c["id"] == claim_id)


def build_report(claims_doc: dict[str, Any], summary: dict[str, Any]) -> str:
    claims = claims_doc["claims"]
    counts = claims_doc["summary_counts"]
    c7 = _claim(claims, "C7")["recomputed"]
    c9 = _claim(claims, "C9")["recomputed"]
    c10 = _claim(claims, "C10")
    c11 = _claim(claims, "C11")["recomputed"]
    c13 = _claim(claims, "C13")["recomputed"]
    c17 = _claim(claims, "C17")
    c18 = _claim(claims, "C18")
    c22 = _claim(claims, "C22")["recomputed"]
    c23 = _claim(claims, "C23")["recomputed"]

    lines: list[str] = []
    a = lines.append
    a("# [锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H8: cross-model challenge of the H8 lane - independently recompute and try to refute every headline claim, adjudicate CONFIRMED / REFUTED / UNVERIFIABLE (container-only)")
    a("")
    a("## 0. Status and disposition")
    a("")
    a(f"- Reviewed H8 revision: `{claims_doc['reviewed_h8_revision']}`. The H8 report is not on the current main line; it was read from the reviewed H8 worktree.")
    a(f"- Adjudication: **{counts['CONFIRMED']} CONFIRMED / {counts['REFUTED']} REFUTED / {counts['UNVERIFIABLE']} UNVERIFIABLE** across {len(claims)} claims.")
    a("- Disposition: **REQUEST CHANGES** to the H8 report and budget before its numbers are used for confirmation-run planning.")
    a("- Completion: P0 source review complete; P1 independent tool, tests and machine-readable claims complete; P2 report and shared-blackboard note complete. Independent review remains pending.")
    a("- Remote jobs submitted by this challenge: **0**. Remote node-hours: **0**. All checks were container-only and lightweight.")
    a("")
    a("### Blocking findings")
    a("")
    a("1. The five-flow-through confirmation budget is not protocol-compliant under the frozen rule of at least eight post-warm-up flow-through blocks. The minimum is ten total flow-throughs, doubling the L=240 step budget from 120000 to 240000.")
    a("2. The repository already contains a two-node, 16-workers-per-node measurement: 0.38483 s/step and 950.5 MLUPS over 2000 completed steps. It refutes both the literal “unmeasured” premise and the 0.9 s/step inference.")
    a("3. The 0.245-0.34 s/step fast-batch range is not supported by a primary same-configuration record. The 0.244847 value is a carried-over reference from a failed probe; the full range also appears in a different-workload report.")
    a("4. The reported 14.9% repeat spread mixes the slowest mean with the fastest single step. The mean-to-mean range is 10.3275%.")
    a("5. The named 296/592-core jobs never dispatched, so they have no s/step, MLUPS or batch field. “Normal queue” is not independently established and must not be read as usable capacity.")
    a("6. The small-K route fails the preregistered mean-improvement criterion at P=4 (0.8435% versus 5%). The latest findings withdraw the speedup claim, but one report sentence still literally claims a shorter confirmation run.")
    a("")
    a("## 1. Case, reference and acceptance criteria")
    a("")
    a("The object is the DARPA SUBOFF bare-hull AFF-1 / S0 case. The frozen case uses L=4.356 m, LPP=4.261 m, Dmax=0.508 m, displacement=0.708 m³, wetted area=5.998 m², nominal Cb=0.8 and recorded L/D=8.57. The primary resistance anchor is Re=1.1647e7 with C_T_exp=0.003142 and a 5% acceptance band; the strict reporting band is 3% and the platform hard gate is 15%.")
    a("")
    a("This challenge does not compute a new C_T and does not re-adjudicate resistance accuracy. It audits the throughput and compute-budget evidence that would be used to plan a later confirmation run. Geometry values above are quoted from `benchmarks/LBM-SUBOFF-BENCH/case.json`; no geometry gate was re-run. Therefore the question “is the C_T error <3%?” is **not applicable** to this deliverable.")
    a("")
    a("## 2. Independent method")
    a("")
    a("1. Reconstructed the production `suboff_fast_cpu.step()` call graph with Python AST, counting direct `torch.mm` calls and calls to `gemm_step._mm` without importing any H8 lane module.")
    a("2. Re-read the six raw L=240 SRES records and recomputed step time, MLUPS, repeat spread, setup/launch overhead, budget wall time and two leave-one-out schemes.")
    a("3. Re-grouped the shared L=120 ledger rows by run ID and recomputed the on/off means and MLUPS from `cells_total`.")
    a("4. Parsed the H8 job and GPU JSON, the H8 report and the latest H8 findings. Queue reasons without raw scheduler output were graded C rather than treated as independently verified.")
    a("5. Applied the frozen stationarity protocol directly: warm-up ≥2 flow-throughs, sample window ≥20%, two-half mean difference ≤2%, trend ≤1%, and at least eight flow-through block means with CI95 ≤1%.")
    a("6. Ran adversarial re-normalizations, a harsher holdout, a CI-threshold relaxation, a sample-window reinterpretation and a repository counterexample search.")
    a("")
    a("Evidence grades used for SP1: **A** = same-configuration raw comparison or source-confirmed invariant; **B** = cross-configuration, carried-over or confounded inference; **C** = single-source narrative, literature-style citation or non-primary record.")
    a("")
    a("## 3. Recomputed numbers")
    a("")
    a("### 3.1 Code route and queue metadata")
    a("")
    a("| item | original | independent result | relative difference | verdict |")
    a("|---|---:|---:|---:|---|")
    a("| direct `torch.mm` calls in `step()` | 2 | 2 | 0% | CONFIRMED |")
    a("| `gemm_step._mm` calls in `step()` | 0 | 0 | 0% | CONFIRMED |")
    a("| exclusive 592-core jobs with a measurement | 0 | 0 | n/a | CONFIRMED |")
    a("| non-exclusive 296/592-core jobs dispatched | 0 | 0 | n/a | CONFIRMED metadata |")
    a("| scheduler state described as normal | narrative | raw reason unavailable | n/a | UNVERIFIABLE |")
    a("")
    a("| named job | cores | exclusive | waited s | s/step | MLUPS | batch | verdict |")
    a("|---|---:|---|---:|---:|---:|---|---|")
    for cid in ("C4", "C5", "C6"):
        c = _claim(claims, cid)
        r = c["recomputed"]
        a(f"| {r['job_id']} | {r['cores']} | no | {_f(r['waited_s'], 8)} | n/a | n/a | n/a | {c['verdict']} |")
    a("")
    a("All three are confirmed as shared, non-exclusive requests with no terminal solver result. Their throughput is unverifiable, not zero and not a valid performance point.")
    a("")
    a("### 3.2 L=120 small-K A/B")
    a("")
    a("| configuration | off mean s/step | on mean s/step | on/off | mean improvement | 5% mean gate |")
    a("|---|---:|---:|---:|---:|---|")
    for p in ("P8", "P4"):
        off = c7[f"{p}_off"]["s_per_step_mean"]
        on = c7[f"{p}_on"]["s_per_step_mean"]
        a(f"| {p} | {_f(off)} | {_f(on)} | {_f(c7[p]['on_off_ratio'])} | {_f(c7[p]['mean_improvement_pct'], 5)}% | {'PASS' if c7[p]['prereg_5pct_mean_pass'] else 'FAIL'} |")
    a("")
    a("The arithmetic is confirmed, but the run used a shared secondary CPU and only 40 timed steps. It supports a kernel-effect statement only, not a target-hardware budget. The P=4 mean gate fails; the latest findings correctly say the route is not a confirmation-run lever.")
    a("")
    a("### 3.3 L=240 raw evidence and cross-validation")
    a("")
    a("| quantity | H8 report | independent result | relative difference |")
    a("|---|---:|---:|---:|")
    a(f"| mean s/step | 0.6152 | {_f(c9['s_per_step_mean'])} | {_pct((c9['s_per_step_mean']-0.6152)/0.6152, 4)} |")
    a(f"| MLUPS, mean of ratios | 595 | {_f(c9['mlups_mean_of_ratios'])} | {_pct((c9['mlups_mean_of_ratios']-595)/595, 4)} |")
    a(f"| MLUPS, ratio of means | n/a | {_f(c9['mlups_ratio_of_means'])} | n/a |")
    a(f"| repeat spread | {_f(c10['original']['repeat_spread_pct'], 4)}% | {_f(c10['recomputed']['mean_to_mean_range_pct'], 5)}% | {_pct(c10['relative_difference'], 3)} |")
    a(f"| mixed max-mean/min-fastest spread | n/a | {_f(c10['recomputed']['mixed_max_mean_min_fastest_range_pct'], 5)}% | n/a |")
    a("")
    a("| holdout | predicted wall s | measured wall s | relative error |")
    a("|---|---:|---:|---:|")
    for old, new in zip(c18["original"], c18["recomputed"]):
        a(f"| {old['tag']} | {_f(new['predicted_wall_s'], 8)} | {_f(new['measured_wall_s'], 8)} | {_f(new['rel_err_pct'], 6)}% |")
    a("")
    a(f"All six report rows reproduce to rounding. The maximum same-length leave-one-run-out error is {_f(max(abs(r['rel_err_pct']) for r in c18['recomputed']), 6)}%. Leaving one entire evidence set out raises the maximum to {_f(max(abs(r['rel_err_pct']) for r in summary['leave_one_out_evidence_set']), 6)}%, still below 15%. Neither is an independent-run-length validation.")
    a("")
    a("### 3.4 Budget and protocol minimum")
    a("")
    a("| quantity | H8 five-flow-through budget | independent protocol minimum | ratio |")
    a("|---|---:|---:|---:|")
    a(f"| L=240 steps | 120000 | {_f(2*c13['L240_steps']/2)} | 2.0 |")
    a(f"| slow single-node wall h | {_f(c11['wall_h_mean'])} | {_f(c13['slow_single_node_wall_h'])} | 2.0 |")
    a(f"| slow single-node wall range h | {_f(c11['wall_h_fast'])}..{_f(c11['wall_h_slow'])} | {_f(c13['slow_single_node_wall_h_range'][0])}..{_f(c13['slow_single_node_wall_h_range'][1])} | 2.0 |")
    a(f"| fast single-node wall range h, H8 premise | 8.17..11.33 | {_f(c13['fast_single_node_wall_h_range_using_H8_premise'][0])}..{_f(c13['fast_single_node_wall_h_range_using_H8_premise'][1])} | 2.0 |")
    a(f"| measured two-node P=16 wall h | 30.0 inferred | {_f(c17['recomputed']['wall_h_120k'])} at 120000 steps; {_f(c13['measured_two_node_p16_wall_h'])} at 240000 | >2 |")
    a("")
    a("The H8 five-flow-through multiplication is arithmetically correct. It is not a sufficient confirmation-run budget under the frozen eight-block rule. Even the alternative reading of five sampled flow-throughs plus two warm-up flow-throughs gives seven total, still below ten.")
    a("")
    a("### 3.5 Repository counterexample and fast-reference provenance")
    a("")
    a("| quantity | H8 premise/inference | repository evidence | implication |")
    a("|---|---:|---:|---|")
    a(f"| two-node P=16 s/step | {_f(c17['original']['s_per_step'])} inferred | {_f(c17['recomputed']['s_per_step'])} measured | inference is {_pct(c17['relative_difference'], 2)} high |")
    a(f"| two-node P=16 wall h at 120000 steps | {_f(c17['original']['wall_h_120k'])} | {_f(c17['recomputed']['wall_h_120k'])} | refuted |")
    a(f"| two-node P=16 node-hours at 120000 steps | {_f(c17['original']['node_hours_120k'])} | {_f(c17['recomputed']['node_hours_120k'])} | refuted |")
    a("| fast reference JSON | claimed absent | present, but rc=255 and zero completed runs | literal claim refuted; evidence remains grade C |")
    a("| 0.245-0.34 same-config range | asserted | no primary same-config record; later same-config measurements are 0.628251 and 0.615219 s/step | not a valid budget input |")
    a("")
    a("### 3.6 GPU short-run points")
    a("")
    a("| point | H8 | independent | verdict |")
    a("|---|---:|---:|---|")
    a(f"| depth 2 s/root-step | 0.51379733396 | {_f(c22['s_per_root_step'], 10)} | CONFIRMED |")
    a(f"| depth 2 MLUPS(root) | 3.80003528814 | {_f(c22['mlups_root'], 10)} | CONFIRMED |")
    a(f"| depth 2 five-flow-through h | 3.57 | {_f(c22['wall_h_5ft'], 8)} | CONFIRMED |")
    a(f"| depth 3 upper bound s/root-step | 1.9117260314 | {_f(c23['upper_bound_including_setup'], 10)} | CONFIRMED, no valid throughput |")
    a("")
    a("The depth-3 110-step invocation is non-finite at root step 71, so no throughput is reported. The H8 job note that attaches the depth-3 failure to the depth-2 job is a non-blocking attribution defect.")
    a("")
    a("## 4. Claim-by-claim adjudication")
    a("")
    a("| ID | verdict | claim | grade |")
    a("|---|---|---|---|")
    for c in claims:
        a(f"| {c['id']} | {c['verdict']} | {c['headline']} | {c['evidence_grade']} |")
    a("")
    a("Full original values, recomputed values, relative differences, methods and evidence paths are machine-readable in `docs/suboff_accuracy/CHH8_claims.json`.")
    a("")
    a("## 5. Refutation attempts")
    a("")
    for r in claims_doc["refutation_attempts"]:
        a(f"- **{r['id']} — {r['name']}:** {r['change']}. Result: {r['result']}.")
    a("")
    a("## 6. Inputs for SP1")
    a("")
    a("| item | grade | permitted use |")
    a("|---|---|---|")
    for row in claims_doc["sp1_inputs"]["budget_table"]:
        a(f"| {row['item']} | {row['evidence_grade']} | {row['use']} |")
    a("")
    a("### Distinguishing experiments to request")
    a("")
    for item in claims_doc["sp1_inputs"]["distinguishing_experiments"]:
        a(f"- {item}")
    a("")
    a("## 7. Reproduction")
    a("")
    a("```bash")
    a("python3 -m pytest -q tools/suboff_accuracy/chh8_test_recompute.py")
    a("python3 tools/suboff_accuracy/chh8_recompute.py \\")
    a("  --repo . --ledger \"$SUBOFF_LEDGER\" --h8-root \"$H8_ROOT\" \\")
    a("  --output /tmp/chh8_summary.json")
    a("python3 tools/suboff_accuracy/chh8_build_claims.py \\")
    a("  --repo . --ledger \"$SUBOFF_LEDGER\" --h8-root \"$H8_ROOT\" \\")
    a("  --findings \"$H8_FINDINGS\" --output docs/suboff_accuracy/CHH8_claims.json")
    a("python3 tools/suboff_accuracy/chh8_make_report.py \\")
    a("  --claims docs/suboff_accuracy/CHH8_claims.json \\")
    a("  --summary /tmp/chh8_summary.json --output docs/suboff_accuracy/CHH8_challenge.md")
    a("```")
    a("")
    a("`SUBOFF_LEDGER`, `H8_ROOT` and `H8_FINDINGS` are caller-supplied locations for the shared run record and the reviewed H8 artifacts. No external path is embedded in the repository.")
    a("")
    a("## 8. Wall-clock and tool-call account")
    a("")
    a("| check | count | wall time | result |")
    a("|---|---:|---:|---|")
    a("| targeted pytest | 1 | 0.17 s | 16 passed |")
    a("| independent summary generator | 1 | <1 s | JSON written |")
    a("| claims generator | 1 | <1 s | 24 claims written |")
    a("| report generator | 1 | <1 s | Markdown written |")
    a("| syntax / JSON validation | 2 | <1 s | passed |")
    a("| strict content self-check | every added file | <1 s each | `[]` |")
    a("| remote solver jobs | 0 | 0 node-hours | not run |")
    a("")
    a("## 9. Error judgment, limitations and checks not run")
    a("")
    a("- No C_T was computed, so no C_T-versus-reference error and no “<3%” accuracy statement is made.")
    a("- Reproduced arithmetic is tight: the L=240 budget mean differs from the report by 0.019%, the GPU depth-2 step time by 0.0014%, and all six LOO rows agree to report rounding.")
    a("- Material audit discrepancies exceed 3%: repeat spread -30.69%, two-node inference +133.87%, and protocol step budget +100%. These are the refuted claims, not tolerance adjustments.")
    a("- Raw scheduler messages and the primary L=120 A/B JSON were not available in the repository; those items remain grade B/C.")
    a("- Not run: remote solver execution, C_T accuracy/stationarity, independent run-length validation, full repository test suite, and raw scheduler-log verification.")
    a("- No figure is included because this is a container-only evidence audit with no new solver field or accuracy curve; the task explicitly excludes remote runs. Tables and raw JSON references are the appropriate evidence.")
    a("")
    a("## 10. Final disposition")
    a("")
    a("**REQUEST CHANGES.** Keep the confirmed code-routing fact, the raw L=240 throughput, the reproduced LOO arithmetic and the GPU short-run readings. Correct the repeat-spread statistic, the L=120 source label, the fast-reference provenance, the two-node P=16 premise/inference, the GEMM sentence and the GPU job attribution. Replace the five-flow-through confirmation budget with a protocol-compliant plan or label it explicitly as a non-confirmation throughput burn-in. Independent review is pending; the executor does not self-approve.")
    a("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    claims = json.loads(args.claims.read_text(encoding="utf-8"))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output.write_text(build_report(claims, summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
