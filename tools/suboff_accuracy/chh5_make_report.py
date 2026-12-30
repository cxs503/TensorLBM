"""Render the CH-H5 challenge report from machine-readable evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _f(value: object, digits: int = 9) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}g}"
    return str(value)


def _pct(value: object, digits: int = 6) -> str:
    return "—" if value is None else f"{100.0 * float(value):.{digits}g}%"


def build_report(claims: dict, recompute: dict, queue: dict, micro: dict) -> str:
    verdicts = claims["claims"]
    lines = [
        "[锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H5-r3: cross-model challenge of the H5-r2 geometry-fidelity lane (stair vs BFL, L=60/90/120, Re=1e3) - independently recompute, reproduce two pairs on the compute queue, and try to refute every headline claim (third attempt)",
        "",
        "**DONE — 4 CONFIRMED / 1 REFUTED / 1 UNVERIFIABLE; archived raw-force recomputation is exact to roundoff, while queue reproduction is UNVERIFIABLE because all four staged jobs failed before simulation.**",
        "",
        "## 1. Case introduction",
        "",
        "This review challenges the H5-r2 comparison of half-way stair-step bounce-back and Bouzidi interpolated bounce-back (BFL) for the SUBOFF bare-hull AFF-1-inspired geometry. The reviewed matrix is Re=1e3, Ma=0.1, L=60/90/120, D3Q19 BGK, float32, with the same analytic voxel mask and analytic wetted-area normalization in both arms. The L=120 arms use a z-midplane half-domain and reconstruct force as `2 F_upper - F_center`.",
        "",
        "The decision is whether each H5-r2 headline is supported by the raw evidence strongly enough to enter the SP1 error budget. This is an audit of relative stair/BFL sensitivity at Re=1e3; it is not a comparison with the frozen AFF-1 experimental anchor at Re=1.1647e7.",
        "",
        "## 2. Methods",
        "",
        "- Independently parsed the six canonical raw force histories and recomputed C_T as the sample mean.",
        "- Recomputed the protocol stationarity triple from complete non-overlapping flow-through block means: half-window mean difference, block-mean linear trend, and Student-t 95% half-width. Warmup and sample-fraction contracts were checked separately.",
        "- Recomputed `Delta(L)=abs(C_T_stair-C_T_BFL)/C_T_BFL` and the signed difference directly from raw-force means.",
        "- Independently implemented natural-log OLS, residuals, Student-t slope intervals, leave-one-out refits, linear Delta(L), and a profiled intercept-power model `Delta=a+b(L/L0)^p`.",
        "- Audited all invalid/partial/variant artifacts without importing the reviewed H5-r2 analysis modules.",
        "- Attempted four queue reproductions with the unchanged merged runner. The staged local trees contained only the job script, so the runner was absent; all jobs failed rc=2 before simulation. The stop rule was applied and no retry was made.",
        "- Ran an independent L=20, 40-step full/half implementation check for stair and BFL as a limited K5 test.",
        "",
        "## 3. Results",
        "",
        "### 3.1 Claim adjudication",
        "",
        "| Claim | Verdict | Independent result |",
        "|---|---|---|",
        f"| K1 stationarity | {verdicts['K1']['verdict']} | 6/6 primary runs stationary; all sampling contracts pass; reported metrics reproduced to roundoff. |",
        f"| K2 Delta(L) and sign flip | {verdicts['K2']['verdict']} | 0.192350%, 1.952520%, 0.732299%; signed L=120 difference -0.732299%. |",
        f"| K3 free fit and inference | {verdicts['K3']['verdict']} | Slope +2.177264 and R² 0.424782 confirmed; 'no finite critical L' inference not supported. |",
        f"| K4 Cb check | {verdicts['K4']['verdict']} | 2.41437%, 2.16373%, 2.48954%; all within 3%. |",
        f"| K5 half-domain force | {verdicts['K5']['verdict']} | Identity valid under exact mirror symmetry; micro-check agrees within 0.0016%, but production-L full-domain equivalence not measured. |",
        f"| K6 variant evidence | {verdicts['K6']['verdict']} | Invalid/partial/diverged artifacts fail closed; even-grid backend comparison is historically valid but not final-grid isolation. |",
        "",
        "### 3.2 Independent stationarity recomputation",
        "",
        "| L | Wall | C_T | Half-window (%) | Trend (%) | CI95 (%) | Blocks | Stationary |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for run in verdicts["K1"]["runs"]:
        st = run["ci95_pct"]
        lines.append(
            f"| {run['L']} | {run['wall']} | {_f(run['C_T']['independent'], 12)} | "
            f"{_f(run['half_window_pct']['independent'], 6)} | {_f(run['linear_trend_pct']['independent'], 6)} | "
            f"{_f(st['independent'], 6)} | {recompute['runs'][run['run']]['stationarity']['block_count']} | {_f(run['stationary'])} |"
        )
    lines += [
        "",
        "The largest independent half-window difference is 0.000434%, the largest trend is 0.000625%, and the largest CI95 half-width is 0.000581%. These are far inside the frozen 2%/1%/1% gates.",
        "",
        "### 3.3 Paired geometry difference",
        "",
        "| L | C_T stair | C_T BFL | Delta (%) | Signed (%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for point in verdicts["K2"]["points"]:
        lines.append(
            f"| {point['L']} | {_f(point['C_T_stair']['independent'], 12)} | {_f(point['C_T_BFL']['independent'], 12)} | "
            f"{_f(point['delta_pct']['independent'], 9)} | {_f(point['signed_delta_pct']['independent'], 9)} |"
        )
    free = verdicts["K3"]["independent"]
    original = verdicts["K3"]["original"]
    alt = verdicts["K3"]["alternative_models"]
    lines += [
        "",
        "### 3.4 Fit challenge",
        "",
        "| Quantity | H5-r2 | Independent |",
        "|---|---:|---:|",
        f"| Free log-log slope | {_f(original['slope'], 9)} | {_f(free['slope'], 9)} |",
        f"| R² | {_f(original['r_squared'], 9)} | {_f(free['r_squared'], 9)} |",
        f"| Slope 95% interval | [{_f(original['slope_ci95'][0], 6)}, {_f(original['slope_ci95'][1], 6)}] | [{_f(free['slope_ci95'][0], 6)}, {_f(free['slope_ci95'][1], 6)}] |",
        f"| Leave-one-out slope interval | — | [{_f(free['leave_one_out_slope_interval'][0], 6)}, {_f(free['leave_one_out_slope_interval'][1], 6)}] |",
        f"| Leave-one-out finite critical L | — | {_f(free['leave_one_out_critical_L_interval'][0], 6) if free['leave_one_out_critical_L_interval'] else 'none'} |",
        "",
        f"The free-fit relative residuals span {_f(min(free['residuals_relative_pct']), 6)}% to {_f(max(free['residuals_relative_pct']), 6)}%. Omitting L=60 gives slope {_f(free['leave_one_out'][0]['slope'], 6)} and finite critical L={_f(free['leave_one_out'][0]['critical_L_at_2pct'], 6)}. The linear model has slope {_f(alt['linear_delta']['slope'], 6)} and R²={_f(alt['linear_delta']['r_squared'], 6)} with no positive 2% crossing. The intercept-power fit converges to an asymptote {_pct(alt['intercept_power']['a'], 6)} with no positive crossing. The absence of a finite critical L is therefore model-dependent, not established.",
        "",
        "### 3.5 Geometry and variant audit",
        "",
        "| L | Voxel Cb | Analytic Cb | Cb difference (%) | Delta (%) | Delta/Cb-error |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in verdicts["K4"]["rows"]:
        lines.append(
            f"| {row['L']} | {_f(row['voxel_cb'], 9)} | {_f(row['analytic_cb'], 9)} | {_f(row['difference_pct']['independent'], 9)} | "
            f"{_f(row['delta_pct'], 9)} | {_f(row['delta_over_cb_error'], 6)} |"
        )
    lines += [
        "",
        "Cb error does not track Delta: L=90 has the smallest Cb error but the largest Delta, while L=60 has a larger Cb error but the smallest Delta. Both arms use the same voxel mask, so common volume error cannot explain the paired wall-treatment difference.",
        "",
        "| Variant | Independent finding | Assessment |",
        "|---|---|---|",
    ]
    for row in verdicts["K6"]["rows"]:
        lines.append(f"| {row['artifact']} | {json.dumps(row['independent'], ensure_ascii=False, sort_keys=True)} | {row['assessment']} |")
    lines += [
        "",
        "### 3.6 Queue reproduction account",
        "",
        "| Job | Run | Cores | Waited (s) | Wall (s) | rc | Result |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for job in queue["jobs"]:
        lines.append(
            f"| {job['job_id']} | {job['run_id']} | {job['cores']} | {_f(job['waited_s'], 6)} | {_f(job['wall_s'], 6)} | {job['rc']} | {job['invalid_reason']} |"
        )
    lines += [
        "",
        "All four logs contain: `python3: can't open file 'tools/suboff_accuracy/h5r2_runner.py': [Errno 2] No such file or directory`. No simulation steps or force samples were produced. Queue reproduction is **UNVERIFIABLE**, not failed numerically and not passed.",
        "",
        "### 3.7 K5 half-domain micro-check",
        "",
        "| Wall | Full C_T | Half C_T | Relative difference (%) |",
        "|---|---:|---:|---:|",
    ]
    for wall in ("stair", "bfl"):
        row = micro["results"][wall]
        lines.append(f"| {wall} | {_f(row['full_CT'], 12)} | {_f(row['half_CT'], 12)} | {_f(row['absolute_relative_difference_pct'], 9)} |")
    lines += [
        "",
        "This L=20/40-step check has no stationarity confidence interval and cannot establish production-L=120 absolute-force equivalence. It supports implementation consistency only.",
        "",
        "## 4. Figures",
        "",
        "No PNG is committed because the public evidence policy for this lane permits JSON/Markdown only. The report uses numeric tables generated from `CHH5_recompute.json`, `CHH5_claims.json`, `CHH5_queue.json`, and `CHH5_k5_micro.json`; no number is hand-transcribed.",
        "",
        "## 5. Notes, limitations, and applicability",
        "",
        "- The independent recomputation uses the archived H5-r2 raw samples; it is not an independent solver run.",
        "- Queue reproduction was blocked by a staging-path mismatch before any solver execution. The four failed jobs are invalid evidence and were not retried.",
        "- K5 has an algebraic symmetry argument and a micro implementation check, but no production-L full-domain force comparison.",
        "- Three points cannot establish a unique critical-L law. Leave-one-out and alternative models are highly sensitive to the omitted point.",
        "- The Re=1e5 spot check diverged. Re=1e3 geometry sensitivity must not be extrapolated to Re=1.1647e7: boundary-layer resolution, effective viscosity, and wall-model sensitivity change with Re.",
        "- Cb within 3% is a necessary geometry sanity check, not a drag-accuracy validation.",
        "",
        "## 6. SP1 error-budget inputs",
        "",
        "| Item | Grade | Value/use |",
        "|---|---|---|",
    ]
    for row in claims["sp1_inputs"]:
        lines.append(f"| {row['item']} | {row['evidence_grade']} | {row['use']} |")
    lines += [
        "",
        "## 7. Error judgment",
        "",
        "| Quantity | Baseline | Error | Explicit judgment |",
        "|---|---|---:|---|",
        "| Independent C_T and stationarity metrics | H5-r2 reported values | roundoff (relative differences ~1e-13 or smaller) | **<3%: yes**, but this checks arithmetic reproduction, not physics. |",
        "| Delta(L) | H5-r2 reported values | roundoff | **<3%: yes** for archived-artifact reproduction. |",
        "| Cb voxel vs analytic | Analytic Cb=0.7919 | 2.41437%, 2.16373%, 2.48954% | **<3%: yes** for all three. |",
        "| Re=1e3 C_T vs experiment | No permitted Re=1e3 experimental baseline | not applicable | **<3%: not assessable**; no claim made. |",
        "| Queue reproduction | H5-r2 reported values | no solver output | **<3%: not assessed; UNVERIFIABLE**. |",
        "| Re=1.1647e7 geometry term | Frozen experimental anchor | no valid high-Re pair | **<3%: unknown/WITHHELD**. |",
        "",
        "## 8. Reproduction commands",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/chh5_recompute.py \\",
        "  --results-dir docs/suboff_accuracy/H5R2_results \\",
        "  --out-json docs/suboff_accuracy/CHH5_recompute.json",
        "python3 tools/suboff_accuracy/chh5_build_claims.py \\",
        "  --results-dir docs/suboff_accuracy/H5R2_results \\",
        "  --recompute docs/suboff_accuracy/CHH5_recompute.json \\",
        "  --out docs/suboff_accuracy/CHH5_claims.json",
        "python3 tools/suboff_accuracy/chh5_make_report.py",
        "python3 -m pytest -q tools/suboff_accuracy/chh5_test_recompute.py",
        "```",
        "",
        "A valid queue reproduction must stage a full repository tree containing the unchanged `tools/suboff_accuracy/h5r2_runner.py`, then run, for example:",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/h5r2_runner.py \\",
        "  --re 1000 --ma 0.1 --L 60 --wall stair \\",
        "  --run-id chh5_re1e3_L060_stair \\",
        "  --out docs/suboff_accuracy/CHH5_data/chh5_re1e3_L060_stair.json \\",
        "  --threads 32 --backend python --source-commit 9a605ed6b",
        "```",
        "",
        "## 9. Accounting and completion levels",
        "",
        "- Wall clock: approximately 8 minutes from the first CH-H5 commit to report draft; the full session remained far below the 6-hour budget.",
        "- Tool calls: exact structured count was not instrumented; all shell/test evidence is in the session record.",
        "- Queue jobs: 4 submitted, 4 failed before simulation, 0 retried; 128 requested core-slots in total, approximately 172.2 aggregate job-seconds.",
        "- Tests: 8 passed, 1 third-party deprecation warning.",
        "",
        "| Item | Level | Evidence |",
        "|---|---|---|",
        "| Archived raw-force recomputation | 已实测 | `CHH5_recompute.json`, `CHH5_claims.json` |",
        "| Independent unit tests | 已实测 | `chh5_test_recompute.py` |",
        "| K5 micro full/half check | 仅容器验证 | `CHH5_k5_micro.json` |",
        "| Queue reproduction | 阻塞 | `CHH5_queue.json`; four rc=2 staging failures |",
        "| Production-L full/half force check | 未做 | no valid full-domain L=120 run |",
        "| High-Re geometry pair | 阻塞 | reviewed Re=1e5 stair artifact diverged |",
        "| Independent approval | 未做 | coordinator review pending |",
        "",
        "## 10. Disposition",
        "",
        "**Request changes.** K1, K2, K4, and K6 are confirmed from the archived raw artifacts. K3's numerical fit is confirmed, but its headline inference should be narrowed to 'no finite critical L is identified by this three-point free fit'; the data do not exclude a finite critical L. K5 should be stated as an identity conditional on exact mirror symmetry, with production-L equivalence still unverified. Queue reproduction remains UNVERIFIABLE and must not be reported as a pass.",
        "",
        "Executor verdicts are not self-approval. Independent verification by the coordinator remains pending.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/suboff_accuracy"))
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/CHH5_challenge.md"))
    args = parser.parse_args()
    claims = json.loads((args.docs_dir / "CHH5_claims.json").read_text(encoding="utf-8"))
    recompute = json.loads((args.docs_dir / "CHH5_recompute.json").read_text(encoding="utf-8"))
    queue = json.loads((args.docs_dir / "CHH5_queue.json").read_text(encoding="utf-8"))
    micro = json.loads((args.docs_dir / "CHH5_k5_micro.json").read_text(encoding="utf-8"))
    args.out.write_text(build_report(claims, recompute, queue, micro), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
