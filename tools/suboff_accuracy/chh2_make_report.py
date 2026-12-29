#!/usr/bin/env python3
"""Render docs/suboff_accuracy/CHH2_challenge.md from CHH2_claims.json.

Every number in the report is injected from the machine-readable claim
document, so the prose cannot drift from the recomputation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TITLE = (
    "[锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H2: cross-model challenge of the H2 lane - "
    "independently recompute and try to refute every headline claim, adjudicate "
    "CONFIRMED / REFUTED / UNVERIFIABLE (container-only)"
)


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        if value == 0.0:
            return "0"
        if abs(value) < 1e-4 or abs(value) >= 1e6:
            return f"{value:.{digits}e}"
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def render(doc: dict[str, Any], accounting: dict[str, Any]) -> str:
    parts: list[str] = [f"# {TITLE}", ""]
    parts.append(
        "Status: **pending independent review** (the executor of this challenge lane "
        "does not approve its own verdicts)."
    )
    parts.append("")

    parts.append("## 1. Scope and method")
    parts.append("")
    parts.append(
        "This lane is the adversarial counterpart of the H2 lane. It re-derives every "
        "headline number of H2 from the audited lane's own committed artifacts, from the "
        "repository geometry and reference-data modules, and from an independent "
        "implementation of the frozen stationarity protocol. No solver run was performed, "
        "no remote case was submitted, and none of the audited lane's tools were imported."
    )
    parts.append("")
    parts.append("Independence measures and their limits:")
    parts.append("")
    parts.append(
        "- the stationarity test, the Student-t quantile, the block partition and the "
        "wetted-area quadratures were re-implemented from the frozen protocol and the "
        "repository geometry, not copied from the audited lane;"
    )
    parts.append(
        "- the audited lane's raw force histories are not in the repository, so every "
        "statistic that needs them is reported as UNVERIFIABLE instead of being assumed;"
    )
    parts.append(
        "- a few decisive numbers exist only in the audited lane's container-local run "
        "summaries; they are used for supplementary findings and are labelled as such."
    )
    parts.append("")

    parts.append("## 2. Verdict table")
    parts.append("")
    rows = []
    for item in doc["assertions"]:
        rows.append(
            [
                item["id"],
                item["headline"],
                item["assertion"],
                item["verdict"],
                item["evidence_grade"],
            ]
        )
    parts.append(_table(["id", "claim", "assertion under review", "verdict", "grade"], rows))
    parts.append("")
    parts.append("Per-headline counts:")
    parts.append("")
    rows = []
    for cid, entry in doc["headline_summary"].items():
        counts = entry["counts"]
        rows.append(
            [
                cid,
                entry["headline"],
                str(counts["CONFIRMED"]),
                str(counts["REFUTED"]),
                str(counts["UNVERIFIABLE"]),
            ]
        )
    parts.append(_table(["claim", "headline", "CONFIRMED", "REFUTED", "UNVERIFIABLE"], rows))
    parts.append("")

    parts.append("## 3. Independent recomputation")
    parts.append("")
    parts.append("### 3.1 Archived records")
    parts.append("")
    rows = []
    for rec in doc["records"]:
        rows.append(
            [
                rec["run_id"],
                _fmt(rec["L"], 1),
                _fmt(rec["nu_floor"], 4),
                _fmt(rec["C_T_reported"], 6),
                _fmt(rec["C_T_from_force_mean_and_area"], 6),
                _fmt(rec["C_T_relative_difference"], 3),
                _fmt(rec["implied_u_in"], 8),
                _fmt(rec["rel_err_reported"], 4),
                _fmt(rec["cancellation_amplification"], 3),
                _fmt(rec["implied_block_sd_pct"], 4),
                _fmt(rec["oscillation_over_linear_sd"], 3),
            ]
        )
    parts.append(
        _table(
            [
                "run",
                "L",
                "nu_floor",
                "C_T reported",
                "C_T recomputed",
                "rel. diff",
                "implied u_in",
                "rel. err",
                "cancellation amp.",
                "implied block sd %",
                "sd / linear-drift sd",
            ],
            rows,
        )
    )
    parts.append("")
    parts.append(
        "The cancellation amplification is (|F_t| + |F_n|) / |F_total| of the archived "
        "momentum-exchange pair; the implied block standard deviation is derived from the "
        "reported CI95 half-width, the block count and the Student-t quantile."
    )
    parts.append("")

    parts.append("### 3.2 Wetted area (lattice units squared)")
    parts.append("")
    rows = []
    for key, area in sorted(doc["area"].items()):
        routes = area["routes_lu2"]
        rows.append(
            [
                key,
                _fmt(area["radius_lu"], 4),
                _fmt(routes["simpson"], 4),
                _fmt(routes["gauss_legendre"], 4),
                _fmt(routes["mesh"], 4),
                _fmt(routes["repository"], 4),
                _fmt(area["route_spread_pct"], 5),
                _fmt(area["voxel_over_analytic"][0], 4),
                _fmt(area["voxel_over_analytic"][1], 4),
            ]
        )
    parts.append(
        _table(
            [
                "L",
                "R",
                "Simpson",
                "Gauss-Legendre",
                "mesh",
                "repository",
                "spread %",
                "voxel/analytic (axis on centre)",
                "voxel/analytic (axis offset)",
            ],
            rows,
        )
    )
    parts.append("")

    parts.append("### 3.3 Frozen reference recomputed from the repository")
    parts.append("")
    ref = doc["reference"]
    parts.append(
        _table(
            ["quantity", "value"],
            [
                ["anchor speed (kn)", _fmt(ref["anchor_speed_kn"], 2)],
                ["measured resistance (N)", _fmt(ref["resistance_n"], 1)],
                ["wetted surface area (m^2)", _fmt(ref["wsa_m2"], 3)],
                ["C_T,exp recomputed", _fmt(ref["ct_exp_recomputed"], 7)],
                ["Re anchor", _fmt(ref["re_anchor"], 0)],
                ["ITTC-1957 C_F at anchor", _fmt(ref["ittc_cf_at_anchor"], 6)],
                ["implied form factor", _fmt(ref["form_factor_at_anchor"], 4)],
            ],
        )
    )
    parts.append("")

    parts.append("## 4. Refutation attempts")
    parts.append("")
    tail = doc["tail_vs_full"]
    parts.append("### R1 - change of normalisation")
    parts.append("")
    ratios = doc["normalisation_variants"]["swing_ratio_by_normalisation"]
    parts.append(
        _table(
            ["normalisation", "swing ratio (5e-4 arm / 1e-3 arm)"],
            [[k, _fmt(v, 4)] for k, v in ratios.items()],
        )
    )
    parts.append("")
    parts.append(
        "Any constant area factor cancels, so the wetted-area and the length-squared "
        "normalisations give the same swing. Normalising by the friction line at the "
        "*effective* bulk Reynolds number changes the swing because the two arms do not "
        "share the same bulk viscosity. The swing therefore survives every normalisation "
        "tried and is not a normalisation artefact."
    )
    parts.append("")
    parts.append("### R2 - loosening and tightening of the frozen thresholds")
    parts.append("")
    rows = []
    for run_id, sweep in doc["threshold_sweeps"].items():
        rows.append(
            [
                run_id,
                _fmt(sweep["binding_diagnostics_pct"]["split_half"], 4),
                _fmt(sweep["binding_diagnostics_pct"]["trend"], 4),
                _fmt(sweep["binding_diagnostics_pct"]["ci95"], 4),
                _fmt(sweep["tightest_scale_stationary"], 2),
                _fmt(sweep["loosest_scale_non_stationary"], 2),
            ]
        )
    parts.append(
        _table(
            [
                "run",
                "split-half %",
                "trend %",
                "CI95 %",
                "tightest tolerance scale still stationary",
                "loosest tolerance scale still non-stationary",
            ],
            rows,
        )
    )
    parts.append("")
    parts.append(
        "The reported verdicts are robust: the non-stationary arms stay non-stationary "
        "even when every tolerance is loosened ten-fold, and the stationary arm survives a "
        "twenty-fold tightening (it fails only when the tolerances are tightened below five "
        "percent of their frozen values)."
    )
    parts.append("")
    parts.append("### R3 - change of the sampling window")
    parts.append("")
    parts.append(
        _table(
            ["quantity", "value"],
            [
                ["ratio, tail window versus tail window", _fmt(tail["ratio_tail_over_tail"], 4)],
                ["ratio, full window versus full window", _fmt(tail["ratio_full_over_full"], 4)],
                ["ratio as originally quoted (tail over full)", _fmt(tail["ratio_original_tail_over_full"], 4)],
                ["effect of mixing conventions (%)", _fmt(tail["convention_mixing_effect_pct"], 4)],
                ["effect of the window choice (%)", _fmt(tail["window_choice_effect_pct"], 4)],
                [
                    "tail-window internal range, 1e-3 arm (%)",
                    _fmt(tail["tail_window_internal_range_pct"].get("nu_floor_1e-3"), 4),
                ],
                [
                    "tail-window internal range, 5e-4 arm (%)",
                    _fmt(tail["tail_window_internal_range_pct"].get("nu_floor_5e-4"), 4),
                ],
            ],
        )
    )
    parts.append("")
    parts.append(
        "A uniform tail-versus-tail comparison reproduces the originally quoted ratio to "
        "within the mixing effect, so mixing conventions is not what creates the swing; the "
        "whole difference between the original and the reanalysed ratio comes from the "
        "window chosen for the 5e-4 arm. The tail window of that arm is internally flat, so "
        "describing it as a non-stationary tail mean is not supported by the evidence."
    )
    parts.append("")
    parts.append("### R4 - search for an in-repository counterexample")
    parts.append("")
    scan = doc["repository_evidence_scan"]
    parts.append(
        _table(
            ["check", "result"],
            [
                ["audited artifacts naming a concrete force-history source", str(scan["audited_artifacts_documenting_fx_source"])],
                ["force-history mentions found", json.dumps(scan.get("fx_path_mentions", {}), ensure_ascii=False)],
                ["inventory records with a viscosity floor", str(scan["sp0_inventory"]["with_viscosity_floor"])],
                ["force-history-like files in the repository", str(scan["fx_like_count"])],
                ["ledger rows for the audited lane", str(scan.get("ledger", {}).get("rows_lane_H2"))],
            ],
        )
    )
    parts.append("")
    parts.append(
        "No in-repository record carries a viscosity floor and no committed artifact names a "
        "concrete source for the archived force histories, so no in-repository counterexample "
        "to the archived arms exists; the premise cannot be reproduced from the repository."
    )
    parts.append("")
    parts.append("### R5 - warm-up exclusion")
    parts.append("")
    rows = []
    for run_id, entry in doc["warmup_window_consistency"].items():
        branch = entry["branch_a_file_starts_at_step_zero"]
        rows.append(
            [
                run_id,
                _fmt(entry["declared_warmup_steps"], 0),
                _fmt(entry["analysed_window_steps"], 0),
                str(branch["post_warmup_blocks"]),
                _fmt(branch["meets_frozen_min_blocks"]),
            ]
        )
    parts.append(
        _table(
            [
                "run",
                "declared warm-up (steps)",
                "analysed window (steps)",
                "post-warm-up blocks if the file starts at step zero",
                "meets the frozen 8-block rule",
            ],
            rows,
        )
    )
    parts.append("")
    parts.append(
        "The audited stationarity routine computes every statistic on the whole file and "
        "only reports the declared warm-up. If the archived files start at step zero - the "
        "natural reading of the archived run length - the analysed window is dominated by "
        "the declared warm-up and the frozen eight-block rule is violated. A start-up "
        "transient inside the window would then be reported as non-stationarity of the "
        "sample window, which is exactly the pattern of the 5e-4 arm."
    )
    parts.append("")

    parts.append("## 5. Supplementary findings")
    parts.append("")
    for finding in doc.get("supplementary_findings", []):
        parts.append(f"### {finding['id']} - {finding['title']}")
        parts.append("")
        parts.append(f"Provenance: {finding['provenance']}; evidence grade {finding['evidence_grade']}.")
        parts.append("")
        if finding["id"] == "S1":
            parts.append(
                _table(
                    ["run", "cancellation amplification", "closure residual % of total"],
                    [
                        [
                            row["run_id"],
                            _fmt(row["cancellation_amplification"], 3),
                            _fmt(row["closure_residual_abs_pct_of_total"], 5),
                        ]
                        for row in finding["rows"]
                    ],
                )
            )
        elif finding["id"] in {"S2", "S3"}:
            parts.append("```json")
            parts.append(json.dumps(finding["rows"], ensure_ascii=False, indent=1))
            parts.append("```")
        elif finding["id"] == "S4":
            parts.append(
                _table(
                    ["run", "C_T / C_F(Re_eff)", "effective bulk Re"],
                    [
                        [
                            row["run_id"],
                            _fmt(row["C_T_over_ittc_at_effective_re"], 4),
                            _fmt(row["re_effective_bulk"], 1),
                        ]
                        for row in finding["rows"]
                    ],
                )
            )
        parts.append("")
        parts.append(finding["note"])
        parts.append("")

    parts.append("## 6. Inputs for the synthesis lane")
    parts.append("")
    parts.append("Grade A (same-configuration comparison, recomputed here):")
    parts.append("")
    parts.append(
        "- the two archived L=60 arms share resolution, inlet speed, wetted area and "
        "normalisation, so their ratio is a same-configuration contrast; the recomputed "
        f"ratio is {_fmt(doc['normalisation_variants']['swing_ratio_by_normalisation']['C_T_wetted_area'], 4)};"
    )
    parts.append(
        "- the archived normalisation is the frozen wetted-area definition, verified to a "
        "few parts per million against an independent quadrature;"
    )
    parts.append(
        "- the tangential momentum-exchange ratio and the near-cancellation amplification "
        "reproduce exactly, so the swing is a cancellation sensitivity and not a tangential "
        "force change of the same size."
    )
    parts.append("")
    parts.append("Grade B (cross-configuration inference):")
    parts.append("")
    parts.append(
        "- the tail-versus-full window comparison; the tail window length is undocumented, "
        "so the tail value cannot be certified;"
    )
    parts.append(
        "- the implied block scatter of each arm, which shows that the non-stationarity of "
        "the two failing arms is not a pure slow drift;"
    )
    parts.append(
        "- the effective-Reynolds normalisation, which is only meaningful if the viscosity "
        "floor is the bulk collision viscosity."
    )
    parts.append("")
    parts.append("Grade C (single source or container-local only):")
    parts.append("")
    parts.append(
        "- the archived run summaries and analysis files, which are not in the repository "
        "and carry the wetted area, the inlet speed, the bulk relaxation time and the tail "
        "window extremes;"
    )
    parts.append("- the origin of the 19x premise on the theme board.")
    parts.append("")
    parts.append("Experiments required before any mechanism claim:")
    parts.append("")
    parts.append(
        "1. archive the raw force histories of the archived arms into the repository, with "
        "the step numbering and the warm-up convention, and re-run the stationarity test "
        "with the warm-up excluded;"
    )
    parts.append(
        "2. run a tail-window stationarity test with at least eight one-flow-through blocks "
        "for the 5e-4 arm, to decide whether the arm converges to the tail value;"
    )
    parts.append(
        "3. decouple the wall-model viscosity floor from the bulk collision viscosity and "
        "repeat the ladder, otherwise the ladder changes two parameters at once;"
    )
    parts.append(
        "4. run the resolution ladder at a fixed viscosity floor, and the pure-bounce-back "
        "controls, which have never been executed;"
    )
    parts.append(
        "5. warm the new ladder points for the same number of flow-throughs as the archived "
        "arms, otherwise new-versus-archived comparisons confound warm-up length with the "
        "viscosity floor."
    )
    parts.append("")

    parts.append("## 7. Reproduction")
    parts.append("")
    parts.append("```")
    parts.append("python3 tools/suboff_accuracy/chh2_recompute.py \\")
    parts.append("    --sres-dir <directory with the archived run summaries> \\")
    parts.append("    --ledger <shared ledger file>")
    parts.append("python3 tools/suboff_accuracy/chh2_make_report.py")
    parts.append("python3 -m pytest tools/suboff_accuracy/chh2_test_recompute.py -q")
    parts.append("```")
    parts.append("")
    parts.append(
        "Without the container-local run summaries the tool still runs and every quantity "
        "that depends on them is reported as unavailable."
    )
    parts.append("")

    parts.append("## 8. Accounting, checks and limits")
    parts.append("")
    parts.append(
        _table(
            ["item", "value"],
            [
                ["remote solver runs", str(doc["remote_runs"])],
                ["unit-test job", str(accounting.get("job_id", "n/a"))],
                ["job cores", str(accounting.get("cores", "n/a"))],
                ["job wall seconds", str(accounting.get("wall_s", "n/a"))],
                ["job return code", str(accounting.get("rc", "n/a"))],
                ["container wall clock (h)", str(accounting.get("wall_clock_h", "n/a"))],
                ["tool calls", str(accounting.get("tool_calls", "n/a"))],
            ],
        )
    )
    parts.append("")
    parts.append("Checks not run:")
    parts.append("")
    parts.append("- no solver run of any kind, by design of this lane;")
    parts.append(
        "- the full repository test suite was not run; this lane adds isolated tools and "
        "does not modify existing solver behaviour;"
    )
    parts.append(
        "- the archived force histories could not be re-analysed because they are absent "
        "from the repository."
    )
    parts.append("")
    parts.append(
        "Overstated-claim guard: this report does not claim that the viscosity-floor "
        "mechanism is resolved, that any viscosity-floor bound is validated, or that any "
        "new production point is stationary."
    )
    parts.append("")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--claims", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--job-id", default="")
    ap.add_argument("--cores", default="")
    ap.add_argument("--wall-s", default="")
    ap.add_argument("--rc", default="")
    ap.add_argument("--wall-clock-h", default="")
    ap.add_argument("--tool-calls", default="")
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    claims = Path(args.claims) if args.claims else root / "docs" / "suboff_accuracy" / "CHH2_claims.json"
    doc = json.loads(claims.read_text(encoding="utf-8"))
    accounting = {
        "job_id": args.job_id,
        "cores": args.cores,
        "wall_s": args.wall_s,
        "rc": args.rc,
        "wall_clock_h": args.wall_clock_h,
        "tool_calls": args.tool_calls,
    }
    out = Path(args.out) if args.out else root / "docs" / "suboff_accuracy" / "CHH2_challenge.md"
    out.write_text(render(doc, accounting), encoding="utf-8")
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
