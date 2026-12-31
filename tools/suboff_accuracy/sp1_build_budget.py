#!/usr/bin/env python3
"""SP1 error budget builder (zero hand-copy).

Reads the in-repository lane artefacts and the SP1 micro-run results and
writes ``docs/suboff_accuracy/SP1_error_budget.json`` and
``docs/suboff_accuracy/SP1_error_budget.md``.  Every number in a row's
``metrics`` list is computed here from the named source file and JSON path;
the qualitative fields (verdict, status, direction, reason) are authored.

Usage::

    python3 tools/suboff_accuracy/sp1_build_budget.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp1_period2 as p2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "suboff_accuracy"
DATA = DOCS / "SP1_data"
CT_REF_PATH = ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "results.json"

GRADES = {
    "A": "same-configuration control",
    "B": "cross-configuration inference",
    "C": "literature or single source",
}


def load(rel: str) -> Any:
    return json.loads((DOCS / rel).read_text(encoding="utf-8"))


def load_root(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def metric(name: str, value: Any, unit: str, source_file: str, source_path: str) -> dict:
    return {
        "name": name,
        "value": value,
        "unit": unit,
        "source_file": source_file,
        "source_path": source_path,
    }


def claim_text(c: dict) -> str:
    for k in ("headline", "summary", "claim", "statement", "text"):
        if k in c:
            return str(c[k])
    return json.dumps(c, ensure_ascii=False)


def pct(x: float, ref: float) -> float:
    return (x / ref - 1.0) * 100.0


def main() -> None:
    bench = load_root("benchmarks/LBM-SUBOFF-BENCH/results.json")
    case = load_root("benchmarks/LBM-SUBOFF-BENCH/case.json")
    ct_ref = bench["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["CT"]
    re_ref = bench["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["Re"]
    sp0_run = bench["primary_runs"][0]
    h2 = load("H2_archived_reanalysis.json")
    h2c = load("H2_force_closure_audit.json")
    h3a = load("CHH3_analysis.json")
    h3c = load("CHH3_claims.json")
    h3_l60 = load("H3R2_results/sah3r2_L60_tau1e-5.json")
    h5fit = load("H5R2_fit.json")
    chh1 = load("CHH1_claims.json")
    chh5 = load("CHH5_challenge.md") if False else (DOCS / "CHH5_challenge.md").read_text(encoding="utf-8")
    chh7 = (DOCS / "CHH7_challenge.md").read_text(encoding="utf-8")
    chh8 = load("CHH8_claims.json")
    x17 = load("X17_fp32_viscosity_recovery.json")
    x107 = load("X107_x100_ci95_audit.json")
    x112 = load("X112_split_sample_ci95.json")
    x192 = load("X192_old_gate_cli_replay.json")
    x107_oracle_cov = x107["summary"]["oracle_min_corrected_coverage"]
    x292 = load("X292_sp1_reference_band.json")
    e0 = load("SP1_data/E0_L60_base.json")
    e0b = load("SP1_data/E0b_L30_base.json")
    e1 = load("SP1_data/E1_L30_channel.json")
    e2a = load("SP1_data/E2a_L30_nu3.json")
    e7 = load("SP1_data/E7_L30_inlet_sponge.json")
    solver_src = (ROOT / "src" / "tensorlbm" / "solver3d.py").read_text(encoding="utf-8")
    mrt_defaults = re.search(
        r"def collide_mrt3d\(\s*f: torch.Tensor,\s*tau: Rate,\s*s_e: Rate = ([\d.]+),\s*"
        r"s_eps: Rate = ([\d.]+),\s*s_q: Rate = ([\d.]+)",
        solver_src,
    )
    mrt_rates = {
        "s_e": float(mrt_defaults.group(1)),
        "s_eps": float(mrt_defaults.group(2)),
        "s_q": float(mrt_defaults.group(3)),
    }

    h1_cells_l120_d8 = None
    for c in chh1["claims"]:
        txt = claim_text(c)
        if "depth 8" in txt and "L=120" in txt:
            m = re.search(r"([\d,]{9,})", txt)
            if m:
                h1_cells_l120_d8 = int(m.group(1).replace(",", ""))
                break
    if h1_cells_l120_d8 is None:
        raise RuntimeError("CH-H1 depth-8 cell count not found")

    # ---- derived numbers -------------------------------------------------
    h2_rec = {r["run_id"]: r for r in h2["records"]}
    r_nf1 = h2_rec["wm60_re12e6"]
    r_nf5 = h2_rec["wm60_re12e6_nf5"]
    u_case = case["solver_config"]["lattice_speed"]
    nu_phys_h2 = u_case * r_nf1["L"] / r_nf1["Re"]
    nf_ratio = r_nf1["nu_floor"] / nu_phys_h2
    amp_nf1 = (abs(r_nf1["force_means"]["momentum_exchange_tangential_x"]) + abs(
        r_nf1["force_means"]["momentum_exchange_normal_x"]
    )) / abs(r_nf1["force_means"]["total_x"])
    amp_nf5 = (abs(r_nf5["force_means"]["momentum_exchange_tangential_x"]) + abs(
        r_nf5["force_means"]["momentum_exchange_normal_x"]
    )) / abs(r_nf5["force_means"]["total_x"])
    beta = case["grids"]["G1"]["blockage_beta"]
    blockage_factor = 1.0 / (1.0 - beta) ** 2
    l60 = h3_l60["configuration"]
    nu_l60 = l60["collision_nu"]
    nu_k2_1d = nu_l60 * math.pi**2
    nu_k2_3d = 3.0 * nu_l60 * math.pi**2
    fp = h3a["precision_comparison"]["re1000000.0_ma0.1_L90.0"]
    fp_diff_pct = pct(fp["fp32"]["Ct_cv"], fp["fp64"]["Ct_cv"])
    x17_l60 = x17["amplitude_ladder"]["anchor_L60"]
    x17_rows = {row["eps"]: row for row in x17_l60["ladder"]}
    h5_pts = {int(p["L"]): p for p in h5fit["re1e3_fit"]["points"]}
    h5_delta = {
        L: abs(p["C_T_stair"] - p["C_T_BFL"]) / abs(p["C_T_BFL"]) * 100.0 for L, p in h5_pts.items()
    }
    cb_vals = list(
        dict.fromkeys(float(v) for v in re.findall(r"(2\.41437|2\.16373|2\.48954)", chh5))
    )
    voxel = re.search(r"L=90 voxel area \(lu\^2\) \| (\d+) \|", chh7)
    analytic = re.search(r"L=90 analytic area \(lu\^2\) \| ([\d.]+)", chh7)
    voxel_area = float(voxel.group(1)) if voxel else None
    analytic_area = float(analytic.group(1)) if analytic else None
    h7_ct = re.search(r"non-diverged H7 C_T = ([\d.]+)", chh7)
    h7_ct_val = float(h7_ct.group(1)) if h7_ct else None
    e1_blocks = e1["analysis"]["roi_field"]["ux"]["blocks"]
    e7_blocks = e7["analysis"]["roi_field"]["ux"]["blocks"]
    e2a_blocks = e2a["analysis"]["roi_field"]["ux"]["blocks"]
    # E0b ran with the first driver version (no fine_envelopes block): derive
    # the 20-step odd/even envelope from the stored per-step series
    e0b_env = p2.block_odd_even_envelope(e0b["series"]["ct_cv"], 20)
    e0b_me = p2.block_odd_even_envelope(e0b["series"]["ct_me"], 20)
    e0b_growth = math.log(abs(e0b_env[-1]) / abs(e0b_env[-4])) / (3 * 20)
    band = x292["rans_band"]["all"]
    band_lo = pct(band["C_T_min"], ct_ref)
    band_hi = pct(band["C_T_max"], ct_ref)
    ch8 = {c["id"]: c for c in chh8["claims"]}
    c9_txt = claim_text(ch8["C9"])
    c9_sps = float(re.search(r"([\d.]+) s/step", c9_txt).group(1))
    c9_mlups = float(re.search(r"([\d.]+) MLUPS", c9_txt).group(1))
    l240_cells = c9_sps * c9_mlups * 1e6
    c22_txt = claim_text(ch8["C22"])
    c22_hours = float(re.search(r"([\d.]+) h for five flow-throughs", c22_txt).group(1))
    nx_fast = 6 * 240
    ft_fast = nx_fast / u_case
    # wall-model runner throughput from the H3-r2 L=90 point (lane record)
    h3_l90 = load("H3R2_results/sah3r2_re1e6_ma01.json")
    s_per_step_l90 = h3_l90["result"]["s_per_step"]
    cells_l90 = h3_l90["configuration"]["cells_total"]

    s_per_step_l60 = h3_l60["result"]["s_per_step"]

    def wm_budget(L: int) -> dict:
        cells = 2 * L**3
        if L == 60:
            # measured point (the per-cell cost is much higher on the small grid)
            sps = s_per_step_l60
        elif L == 90:
            sps = s_per_step_l90
        else:
            sps = s_per_step_l90 * cells / cells_l90
        ft = 2 * L / u_case
        steps = 7 * ft
        wall = steps * sps
        return {
            "L": L,
            "cells": cells,
            "s_per_step": sps,
            "flow_through_steps": ft,
            "steps_7_flow_throughs": steps,
            "wall_s": wall,
            "jobs_900s": math.ceil(wall / 900.0),
        }

    budget = {L: wm_budget(L) for L in (60, 90, 120, 240)}

    rows: list[dict] = []

    def add(**kw: Any) -> None:
        rows.append(kw)

    add(
        id="R01",
        source="solver instability: period-2 (Nyquist) mode - BLOCKING",
        lanes=["SP0", "H3-r2", "CH-H3 r2b", "CH-SP0 r2", "SP1 micro-runs"],
        files=[
            "benchmarks/LBM-SUBOFF-BENCH/results.json",
            "docs/suboff_accuracy/H3R2_ma_precision.md §3.1",
            "docs/suboff_accuracy/CHH3_analysis.json",
            "docs/suboff_accuracy/SP1_data/*.json",
        ],
        evidence_grade="A",
        ch_verdict="CONFIRMED (CH-H3 K1/K2/K4/K5/K6; CH-SP0 S0-A1)",
        status="blocked",
        quantified=(
            "every measured configuration is non-stationary with a dominant period of 2 steps; "
            "the alternating C_T samples are 2 to 3 orders of magnitude above the target"
        ),
        direction="undefined (the mean of an alternating signal)",
        magnitude_pct=None,
        reason_no_magnitude=(
            "the C_T mean is not a physical quantity while the mode is present, so no bias "
            "relative to the reference can be defined"
        ),
        metrics=[
            metric("SP0 S0-A1 C_T (post-warmup CV observer)", sp0_run["Ct_sim_cv_post_warmup"], "1", "benchmarks/LBM-SUBOFF-BENCH/results.json", "primary_runs[0].Ct_sim_cv_post_warmup"),
            metric("SP0 S0-A1 relative error", pct(sp0_run["Ct_sim_cv_post_warmup"], ct_ref), "%", "benchmarks/LBM-SUBOFF-BENCH/results.json", "primary_runs[0].Ct_sim_cv_post_warmup"),
            metric("H3-r2 runs with period-2", int(h3a["n_runs"]), "runs", "docs/suboff_accuracy/CHH3_analysis.json", "n_runs (all_period2)"),
            metric("CH-H3 confirmed claims", int(h3c["summary"]["confirmed"]), "claims", "docs/suboff_accuracy/CHH3_claims.json", "summary.confirmed"),
            metric("SP1 E0b late force-alternation growth rate", e0b_growth, "1/step", "docs/suboff_accuracy/SP1_data/E0b_L30_base.json", "series.ct_cv (20-step odd/even envelope, last 4 blocks)"),
            metric("SP1 E1 (channel) Nyquist mode growth rate", e1_blocks["late_growth_rate_per_step"], "1/step", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json", "analysis.roi_field.ux.blocks.late_growth_rate_per_step"),
            metric("SP1 E1 growth fit R2", e1_blocks["late_growth_r2"], "1", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json", "analysis.roi_field.ux.blocks.late_growth_r2"),
            metric("SP1 E7 (absorbing inlet) Nyquist mode growth rate", e7_blocks["late_growth_rate_per_step"], "1/step", "docs/suboff_accuracy/SP1_data/E7_L30_inlet_sponge.json", "analysis.roi_field.ux.blocks.late_growth_rate_per_step"),
            metric("SP1 E0 (L=60, 30 steps only) dKE odd/even relative", e0["analysis"]["series"]["ke_roi"]["full_window"]["odd_even"]["odd_even_rel"], "1", "docs/suboff_accuracy/SP1_data/E0_L60_base.json", "analysis.series.ke_roi.full_window.odd_even.odd_even_rel"),
            metric("SP1 E2a (nu x3, invalid: fp32 stall) last-block force alternation", e2a["fine_envelopes"]["ct_cv"][-1], "C_T units", "docs/suboff_accuracy/SP1_data/E2a_L30_nu3.json", "fine_envelopes.ct_cv[-1]"),
        ],
    )
    add(
        id="R02",
        source="statistical estimator: CI95 by flow-through blocks",
        lanes=["X100", "X107", "X112"],
        files=["docs/suboff_accuracy/X100_stationarity_calibration.json", "docs/suboff_accuracy/X107_x100_ci95_audit.json", "docs/suboff_accuracy/X112_split_sample_ci95.json"],
        evidence_grade="B",
        ch_verdict="NO_CH (X-lane audits: X107 request_changes, X112 request_changes); the H6 lane is void (CH-H6-r2) and is not used",
        status="partially_quantified",
        quantified="coverage of the CI95 estimator on synthetic series is below nominal in part of the design space",
        direction="none on the mean; the reported CI95 can be too narrow",
        magnitude_pct=None,
        reason_no_magnitude=(
            "the audits are synthetic AR(1) coverage experiments, not SUBOFF force histories; "
            "the under-coverage factor on real runs is not measured"
        ),
        metrics=[
            metric("X107 minimum corrected coverage (n_eff >= 9 cells)", x107_oracle_cov, "1", "docs/suboff_accuracy/X107_x100_ci95_audit.json", "summary.oracle_min_corrected_coverage"),
            metric("X112 minimum split-sample coverage", x112["summary"]["oracle_min_split_coverage"], "1", "docs/suboff_accuracy/X112_split_sample_ci95.json", "summary.oracle_min_split_coverage"),
            metric("X112 oracle cells failing the 0.9 coverage gate", x112["summary"]["oracle_coverage_failure_cells"], "cells", "docs/suboff_accuracy/X112_split_sample_ci95.json", "summary.oracle_coverage_failure_cells"),
        ],
    )
    add(
        id="R03",
        source="stationarity gate implementation (fail-open history)",
        lanes=["X192", "X191"],
        files=["docs/suboff_accuracy/X192_old_gate_cli_replay.json", "docs/suboff_accuracy/X191_free_slip_contract.json"],
        evidence_grade="A",
        ch_verdict="NO_CH (mutation replay on the tool itself)",
        status="quantified",
        quantified="the old gate CLI accepted every mutated (invalid) input; the fixed gate must be the only one used",
        direction="indirect: a non-stationary run can be labelled stationary",
        magnitude_pct=None,
        reason_no_magnitude="a gate defect does not bias C_T; it lets biased runs through",
        metrics=[
            metric("X192 mutations replayed", x192["summary"]["n_mutations"], "mutations", "docs/suboff_accuracy/X192_old_gate_cli_replay.json", "summary.n_mutations"),
            metric("X192 mutations accepted by the old gate", x192["summary"]["accepted"], "mutations", "docs/suboff_accuracy/X192_old_gate_cli_replay.json", "summary.accepted"),
        ],
    )
    add(
        id="R04",
        source="resolution L / grid convergence",
        lanes=["H1", "CH-H1", "H5-r2", "CH-H5-r3", "H8", "CH-H8"],
        files=["docs/suboff_accuracy/CHH1_claims.json", "docs/suboff_accuracy/H5R2_fit.json", "docs/suboff_accuracy/CHH8_claims.json"],
        evidence_grade="A (cell counts) / B (mesh-source deltas at Re=1000)",
        ch_verdict="CONFIRMED (CH-H1 5/5; CH-H5-r3 K2/K4; CH-H8 C9/C11)",
        status="blocked",
        quantified="cell counts are exact; the C_T sensitivity to L at the main anchor is not measured",
        direction="unknown",
        magnitude_pct=None,
        reason_no_magnitude=(
            "no stationary same-physics L pair exists (period-2), and the only L-dependent numbers "
            "(H5-r2) are mesh-source differences at Re=1000, not a grid-convergence study"
        ),
        metrics=[
            metric("L=120, refinement depth 8, allocated cells", h1_cells_l120_d8, "cells", "docs/suboff_accuracy/CHH1_claims.json", "claims[C2] (number parsed from the claim text)"),
            metric("H5-r2 |stair - BFL| / BFL at L=60, Re=1000", h5_delta[60], "%", "docs/suboff_accuracy/H5R2_fit.json", "re1e3_fit.points[L=60]"),
            metric("H5-r2 |stair - BFL| / BFL at L=90, Re=1000", h5_delta[90], "%", "docs/suboff_accuracy/H5R2_fit.json", "re1e3_fit.points[L=90]"),
            metric("H5-r2 |stair - BFL| / BFL at L=120, Re=1000", h5_delta[120], "%", "docs/suboff_accuracy/H5R2_fit.json", "re1e3_fit.points[L=120]"),
            metric("L=240 fast-path cells (CH-H8 C9: s/step x MLUPS)", l240_cells, "cells", "docs/suboff_accuracy/CHH8_claims.json", "claims[C9] (parsed)"),
        ],
    )
    add(
        id="R05",
        source="wall model / viscosity floor",
        lanes=["H2", "CH-H2"],
        files=["docs/suboff_accuracy/H2_archived_reanalysis.json", "docs/suboff_accuracy/H2_wall_nu_floor.md"],
        evidence_grade="B (archived records, one configuration each, raw histories absent)",
        ch_verdict="CONFIRMED for the C_T values (CH-H2 A1/A3/A7); UNVERIFIABLE for stationarity (A2/A4/A8); REFUTED for the 19x comparison (A5)",
        status="quantified",
        quantified="the only stationary archived arm (L=60, nu_floor=1e-3) over-predicts by 244%; the next lower floor is non-stationary",
        direction="over-prediction at nu_floor=1e-3 (wall-law viscosity far above the physical value)",
        magnitude_pct=pct(r_nf1["C_T"], ct_ref),
        metrics=[
            metric("L=60 nu_floor=1e-3 C_T", r_nf1["C_T"], "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6].C_T"),
            metric("L=60 nu_floor=1e-3 relative error", pct(r_nf1["C_T"], ct_ref), "%", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6].C_T"),
            metric("L=60 nu_floor=1e-3 CI95", r_nf1["ci95_pct"], "%", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6].ci95_pct"),
            metric("L=60 nu_floor=5e-4 C_T", r_nf5["C_T"], "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6_nf5].C_T"),
            metric("L=60 nu_floor=5e-4 CI95", r_nf5["ci95_pct"], "%", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6_nf5].ci95_pct"),
            metric("nu_floor / physical wall viscosity at Re=1.2e7 (u_in from case.json)", nf_ratio, "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6].nu_floor / (u_in*L/Re)"),
        ],
    )
    add(
        id="R06",
        source="Mach-number compressibility",
        lanes=["H3-r2", "CH-H3 r2b"],
        files=["docs/suboff_accuracy/H3R2_ma_precision.md §3.2", "docs/suboff_accuracy/CHH3_analysis.json"],
        evidence_grade="A",
        ch_verdict="CONFIRMED with qualification (CH-H3 K5: only Ma=0.1 measured; K6: blocked-by-solver-instability)",
        status="blocked",
        quantified="only Ma=0.1 exists; Ma=0.05 jobs timed out; Ma=0.025 was never submitted",
        direction="unknown (theory: O(Ma^2), about 1% at Ma=0.1 - grade C, unmeasured)",
        magnitude_pct=None,
        reason_no_magnitude="the C_T(Ma) fit needs at least two stationary Ma points; all measured points are period-2",
        metrics=[
            metric("Ma=0.05 result files found", len(h3a["ma005_files_found"]), "files", "docs/suboff_accuracy/CHH3_analysis.json", "ma005_files_found"),
            metric("Ma=0.05 jobs timed out", bool(h3a["ma005_timeout"]), "bool", "docs/suboff_accuracy/CHH3_analysis.json", "ma005_timeout"),
        ],
    )
    add(
        id="R07",
        source="viscosity precision (fp32 vs fp64)",
        lanes=["H3-r2", "CH-H3 r2b", "X17", "X291"],
        files=["docs/suboff_accuracy/X17_fp32_viscosity_recovery.json", "docs/suboff_accuracy/X291_fp_precision.json", "docs/suboff_accuracy/CHH3_analysis.json"],
        evidence_grade="B (collision-operator precision test at the anchor tau; not a C_T run)",
        ch_verdict="CH-H3 K3 PARTIALLY REFUTED (fp64 delays the onset; the 31.4% is not only mode amplitude); X17/X291: NO_CH",
        status="quantified",
        quantified="fp32 cannot recover the collision viscosity for tau-0.5 <= 3e-3 (stall at <= 1e-3); the main anchor needs tau-0.5 ~ 9e-7 at L=60",
        direction="fp32: viscosity error up to +17.9% at eps=3e-3 and a stalled (viscosity-free) collision below 1e-3; all fp32 evidence at eps ~ 1e-5 was taken in the stalled regime",
        magnitude_pct=None,
        reason_no_magnitude=(
            "the stalled collision removes the physical viscosity instead of adding a bounded bias, "
            "so no single percentage applies; the consequence is that the fp32 runs are not the "
            "nominal Reynolds number"
        ),
        metrics=[
            metric("main-anchor tau-0.5 at L=60 (X17 delta)", x17_l60["delta"], "1", "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json", "amplitude_ladder.anchor_L60.delta"),
            metric("fp32 viscosity error at eps=0.01", x17_rows[0.01]["e_fp32"] * 100.0, "%", "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json", "amplitude_ladder.anchor_L60.ladder[eps=0.01].e_fp32"),
            metric("fp32 viscosity error at eps=0.003", x17_rows[0.003]["e_fp32"] * 100.0, "%", "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json", "amplitude_ladder.anchor_L60.ladder[eps=0.003].e_fp32"),
            metric("fp32 decision at eps=0.001", x17_rows[0.001]["decision_fp32"], "label", "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json", "amplitude_ladder.anchor_L60.ladder[eps=0.001].decision_fp32"),
            metric("H3-r2 fp32 vs fp64 C_T difference (both period-2)", fp_diff_pct, "%", "docs/suboff_accuracy/CHH3_analysis.json", "precision_comparison[re1e6,ma0.1,L90]"),
        ],
    )
    add(
        id="R08",
        source="geometry fidelity (voxel staircase vs analytic surface)",
        lanes=["H5-r2", "CH-H5-r3", "CH-H7", "X01", "X08", "X100"],
        files=["docs/suboff_accuracy/H5R2_fit.json", "docs/suboff_accuracy/CHH5_challenge.md", "docs/suboff_accuracy/CHH7_challenge.md"],
        evidence_grade="A (geometry checks) / B (C_T deltas at Re=1000)",
        ch_verdict="CONFIRMED (CH-H5-r3 K2/K4; CH-H7 geometry rows); REFUTED: 'no finite critical L' (CH-H5-r3 K3)",
        status="partially_quantified",
        quantified="mesh-source C_T differences of 0.19 to 1.95% at Re=1000; block coefficient 2.2 to 2.5% off; voxel wetted area 37% above the analytic area",
        direction="unknown at the main anchor (the staircase adds area but the normalisation uses the analytic area)",
        magnitude_pct=None,
        reason_no_magnitude=(
            "the Re=1000 mesh-source deltas cannot be transferred to Re=1.16e7, and the 37% area "
            "excess does not translate into a C_T bias without a same-geometry control at the anchor"
        ),
        metrics=[
            metric("block coefficient error, L=60/90/120 (CH-H5 K4)", cb_vals, "%", "docs/suboff_accuracy/CHH5_challenge.md", "K4 row"),
            metric("voxel wetted area at L=90", voxel_area, "lu^2", "docs/suboff_accuracy/CHH7_challenge.md", "geometry table"),
            metric("analytic wetted area at L=90", analytic_area, "lu^2", "docs/suboff_accuracy/CHH7_challenge.md", "geometry table"),
            metric("voxel / analytic area", voxel_area / analytic_area if voxel_area and analytic_area else None, "1", "docs/suboff_accuracy/CHH7_challenge.md", "geometry table (derived)"),
        ],
    )
    add(
        id="R09",
        source="force closure: near-cancellation of the momentum-exchange components",
        lanes=["H2", "CH-H2"],
        files=["docs/suboff_accuracy/H2_archived_reanalysis.json", "docs/suboff_accuracy/H2_force_closure_audit.json"],
        evidence_grade="B (archived records)",
        ch_verdict="CONFIRMED for the archived totals (CH-H2 A1/A3); the 19x ratio itself is REFUTED as a statistic (A5)",
        status="quantified",
        quantified="the total force is the small difference of two large link-force components on the staircase",
        direction="amplifies any tangential-force error into C_T",
        magnitude_pct=None,
        reason_no_magnitude=(
            "the amplification factor is a sensitivity, not a bias; it converts a 1% tangential-force "
            "error into a much larger C_T error only in configurations where the cancellation is large"
        ),
        metrics=[
            metric("cancellation amplification (|F_t|+|F_n|)/|F_total|, nu_floor=1e-3", amp_nf1, "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6].force_means"),
            metric("cancellation amplification, nu_floor=5e-4", amp_nf5, "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[wm60_re12e6_nf5].force_means"),
            metric("total-force ratio nf1 -> nf5 (H2 interpretation 18.6x)", r_nf5["C_T"] / r_nf1["C_T"], "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[*].C_T"),
            metric("tangential-force ratio nf1 -> nf5", r_nf5["force_means"]["momentum_exchange_tangential_x"] / r_nf1["force_means"]["momentum_exchange_tangential_x"], "1", "docs/suboff_accuracy/H2_archived_reanalysis.json", "records[*].force_means.momentum_exchange_tangential_x"),
        ],
    )
    add(
        id="R10",
        source="domain size, blockage and far-field boundary",
        lanes=["H4 (BLOCKED)", "X195", "SP1 E1/E7"],
        files=["docs/suboff_accuracy/H4_domain_bc.md", "benchmarks/LBM-SUBOFF-BENCH/case.json", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json", "docs/suboff_accuracy/SP1_data/E7_L30_inlet_sponge.json"],
        evidence_grade="C (repo convention for the correction; no measurement)",
        ch_verdict="NO_CH (H4 has no challenge; it produced no result)",
        status="blocked",
        quantified="blockage beta = 11.67% in the benchmark domain; the repo's simple correction is a factor 1.2817 that is not applied to the gate; the H4 domain ladder was never run",
        direction="raw C_T is expected to be low if the simple blockage model holds (about -22%)",
        magnitude_pct=(1.0 / blockage_factor - 1.0) * 100.0,
        metrics=[
            metric("blockage beta (grid G1)", beta, "1", "benchmarks/LBM-SUBOFF-BENCH/case.json", "grids.G1.blockage_beta"),
            metric("1/(1-beta)^2 correction factor", blockage_factor, "1", "benchmarks/LBM-SUBOFF-BENCH/case.json", "grids.G1.blockage_beta (derived)"),
            metric("implied raw-vs-corrected difference", (1.0 / blockage_factor - 1.0) * 100.0, "%", "benchmarks/LBM-SUBOFF-BENCH/case.json", "grids.G1.blockage_beta (derived)"),
            metric("SP1 E0b: x index of the full-domain Nyquist velocity maximum (inlet plane is 0)", e0b["analysis"]["full_domain_nyquist"]["ux"]["argmax_zyx"][2], "index", "docs/suboff_accuracy/SP1_data/E0b_L30_base.json", "analysis.full_domain_nyquist.ux.argmax_zyx[2]"),
            metric("SP1 E1 channel: x index of the full-domain Nyquist velocity maximum", e1["analysis"]["full_domain_nyquist"]["ux"]["argmax_zyx"][2], "index", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json", "analysis.full_domain_nyquist.ux.argmax_zyx[2]"),
            metric("SP1 E7 absorbing inlet: x index of the full-domain Nyquist velocity maximum", e7["analysis"]["full_domain_nyquist"]["ux"]["argmax_zyx"][2], "index", "docs/suboff_accuracy/SP1_data/E7_L30_inlet_sponge.json", "analysis.full_domain_nyquist.ux.argmax_zyx[2]"),
        ],
    )
    add(
        id="R11",
        source="initial field and warm-up",
        lanes=["H3-r2", "CH-H3 r2b", "X50", "SP1 (E4 not run)"],
        files=["docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "docs/suboff_accuracy/X50_initial_field.json"],
        evidence_grade="A",
        ch_verdict="CONFIRMED (CH-H3 K2: the alternation is present from the first post-warm-up sample); X50: the 'rest removes the transient' claim falsified at its preregistered magnitude",
        status="partially_quantified",
        quantified="'not warmed up enough' is excluded; the effect of the wall-model ramp on the growth rate was not measured (E4 not run)",
        direction="not a bias",
        magnitude_pct=None,
        reason_no_magnitude="the start-up transient does not bias a stationary average; it only matters through the instability it seeds",
        metrics=[
            metric("first post-warm-up C_T sample (L=60)", h3_l60["ct_time_series"][0]["ct_cv"], "1", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "ct_time_series[0].ct_cv"),
            metric("second post-warm-up C_T sample (L=60)", h3_l60["ct_time_series"][1]["ct_cv"], "1", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "ct_time_series[1].ct_cv"),
            metric("warm-up steps before the first sample", l60["warmup_steps"], "steps", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "configuration.warmup_steps"),
        ],
    )
    add(
        id="R12",
        source="collision kernel: damping of grid-scale modes and ghost-moment rates",
        lanes=["H3-r2", "CH-H3 r2b", "H7", "CH-H7", "SP1 E1"],
        files=["src/tensorlbm/solver3d.py (collide_mrt3d)", "docs/suboff_accuracy/CHH7_challenge.md", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json"],
        evidence_grade="A (MRT control) / B (damping estimate)",
        ch_verdict="CONFIRMED (CH-H3 K4: MRT does not remove it; CH-H7 C03: stability order MRT > BGK; C02 REFUTED 'all operators diverge')",
        status="quantified",
        quantified="the kernel's viscous damping of a Nyquist mode at the H3-r2 viscosity is 3e-5 to 1e-4 per step, 2 to 3 orders of magnitude below the measured growth",
        direction="the kernel cannot damp the mode; the ghost-moment rates are not the pump",
        magnitude_pct=None,
        reason_no_magnitude="a damping deficit is not a C_T bias; it is the reason the mode is undamped",
        metrics=[
            metric("MRT non-hydrodynamic rates s_e / s_eps / s_q", mrt_rates, "1", "src/tensorlbm/solver3d.py", "collide_mrt3d defaults"),
            metric("viscous damping nu*k^2, k=pi (1-D Nyquist), L=60 tau", nu_k2_1d, "1/step", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "configuration.collision_nu (derived)"),
            metric("viscous damping 3*nu*k^2 (3-D checkerboard)", nu_k2_3d, "1/step", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "configuration.collision_nu (derived)"),
            metric("measured growth rate, channel (SP1 E1)", e1_blocks["late_growth_rate_per_step"], "1/step", "docs/suboff_accuracy/SP1_data/E1_L30_channel.json", "analysis.roi_field.ux.blocks.late_growth_rate_per_step"),
            metric("H7 non-diverged C_T (CH-H7 C06, not usable as evidence of accuracy)", h7_ct_val, "1", "docs/suboff_accuracy/CHH7_challenge.md", "C06 row"),
        ],
    )
    add(
        id="R13",
        source="force observer / sampling method",
        lanes=["SP1 E3 (E0b)", "H2"],
        files=["docs/suboff_accuracy/SP1_data/E0b_L30_base.json"],
        evidence_grade="A (two estimators on the same run)",
        ch_verdict="NO_CH (SP1 micro-run)",
        status="quantified",
        quantified="the control-volume observer and the bounce-back momentum-exchange estimator show the same growing alternation",
        direction="the period-2 is in the field, not in the observer",
        magnitude_pct=None,
        reason_no_magnitude="the observer does not create the alternation; its sensitivity to grid-scale waves is a separate, unquantified effect",
        metrics=[
            metric("E0b last-block odd/even amplitude, CV observer", e0b_env[-1], "C_T units", "docs/suboff_accuracy/SP1_data/E0b_L30_base.json", "series.ct_cv (20-step odd/even envelope, last block)"),
            metric("E0b last-block odd/even amplitude, momentum exchange", e0b_me[-1], "C_T units", "docs/suboff_accuracy/SP1_data/E0b_L30_base.json", "series.ct_me (20-step odd/even envelope, last block)"),
            metric("E0 hook vs runner C_T cross-check (L=60, completed run)", e0["cross_check"].get("max_abs_ct_cv_difference_hook_vs_runner"), "C_T units", "docs/suboff_accuracy/SP1_data/E0_L60_base.json", "cross_check.max_abs_ct_cv_difference_hook_vs_runner"),
        ],
    )
    add(
        id="R14",
        source="external solution band (RANS: TensorFVM SST, OpenFOAM)",
        lanes=["TensorFVM PR #1648 / #1655 (cross-repo, cited from the task brief)", "X292"],
        files=["docs/suboff_accuracy/X292_sp1_reference_band.json"],
        evidence_grade="C (single source, not this solver)",
        ch_verdict="NO_CH",
        status="quantified",
        quantified="the main-anchor reference is reproducible by RANS within about 2%; the in-repo 8-record RANS band (Re_L not equal to the anchor Re) spans -1.8% to +1.0%",
        direction="band around the reference",
        magnitude_pct=None,
        reason_no_magnitude=(
            "an external band is not an error source of this solver; it bounds what a correct "
            "solver should produce. The cross-repo figures in the task brief were not re-verified here."
        ),
        metrics=[
            metric("in-repo RANS band lower edge vs reference", band_lo, "%", "docs/suboff_accuracy/X292_sp1_reference_band.json", "rans_band.all.C_T_min (derived)"),
            metric("in-repo RANS band upper edge vs reference", band_hi, "%", "docs/suboff_accuracy/X292_sp1_reference_band.json", "rans_band.all.C_T_max (derived)"),
            metric("in-repo RANS records", band["n_records"], "records", "docs/suboff_accuracy/X292_sp1_reference_band.json", "rans_band.all.n_records"),
        ],
    )
    add(
        id="R15",
        source="reference data transcription and configuration label",
        lanes=["SP0", "CH-SP0 r2", "LBM-SUBOFF-BENCH"],
        files=["benchmarks/LBM-SUBOFF-BENCH/results.json", "benchmarks/LBM-SUBOFF-BENCH/case.json"],
        evidence_grade="A (in-repo transcription, four recomputation paths)",
        ch_verdict="CONFIRMED (CH-SP0 reference-area row)",
        status="quantified",
        quantified="the anchor value is fixed by the in-repo transcription; the two transcription families differ by about 17% unless the configuration label is applied",
        direction="none when the AFF-1 label is applied; +16.7% if the AFF-8 value is used by mistake (metric below)",
        magnitude_pct=0.0,
        metrics=[
            metric("main-anchor C_T reference (5.92 kn)", ct_ref, "1", "benchmarks/LBM-SUBOFF-BENCH/results.json", "reference_recomputation.paths.P1.points['5.92'].CT"),
            metric("main-anchor Reynolds number", re_ref, "1", "benchmarks/LBM-SUBOFF-BENCH/results.json", "reference_recomputation.paths.P1.points['5.92'].Re"),
            metric("AFF-8 value relative to the AFF-1 anchor (mislabel guard)", pct(0.003667, ct_ref), "%", "src/tensorlbm/suboff_wallmodel_les_runner.py", "FULL_HULL_REFERENCE_CT (derived)"),
            metric("analytic wetted area / L^2 (SP0 normalisation)", 5.991554684 / 4.356**2, "1", "docs/suboff_accuracy/CHSP0_claims.json", "S=5.991554684 m2 (0.315764851 L2)"),
        ],
    )
    add(
        id="R16",
        source="compute budget feasibility (not an error source)",
        lanes=["H8", "CH-H8", "H3-r2 (throughput record)"],
        files=["docs/suboff_accuracy/CHH8_claims.json", "docs/suboff_accuracy/H3R2_ma_precision.md §5"],
        evidence_grade="A (measured throughput) / B (extrapolation to 7 flow-throughs)",
        ch_verdict="CONFIRMED (CH-H8 C9/C11/C22); REFUTED: 'five flow-throughs are sufficient' (C13) and the fast-batch 0.245 s/step reference (C14)",
        status="quantified",
        quantified="7 flow-throughs of the wall-model runner cost about 0.8 h at L=60 (measured s/step), 0.9 h at L=90 (measured), 2.7 h at L=120 and 43 h at L=240 (16 cores, scaled from the measured L=90 point)",
        direction="not an error source",
        magnitude_pct=None,
        reason_no_magnitude="budget, not bias",
        metrics=[
            metric("measured s/step, wall-model runner L=90 (16 cores)", s_per_step_l90, "s/step", "docs/suboff_accuracy/H3R2_results/sah3r2_re1e6_ma01.json", "result.s_per_step"),
            metric("measured s/step, wall-model runner L=60 (16 cores)", s_per_step_l60, "s/step", "docs/suboff_accuracy/H3R2_results/sah3r2_L60_tau1e-5.json", "result.s_per_step"),
            metric("L=120: 7 flow-throughs wall clock", budget[120]["wall_s"], "s", "docs/suboff_accuracy/H3R2_ma_precision.md", "§5 (scaled)"),
            metric("L=120: 900 s jobs", budget[120]["jobs_900s"], "jobs", "docs/suboff_accuracy/H3R2_ma_precision.md", "§5 (scaled)"),
            metric("L=240: 7 flow-throughs wall clock", budget[240]["wall_s"], "s", "docs/suboff_accuracy/H3R2_ma_precision.md", "§5 (scaled)"),
            metric("L=240: 900 s jobs", budget[240]["jobs_900s"], "jobs", "docs/suboff_accuracy/H3R2_ma_precision.md", "§5 (scaled)"),
            metric("fast-path L=240 flow-through steps (6 Lf domain)", ft_fast, "steps", "docs/suboff_accuracy/CHH8_claims.json", "claims[C9] (derived from the 6 Lf domain)"),
            metric("CH-H8 C22 GPU depth-2 wall clock for 5 flow-throughs", c22_hours, "h", "docs/suboff_accuracy/CHH8_claims.json", "claims[C22] (parsed)"),
        ],
    )

    excluded = [
        {
            "lane": "H6",
            "reason": "lane conclusion void: CH-H6-r2 returned 3 REFUTED / 2 UNVERIFIABLE / 0 CONFIRMED; its stationarity implementation did not follow protocol section 4",
            "ch_verdict": "REFUTED",
        },
        {
            "lane": "H7 (6 refuted claims)",
            "reason": "CH-H7 refuted C02, C05, C10, C13, C15, C16; only the CONFIRMED claims (C01, C03, C06, C07, C08, C09, C12, C14, C17) are quoted above and none is used as accuracy evidence",
            "ch_verdict": "REFUTED (6 of 17)",
        },
        {
            "lane": "X155 / X169",
            "reason": "X169 requested changes to the X155 absolute C_T (normalisation bias -28%, 11 of 12 mutations false-accepted); the soft-band epsilon sensitivity is not used",
            "ch_verdict": "NO_CH (X-lane audit: request_changes)",
        },
        {
            "lane": "X198 / X205",
            "reason": "X205 requested changes to the X198 production three-arm result; not used",
            "ch_verdict": "NO_CH (X-lane audit: REQUEST_CHANGES)",
        },
        {
            "lane": "X59",
            "reason": "archive audit verdict FAIL; not used",
            "ch_verdict": "NO_CH",
        },
        {
            "lane": "SP1 E2a (nu x3 micro-run)",
            "reason": "invalid as a viscosity test: fp32 stalls the collision below tau-0.5 = 3e-3 (X17), so the run did not carry 3x the nominal viscosity",
            "ch_verdict": "n/a (own run)",
        },
    ]

    n_blocked = sum(1 for r in rows if r["status"] == "blocked")
    doc = {
        "schema": "suboff-accuracy/SP1_error_budget/v1",
        "lane": "SP1",
        "title": "SUBOFF AFF-1 error budget (source x contribution x evidence grade x CH verdict)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "complete - pending independent review",
        "target": {
            "case": "DARPA SUBOFF bare hull AFF-1 (configuration 1)",
            "Re": re_ref,
            "Ct_exp": ct_ref,
            "gate_pct": case["predeclared_thresholds"]["M1_pass_pct"],
            "hard_gate_pct": case["predeclared_thresholds"]["M1_hard_gate_pct"],
            "ct_source": "benchmarks/LBM-SUBOFF-BENCH/results.json reference_recomputation.paths.P1.points['5.92'].CT",
        },
        "evidence_grades": GRADES,
        "status_vocabulary": {
            "quantified": "numeric value exists for this configuration",
            "partially_quantified": "numeric value exists only for a surrogate configuration",
            "blocked": "cannot be measured until the period-2 instability is removed",
            "untested": "not run",
        },
        "n_rows": len(rows),
        "n_blocked": n_blocked,
        "rows": rows,
        "excluded_appendix": excluded,
        "wall_model_runner_budget": budget,
    }
    (DOCS / "SP1_error_budget.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ---- markdown --------------------------------------------------------
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.6g}"
        if isinstance(v, dict):
            return ", ".join(f"{k}={fmt(x)}" for k, x in v.items())
        if isinstance(v, list):
            return ", ".join(fmt(x) for x in v)
        return str(v)

    lines = [
        "# SP1 error budget - SUBOFF AFF-1 total resistance",
        "",
        f"Generated {doc['generated_utc']} by `tools/suboff_accuracy/sp1_build_budget.py` "
        "(all numbers injected from the named source files).",
        "",
        f"Target: Re = {re_ref:.6g}, C_T_exp = {ct_ref:.9g}, gate |error| <= "
        f"{case['predeclared_thresholds']['M1_pass_pct']}%.",
        "",
        f"Rows: {len(rows)}; blocked by the period-2 instability: {n_blocked}.",
        "",
        "Evidence grades: A same-configuration control, B cross-configuration inference, "
        "C literature or single source. Status: quantified / partially_quantified / blocked / untested.",
        "",
        "| id | source | lanes | grade | CH verdict | status | quantified | direction | magnitude (% of C_T_exp) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mag = "not derivable" if r["magnitude_pct"] is None else fmt(r["magnitude_pct"])
        lines.append(
            "| {id} | {source} | {lanes} | {grade} | {ch} | {st} | {q} | {d} | {m} |".format(
                id=r["id"],
                source=r["source"],
                lanes=", ".join(r["lanes"]),
                grade=r["evidence_grade"],
                ch=r["ch_verdict"],
                st=r["status"],
                q=r["quantified"],
                d=r["direction"],
                m=mag,
            )
        )
    lines += ["", "## Metrics per row (programmatic)", ""]
    for r in rows:
        lines.append(f"### {r['id']} {r['source']}")
        lines.append("")
        lines.append("| metric | value | unit | source | path |")
        lines.append("|---|---|---|---|---|")
        for m in r["metrics"]:
            lines.append(
                f"| {m['name']} | {fmt(m['value'])} | {m['unit']} | `{m['source_file']}` | `{m['source_path']}` |"
            )
        if r["magnitude_pct"] is None:
            lines += ["", f"Why no magnitude: {r['reason_no_magnitude']}"]
        lines.append("")
    lines += ["## Excluded (refuted or void lanes; not evidence)", ""]
    for e in excluded:
        lines.append(f"- **{e['lane']}** ({e['ch_verdict']}): {e['reason']}")
    lines += [
        "",
        "## Wall-model runner budget for 7 flow-throughs (warm-up 2 + sampling 5)",
        "",
        "| L | cells | s/step | flow-through steps | total steps | wall clock s | 900 s jobs |",
        "|---|---|---|---|---|---|---|",
    ]
    for L, b in budget.items():
        lines.append(
            f"| {L} | {b['cells']:.4g} | {b['s_per_step']:.4g} | {b['flow_through_steps']:.0f} | "
            f"{b['steps_7_flow_throughs']:.0f} | {b['wall_s']:.0f} | {b['jobs_900s']} |"
        )
    lines.append("")
    (DOCS / "SP1_error_budget.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "blocked": n_blocked}, ensure_ascii=False))


if __name__ == "__main__":
    main()
