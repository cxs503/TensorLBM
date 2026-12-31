#!/usr/bin/env python3
"""SP1 pre-registration builder (written before any confirmation run).

Writes ``docs/suboff_accuracy/SP1_prereg.json``.  The blackboard copy is a
byte-identical file copy made outside the repository.  Every reference number
is read from the in-repo transcriptions
(``src/tensorlbm/suboff_reference_data.py`` via
``examples/suboff_experimental_resistance.py`` and
``benchmarks/LBM-SUBOFF-BENCH/case.json`` / ``results.json``); nothing is typed
in by hand.

Usage::

    python3 tools/suboff_accuracy/sp1_build_prereg.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.suboff_reference_data import (  # noqa: E402
    SUBOFF_TOW_TANK_RESISTANCE_TABLE14,
)

RHO = 1000.0
S_CASE = 5.998
S_ANALYTIC = 5.991554684
L_M = 4.356


def main() -> None:
    case = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text(encoding="utf-8"))
    results = json.loads(
        (ROOT / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text(encoding="utf-8")
    )
    point = next(
        p
        for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if p.hull_type == "bare_hull" and abs(p.speed_knots - 5.92) < 0.02
    )
    q = 0.5 * RHO * point.speed_mps**2
    ct_case = point.resistance_n / (q * S_CASE)
    ct_analytic = point.resistance_n / (q * S_ANALYTIC)
    ct_bench = results["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["CT"]
    re_bench = results["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["Re"]
    beta = case["grids"]["G1"]["blockage_beta"]
    blockage_factor = 1.0 / (1.0 - beta) ** 2
    u_in = case["solver_config"]["lattice_speed"]
    L_gate = 60
    ft_gate = 2 * L_gate / u_in
    steps_gate = int(2 * ft_gate)
    # predicted intervals (raw C_T, no blockage correction, benchmark domain)
    band_lo, band_hi = 0.0030, 0.0032  # protocol section 1 literature band
    pred_lo = band_lo / blockage_factor
    pred_hi = band_hi
    beta_small = 0.02
    factor_small = 1.0 / (1.0 - beta_small) ** 2
    pred_large_domain_lo = band_lo / factor_small
    pred_large_domain_hi = band_hi * 1.03

    doc = {
        "schema": "suboff-accuracy/SP1_prereg/v1",
        "lane": "SP1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "written_before": "any stability-fix run and any confirmation run",
        "hypothesis": (
            "The period-2 (Nyquist) instability of the SUBOFF wall-model LES runner is a "
            "boundary-driven grid-scale mode: it is pumped by the far-field boundary treatment "
            "(non-equilibrium extrapolation on all six faces, applied twice per step, no sponge "
            "on the inlet face), it is seeded by the start-up discontinuity and by fp32 collision "
            "round-off, and it is not damped by the kernel because the viscous damping of a "
            "Nyquist mode at tau-0.5 ~ 1e-5 is 3e-5 to 1e-4 per step. The hull staircase, the "
            "collision kernel's ghost-moment rates and the force observer are not the cause. "
            "Therefore, in fp64 with an absorbing inlet (sponge on x-) and a single far-field "
            "application per step, the field's Nyquist amplitude stops growing and the stability "
            "gate is met at L=60 for at least two flow-through times."
        ),
        "predicted_sign": (
            "late-window growth rate of the Nyquist mode amplitude: <= 0 per step in the fix arm "
            "(A1), > 0 in the as-is fp64 control (B0); the fp32 as-is control (B2) grows fastest"
        ),
        "predicted_magnitude": {
            "fix_arm_A1": {
                "dke_odd_even_rel": "< 1e-3 (stability gate)",
                "late_growth_rate_per_step": "<= 0",
            },
            "control_B0_fp64": {
                "late_growth_rate_per_step": "0.005 to 0.05 (measured range at L=30 fp32: "
                "0.011 in the channel, 0.044 for the force alternation)",
            },
            "control_B2_fp32": {
                "late_growth_rate_per_step": ">= the fp64 control rate (larger round-off seed)",
            },
            "steps": steps_gate,
            "flow_throughs": 2.0,
        },
        "distinguishing_experiment": (
            "Three arms at L=60, resolved Re = 1e5, wall viscosity at the main anchor, fp64 "
            "unless stated, 4000 steps (2 flow-throughs): B0 as-is; A1 fix (sponge on all six "
            "faces incl. x-, far-field BC applied once per step before the sponge); B2 as-is in "
            "fp32. The field-level diagnostics of tools/suboff_accuracy/sp1_micro.py (block-wise "
            "Nyquist amplitude maps, dKE odd/even, sign-flip rate) separate the boundary pump "
            "from the fp32 seed and from the hull geometry: A1 vs B0 tests the boundary pump, "
            "B0 vs B2 tests the fp32 seed. Without the hull (channel geometry) the mode must "
            "still grow in the as-is arms (already observed at L=30 in fp32)."
        ),
        "falsification_condition": (
            "The hypothesis is falsified if, in arm A1, the late-window Nyquist mode growth "
            "rate is >= 0.002 per step or the dKE odd/even relative value is >= 1e-3 at any "
            "time after step 1000; or if arm B0 shows no growth (< 0.002 per step) while A1 "
            "does; in that case the pump is neither the boundary treatment nor the fp32 seed "
            "and the kernel/limiter/solid-interior path must be examined."
        ),
        "planned_runs": [
            {
                "prefix": "sasp1_b0_fp64",
                "arm": "B0 control, fp64, as-is",
                "L": L_gate,
                "steps": steps_gate,
                "jobs": "2 x 2000 steps with checkpoint/resume, <= 900 s each",
                "cores": 16,
                "expected_wall_clock_s": "2 x (2000 x 0.21) = 2 x 420 plus setup",
                "returns": "SP1 micro JSON: per-step series, block-wise Nyquist maps, gate readings",
            },
            {
                "prefix": "sasp1_a1_fix_fp64",
                "arm": "A1 fix (inlet sponge + single far-field application), fp64",
                "L": L_gate,
                "steps": steps_gate,
                "jobs": "2 x 2000 steps with checkpoint/resume",
                "cores": 16,
                "expected_wall_clock_s": "as B0",
                "returns": "same",
            },
            {
                "prefix": "sasp1_b2_fp32",
                "arm": "B2 control, fp32, as-is",
                "L": L_gate,
                "steps": steps_gate,
                "jobs": "2 x 2000 steps with checkpoint/resume",
                "cores": 16,
                "expected_wall_clock_s": "as B0",
                "returns": "same",
            },
        ],
        "stability_gate": {
            "where": "L=60 (or the smallest reproducing scale), full window and late half",
            "criteria": [
                "dKE odd/even relative value < 1e-3 (|mean(KE_odd) - mean(KE_even)| / mean KE)",
                "Nyquist component not significant: RMS amplitude < 1e-3 of the series scale and "
                "Nyquist bin power < 3 x the strongest other bin",
                "both criteria hold continuously for >= 2 flow-through times",
            ],
            "supporting": "amplitude-weighted per-cell sign-flip rate over Nyquist-active cells < 0.25",
            "thresholds_source": "tools/suboff_accuracy/sp1_period2.py GATE_* constants (predeclared)",
        },
        "stationarity_criteria": (
            "protocol section 4: warm-up >= 2 flow-throughs, sampling window >= 20% of the steps; "
            "two-half mean difference <= 2%, linear trend <= 1%, CI95 by flow-through blocks "
            "(>= 8 blocks) <= 1%; plus the stability gate above"
        ),
        "confirmation_run": {
            "status": "gated: may only start after the stability gate is met at L=60",
            "configuration": {
                "precision": "fp64 (fp32 cannot represent tau-0.5 below 3e-3; X17)",
                "L": 90,
                "grid": "180 x 90 x 90 (benchmark domain, blockage beta = 11.67%)",
                "resolved_reynolds": case["solver_config"]["resolved_reynolds"],
                "wall_viscosity": "physical value at the main anchor (u_in * L / Re)",
                "lattice_speed": u_in,
                "collision_kernel": "bgk_smag",
                "wall": "reichardt + wall_model_slip, marine_bounce",
                "ct_normalization": "analytic bare-hull wetted area; raw C_T, no blockage correction",
            },
            "blind_prediction": {
                "metric": "raw post-warm-up mean C_T (control-volume observer), main anchor",
                "interval": [pred_lo, pred_hi],
                "interval_rel_pct": [(pred_lo / ct_bench - 1) * 100, (pred_hi / ct_bench - 1) * 100],
                "basis": (
                    "unbounded-domain C_T in the literature band 0.0030 to 0.0032 (protocol "
                    "section 1) divided by the repo blockage factor 1/(1-beta)^2 = "
                    f"{blockage_factor:.4f} for the lower edge, and no blockage effect for the "
                    "upper edge; the simple blockage model is unvalidated (H4 never ran)"
                ),
                "enlarged_domain_interval": [pred_large_domain_lo, pred_large_domain_hi],
                "enlarged_domain_basis": (
                    "lateral domain wide enough for beta = 2% (correction factor "
                    f"{factor_small:.4f}), upper edge +3% for the remaining discretisation and "
                    "wall-model errors"
                ),
                "gate_pct": case["predeclared_thresholds"]["M1_pass_pct"],
                "prediction": "the 5% gate is expected to FAIL on the raw value at the benchmark domain",
            },
            "falsification_condition": (
                "a stationary run whose C_T falls outside the predicted interval falsifies the "
                "budget: at least one error source of >= 5% is missing or mis-sized. Candidates "
                "in order of the size of their known effects: R05 wall-model viscosity floor "
                "(known +244% at nu_floor=1e-3), R10 blockage model, R08 staircase geometry "
                "(voxel area +37%), R04 under-resolution (hull diameter 10.5 cells at L=90), "
                "R09 near-cancellation amplification, R02 CI95 under-coverage."
            ),
        },
        "reference_values": {
            "source_1": "src/tensorlbm/suboff_reference_data.py (used by examples/suboff_experimental_resistance.py)",
            "source_1_point": {
                "speed_knots": point.speed_knots,
                "speed_mps": point.speed_mps,
                "resistance_n": point.resistance_n,
                "configuration": point.configuration,
                "citation": point.source_citation,
            },
            "ct_from_source_1_wsa_5p998": ct_case,
            "ct_from_source_1_analytic_area": ct_analytic,
            "source_2": "benchmarks/LBM-SUBOFF-BENCH/results.json reference_recomputation.paths.P1.points['5.92']",
            "ct_source_2": ct_bench,
            "re_source_2": re_bench,
            "source_1_vs_source_2_rel_pct": (ct_case / ct_bench - 1) * 100,
            "area_convention_shift_pct": (ct_analytic / ct_case - 1) * 100,
            "blockage_beta": beta,
            "blockage_factor": blockage_factor,
        },
        "dedup_check": {
            "file": "blackboard HYPOTHESES.jsonl (grep -i period-2|period2|checkerboard|nyquist)",
            "matches": "X50 (hypothesis: rest initialisation removes the solid-interior period-2 "
            "force transient; falsified at its preregistered magnitude), X168 (update), CH-H3 (audit)",
            "non_audit_registrations_in_cluster": 1,
            "rule": "protocol section 0: a new hypothesis needs fewer than 3 non-audit "
            "registrations in the same cluster",
            "outcome": "allowed (1 < 3); the SP1 hypothesis differs from X50 (initialisation) "
            "and from the eight formal lanes (which do not cover the boundary treatment as the pump)",
        },
    }
    out = ROOT / "docs" / "suboff_accuracy" / "SP1_prereg.json"
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "written": str(out.relative_to(ROOT)),
                "ct_case": ct_case,
                "ct_bench": ct_bench,
                "interval": [pred_lo, pred_hi],
            }
        )
    )


if __name__ == "__main__":
    main()
