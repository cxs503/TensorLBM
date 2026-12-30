"""Build the machine-readable CH-H5 claim adjudication from raw artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.suboff_accuracy.chh5_recompute import recompute_run


def _relative_difference(independent: float | None, original: float | None) -> float | None:
    if independent is None or original in (None, 0.0):
        return None
    return (independent - original) / original


def build_claims(results_dir: Path, recompute_path: Path) -> dict:
    recompute = json.loads(recompute_path.read_text(encoding="utf-8"))
    fit = json.loads((results_dir.parent / "H5R2_fit.json").read_text(encoding="utf-8"))
    original_points = {int(point["L"]): point for point in fit["re1e3_fit"]["points"]}
    micro_path = results_dir.parent / "CHH5_k5_micro.json"
    micro = json.loads(micro_path.read_text(encoding="utf-8")) if micro_path.exists() else None
    queue_path = results_dir.parent / "CHH5_queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else None

    k1_runs = []
    for length in (60, 90, 120):
        for wall in ("stair", "bfl"):
            name = f"sah5r2_re1e3_L{length:03d}_{wall}.json"
            run = recompute["runs"][name]
            reported = run["stationarity_reported"]
            independent = run["stationarity"]
            k1_runs.append(
                {
                    "run": name,
                    "L": length,
                    "wall": wall,
                    "C_T": {"original": run["C_T_reported"], "independent": run["C_T"], "relative_difference": run["C_T_relative_difference"]},
                    "half_window_pct": {
                        "original": reported["half_window_mean_difference_pct"],
                        "independent": independent["half_window_mean_difference_pct"],
                        "relative_difference": _relative_difference(independent["half_window_mean_difference_pct"], reported["half_window_mean_difference_pct"]),
                    },
                    "linear_trend_pct": {
                        "original": reported["linear_trend_pct"],
                        "independent": independent["linear_trend_pct"],
                        "relative_difference": _relative_difference(independent["linear_trend_pct"], reported["linear_trend_pct"]),
                    },
                    "ci95_pct": {
                        "original": reported["ci95_half_width_pct"],
                        "independent": independent["ci95_half_width_pct"],
                        "relative_difference": _relative_difference(independent["ci95_half_width_pct"], reported["ci95_half_width_pct"]),
                    },
                    "stationary": independent["stationary"],
                    "sampling_contract": run["sampling_contract"],
                    "evidence": f"docs/suboff_accuracy/H5R2_results/{name}",
                }
            )

    k2_points = []
    for point in recompute["points"]:
        length = int(point["L"])
        original = original_points[length]
        k2_points.append(
            {
                "L": length,
                "C_T_stair": {"original": original["C_T_stair"], "independent": point["C_T_stair"], "relative_difference": _relative_difference(point["C_T_stair"], original["C_T_stair"])},
                "C_T_BFL": {"original": original["C_T_BFL"], "independent": point["C_T_BFL"], "relative_difference": _relative_difference(point["C_T_BFL"], original["C_T_BFL"])},
                "delta_pct": {"original": original["delta_rel"] * 100.0, "independent": point["delta_rel"] * 100.0, "relative_difference": _relative_difference(point["delta_rel"], original["delta_rel"])},
                "signed_delta_pct": {"original": original["delta_signed_rel"] * 100.0, "independent": point["delta_signed_rel"] * 100.0, "relative_difference": _relative_difference(point["delta_signed_rel"], original["delta_signed_rel"])},
            }
        )

    free = recompute["fits"]["free_loglog"]
    original_fit = fit["re1e3_fit"]
    k3 = {
        "verdict": "REFUTED",
        "verdict_scope": "The numerical slope and R-squared are confirmed, but the inference 'therefore no finite critical L' is not supported and is refuted as stated. The separate statement that the measured 2% gate is already satisfied is confirmed.",
        "original": {
            "slope": original_fit["slope"],
            "r_squared": original_fit["r_squared"],
            "slope_ci95": original_fit["slope_ci95"],
            "critical_L_at_2pct": original_fit["critical_L_at_2pct"],
        },
        "independent": {
            "slope": free["slope"],
            "r_squared": free["r_squared"],
            "slope_ci95": free["slope_ci95"],
            "residuals_relative_pct": free["residuals_relative_pct"],
            "critical_L_at_2pct": free["critical_L_at_2pct"],
            "leave_one_out": free["leave_one_out"],
            "leave_one_out_slope_interval": free["leave_one_out_slope_interval"],
            "leave_one_out_critical_L_interval": free["leave_one_out_critical_L_interval"],
        },
        "relative_difference": {
            "slope": _relative_difference(free["slope"], original_fit["slope"]),
            "r_squared": _relative_difference(free["r_squared"], original_fit["r_squared"]),
        },
        "alternative_models": {
            "linear_delta": recompute["fits"]["linear_delta"],
            "intercept_power": recompute["fits"]["intercept_power"],
        },
        "method": "Independent natural-log OLS, residual reconstruction, Student-t slope interval, leave-one-out refits, linear Delta(L), and profiled Delta=a+b(L/L0)^p.",
        "evidence": ["docs/suboff_accuracy/CHH5_recompute.json", "docs/suboff_accuracy/H5R2_fit.json"],
    }

    k4 = {"verdict": "CONFIRMED", "rows": [], "caveat": "The 3% Cb check passes arithmetically, but common-mask Cb error cannot by itself explain the paired stair/BFL drag difference."}
    for length in (60, 90, 120):
        row = recompute["geometry"][str(length)]
        original = original_points[length]
        k4["rows"].append(
            {
                "L": length,
                "voxel_cb": row["voxel_cb"],
                "analytic_cb": row["analytic_cb"],
                "difference_pct": {"original": row["reported_relative_difference"], "independent": row["relative_difference"] * 100.0, "relative_difference": _relative_difference(row["relative_difference"] * 100.0, row["reported_relative_difference"])},
                "within_3pct": row["within_3pct"],
                "delta_pct": original["delta_rel"] * 100.0,
                "delta_over_cb_error": original["delta_rel"] / row["relative_difference"],
            }
        )
    k4["method"] = "Recompute |Cb_voxel-Cb_analytic|/Cb_analytic directly from committed geometry metadata; compare with paired Delta(L)."
    k4["evidence"] = ["docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L060_stair.json", "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L090_stair.json", "docs/suboff_accuracy/H5R2_results/sah5r2_re1e3_L120_stair.json"]

    k5 = {
        "verdict": "UNVERIFIABLE",
        "status": "identity_and_micro_supported_production_L_unverified",
        "claim": "L=120 z=0 half-domain with 2 F_upper - F_center equals full-domain force.",
        "identity_argument": "If the initial field, geometry, boundary conditions, and collision/streaming operators are exactly mirror-symmetric in z, the lower half mirrors the upper half. The upper control-volume sum U includes the centre layer C once; the full sum is U+U-C=2U-C. The implemented reconstruction is therefore algebraically exact under those assumptions.",
        "limitations": [
            "The identity assumes exact z-mirror symmetry of the discrete state and operators.",
            "Floating-point reduction order and half-domain boundary updates can break bitwise equality.",
            "BFL link filtering and interpolation must also be mirror-symmetric.",
            "A short smoke checks implementation consistency but does not establish production-L stationarity or absolute-force accuracy.",
            "Both L=120 arms use the same reconstruction, so a common bias may cancel in Delta but not in absolute C_T."
        ],
        "micro_check": micro,
        "evidence": ["tools/suboff_accuracy/h5r2_cbackend.py", "tools/suboff_accuracy/h5r2_runner.py", "docs/suboff_accuracy/H5R2_plan.md", "docs/suboff_accuracy/CHH5_k5_micro.json"],
    }

    variant_names = [
        "sah5r2_re1e3_L060_bfl_prewall_invalid.json",
        "sah5r2_re1e3_L060_stair_even.json",
        "sah5r2_re1e3_L060_stair_python.json",
        "sah5r2_re1e3_L120_stair_partial_invalid.json",
        "sah5r2_re1e5_L090_stair_diverged_invalid.json",
    ]
    variants = {name: recompute_run(results_dir / name) for name in variant_names}
    even = variants["sah5r2_re1e3_L060_stair_even.json"]
    python = variants["sah5r2_re1e3_L060_stair_python.json"]
    final = recompute["runs"]["sah5r2_re1e3_L060_stair.json"]
    partial = variants["sah5r2_re1e3_L120_stair_partial_invalid.json"]
    final120 = recompute["runs"]["sah5r2_re1e3_L120_stair.json"]
    k6 = {
        "verdict": "CONFIRMED",
        "rows": [
            {
                "artifact": "sah5r2_re1e3_L060_bfl_prewall_invalid.json",
                "reported_conclusion": "Pre-wall BFL observation omitted momentum transfer and produced a spurious negative C_T; artifact excluded.",
                "independent": {"C_T": variants["sah5r2_re1e3_L060_bfl_prewall_invalid.json"]["C_T"], "statistical_stationary": variants["sah5r2_re1e3_L060_bfl_prewall_invalid.json"]["stationarity"]["stationary"], "physically_valid": False},
                "assessment": "Confirmed: statistical stationarity does not make a negative drag artifact physically valid.",
            },
            {
                "artifact": "sah5r2_re1e3_L060_stair_even.json",
                "reported_conclusion": "Even-grid C result was canonical before the odd-grid refinement.",
                "independent": {"C_T": even["C_T"], "relative_difference_to_final_odd_python": (even["C_T"] - final["C_T"]) / final["C_T"]},
                "assessment": "Confirmed as historical evidence only; it is not the final-grid canonical point.",
            },
            {
                "artifact": "sah5r2_re1e3_L060_stair_python.json",
                "reported_conclusion": "Python and C implementations agreed by about 0.085% on the even grid.",
                "independent": {"C_T": python["C_T"], "relative_difference_to_even_c": (python["C_T"] - even["C_T"]) / even["C_T"]},
                "assessment": "Confirmed for the even-grid pair. It does not isolate backend error for the final odd grid because grid parity changed at the same time.",
            },
            {
                "artifact": "sah5r2_re1e3_L120_stair_partial_invalid.json",
                "reported_conclusion": "Wall-budget partial run had only five blocks and was excluded.",
                "independent": {"C_T": partial["C_T"], "block_count": partial["stationarity"]["block_count"], "stationary": partial["stationarity"]["stationary"], "relative_difference_to_final": (partial["C_T"] - final120["C_T"]) / final120["C_T"]},
                "assessment": "Confirmed: low drift and CI do not override the eight-block requirement.",
            },
            {
                "artifact": "sah5r2_re1e5_L090_stair_diverged_invalid.json",
                "reported_conclusion": "High-Re stair arm diverged; no high-Re Delta or extrapolation was reported.",
                "independent": {"C_T": variants["sah5r2_re1e5_L090_stair_diverged_invalid.json"]["C_T"], "finite": variants["sah5r2_re1e5_L090_stair_diverged_invalid.json"]["stationarity"]["finite"], "stationary": False},
                "assessment": "Confirmed: nonfinite raw forces fail closed.",
            },
        ],
        "method": "Independent raw-sample stationarity recomputation and direct artifact comparisons; no H5-r2 analysis import.",
        "evidence": [f"docs/suboff_accuracy/H5R2_results/{name}" for name in variant_names],
    }

    refutations = [
        {
            "id": "R-K5",
            "target": "K5",
            "result": "Identity is algebraically valid only under exact mirror symmetry. Independent L=20/40-step full/half checks agree within 0.000312% (stair) and 0.001560% (BFL), but production-L=120 equivalence remains UNVERIFIABLE without a full-domain production check.",
            "status": "partial",
        },
        {
            "id": "R-K3",
            "target": "K3",
            "result": "Free log-log residuals reach -44.7% to +175.6%; leave-one-out slopes span [-3.409, +5.716], and omitting L=60 gives a finite critical L=89.37. Linear and intercept-power models give no positive crossing. The no-finite-critical-L inference is model-dependent and not established.",
            "status": "complete",
        },
        {
            "id": "R-gates-windows",
            "target": "K1/K2",
            "result": "All six runs remain stationary when half-window and CI95 gates are relaxed to 5%. Full, half, and 75% force windows change Delta by less than 0.0005 percentage points. K1/K2 are stable to these checks.",
            "status": "complete",
        },
        {
            "id": "R-K4",
            "target": "K4",
            "result": "Cb errors do not track Delta: L=90 has the smallest Cb error (2.164%) but the largest Delta (1.953%); L=60 has 2.414% Cb error but only 0.192% Delta. Both arms share the same voxel mask, so common volume error cannot explain the paired wall-treatment difference.",
            "status": "complete",
        },
    ]

    sp1_inputs = [
        {"item": "Re=1e3 stair/BFL sensitivity at L=60/90/120", "evidence_grade": "A", "value_pct": [point["delta_rel"] * 100.0 for point in recompute["points"]], "use": "Local same-configuration paired sensitivity only; do not treat as experimental error."},
        {"item": "Re=1e3 stationarity of six primary runs", "evidence_grade": "A", "value": "6/6 stationary", "use": "Supports internal reproducibility of the paired comparison."},
        {"item": "Geometry term at Re=1.1647e7", "evidence_grade": "B", "value": None, "use": "WITHHELD/unknown. Cross-Re extrapolation is not supported: the Re=1e5 spot check diverged, and boundary-layer resolution, effective viscosity, and wall-model sensitivity change with Re."},
        {"item": "Critical-L inference", "evidence_grade": "B", "value": None, "use": "Do not put a critical L in the error budget. Add L=180/240 and repeated seeds or longer windows, then fit predeclared monotone/constrained models."},
        {"item": "Half-domain absolute force at L=120", "evidence_grade": "B", "value": None, "use": "Carry as a systematic unknown until a production-L full-domain force check is available."},
        {"item": "Cb within 3% as drag validation", "evidence_grade": "C", "value": None, "use": "Insufficient alone. Add wetted-area, boundary-layer resolution, and paired force sensitivity checks."},
    ]

    return {
        "schema": "suboff-chh5-claims/v1",
        "lane": "CH-H5",
        "target_lane": "H5-r2",
        "target_commit": "9a605ed6b",
        "status": "recompute_complete_queue_blocked",
        "independence": "Independent raw-sample implementation; no import of H5-r2 analysis modules. Same merged runner is used only for the separate queue reproduction. Independent approval remains pending.",
        "claims": {
            "K1": {
                "verdict": "CONFIRMED",
                "summary": "All six primary runs satisfy the frozen stationarity triple and sampling contract; independent values reproduce the reported metrics to floating-point roundoff.",
                "runs": k1_runs,
                "method": "Complete non-overlapping flow-through block means; half-window drift; block-mean linear trend; Student-t 95% half-width; warmup and sample-fraction contract checks.",
                "evidence": ["docs/suboff_accuracy/CHH5_recompute.json", "docs/suboff_accuracy/H5R2_results/*.json"],
            },
            "K2": {"verdict": "CONFIRMED", "summary": "Independent Delta(L) and signed differences reproduce 0.192350%, 1.952520%, and +0.732299%/-0.732299%, including the L=120 sign flip.", "points": k2_points, "method": "Direct arithmetic on independently recomputed raw-force means.", "evidence": ["docs/suboff_accuracy/CHH5_recompute.json"]},
            "K3": k3,
            "K4": k4,
            "K5": k5,
            "K6": k6,
        },
        "reproduction": queue if queue is not None else {"status": "not_run", "acceptance": "absolute relative C_T difference <= 3x reported CI95 half-width", "runs": []},
        "refutation_attempts": refutations,
        "sp1_inputs": sp1_inputs,
        "notes": [
            "Verdicts are challenge conclusions, not independent approval.",
            "K3 is REFUTED as an inference while its slope/R-squared arithmetic is confirmed.",
            "Queue reproduction results will be appended without altering the preregistration."
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("docs/suboff_accuracy/H5R2_results"))
    parser.add_argument("--recompute", type=Path, default=Path("docs/suboff_accuracy/CHH5_recompute.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/CHH5_claims.json"))
    args = parser.parse_args()
    payload = build_claims(args.results_dir, args.recompute)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "verdicts": {key: value["verdict"] for key, value in payload["claims"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
