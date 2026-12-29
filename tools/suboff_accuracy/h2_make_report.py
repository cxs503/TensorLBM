#!/usr/bin/env python3
"""Aggregate H2 result bundles into a sanitized JSON/Markdown report and figures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CT_REF = 0.003142


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_results(root: Path) -> dict[str, dict[str, Any]]:
    results = {}
    for path in sorted(root.rglob("result.json")):
        try:
            obj = _load_json(path)
        except Exception:
            continue
        run_id = obj.get("run_id")
        if run_id and str(run_id).startswith("sah2_"):
            obj["_bundle_dir"] = str(path.parent)
            results[run_id] = obj
    return results


def load_status(root: Path) -> dict[str, dict[str, Any]]:
    status = {}
    if not root.exists():
        return status
    for path in sorted(root.glob("*.json")):
        try:
            obj = _load_json(path)
        except Exception:
            continue
        job_id = obj.get("job_id")
        if job_id:
            status[job_id] = obj
    return status


def _stationary(result: dict[str, Any]) -> bool:
    return bool(result.get("stationarity", {}).get("stationary", False))


def _ct(result: dict[str, Any] | None) -> float | None:
    if not result:
        return None
    value = result.get("C_T")
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _ratio(a: dict[str, Any] | None, b: dict[str, Any] | None) -> float | None:
    ca, cb = _ct(a), _ct(b)
    if ca is None or cb is None or ca == 0.0:
        return None
    return ca / cb


def _yplus(result: dict[str, Any] | None) -> dict[str, Any]:
    if not result:
        return {}
    return result.get("near_wall_diagnostics", {}).get("y_plus", {})


def _force_means(result: dict[str, Any] | None) -> dict[str, Any]:
    if not result:
        return {}
    return result.get("force_means", {})


def build_summary(results: dict[str, dict[str, Any]], status: dict[str, dict[str, Any]], archived: dict[str, Any] | None = None, force_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    ids = [
        "sah2_wm_nf2_L60",
        "sah2_wm_nf05_L60",
        "sah2_wm_nf1_L60",
        "sah2_wm_nf07_L60",
        "sah2_bb_nf1_L60",
        "sah2_bb_nf05_L60",
        "sah2_wm_nf05_L120",
        "sah2_wm_nf05_L60_long",
    ]
    rows = []
    for run_id in ids:
        r = results.get(run_id)
        if not r:
            continue
        s = r.get("stationarity", {})
        diag = r.get("near_wall_diagnostics", {})
        rows.append(
            {
                "run_id": run_id,
                "status": r.get("status"),
                "L": r.get("L"),
                "P": r.get("P"),
                "Re": r.get("Re"),
                "nu_floor": r.get("nu_floor"),
                "wall_treatment": r.get("wall_treatment"),
                "C_T": r.get("C_T"),
                "C_T_ref": CT_REF,
                "rel_err": r.get("rel_err"),
                "stationary": s.get("stationary"),
                "warmup_flow_throughs": s.get("warmup_flow_throughs"),
                "sample_window_flow_throughs": s.get("sample_window_flow_throughs"),
                "sample_window_fraction": s.get("sample_window_fraction_of_total"),
                "split_half_pct": s.get("split_half_mean_difference_pct"),
                "trend_pct": s.get("linear_trend_over_window_pct"),
                "ci95_pct": s.get("ci95_pct"),
                "block_count": s.get("block_count"),
                "yplus_mean": diag.get("y_plus", {}).get("mean"),
                "yplus_p50": diag.get("y_plus", {}).get("p50"),
                "yplus_p95": diag.get("y_plus", {}).get("p95"),
                "shear_negative_fraction": diag.get("near_wall_shear_x", {}).get("negative_fraction"),
                "shear_sign_changes": diag.get("near_wall_shear_x", {}).get("sign_changes"),
                "force_means": r.get("force_means"),
                "batch": r.get("batch", {}).get("class") if isinstance(r.get("batch"), dict) else r.get("batch"),
                "execution_mode": "shared_non_exclusive",
                "wall_s": r.get("wall_s"),
                "job_status": {
                    k: status.get(run_id, {}).get(k)
                    for k in ("job_id", "state", "rc", "waited_s", "wall_s")
                },
            }
        )

    wm2 = results.get("sah2_wm_nf2_L60")
    wm05 = results.get("sah2_wm_nf05_L60")
    wm1 = results.get("sah2_wm_nf1_L60")
    wm07 = results.get("sah2_wm_nf07_L60")
    bb1 = results.get("sah2_bb_nf1_L60")
    bb05 = results.get("sah2_bb_nf05_L60")
    l120 = results.get("sah2_wm_nf05_L120")
    long = results.get("sah2_wm_nf05_L60_long")
    wm_ratio = _ratio(wm05, wm2)
    wm_ratio_1 = _ratio(wm05, wm1)
    bb_ratio = _ratio(bb05, bb1)
    resolution_shift = _ratio(l120, wm05)
    window_ratio = _ratio(long, wm05)
    resolution_shift_pct = None if resolution_shift is None else abs(resolution_shift - 1.0) * 100.0
    window_drift_pct = None if window_ratio is None else abs(window_ratio - 1.0) * 100.0

    y0, y1 = _yplus(wm1), _yplus(wm05)
    yplus_change_pct = None
    if y0.get("mean") and y1.get("mean"):
        yplus_change_pct = abs(y1["mean"] / y0["mean"] - 1.0) * 100.0
    f0 = _force_means(wm1).get("momentum_exchange_tangential_x")
    f1 = _force_means(wm05).get("momentum_exchange_tangential_x")
    tangential_ratio = None if f0 in (None, 0.0) or f1 is None else f1 / f0

    c_signature = bool(
        wm_ratio is not None
        and _stationary(wm2)
        and _stationary(wm05)
        and _stationary(wm1)
        and wm_ratio > 10.0
        and bb_ratio is not None
        and bb_ratio < 2.0
        and yplus_change_pct is not None
        and yplus_change_pct < 5.0
        and tangential_ratio is not None
        and tangential_ratio > 10.0
    )
    b_evidence = bool(
        wm05 is not None
        and not _stationary(wm05)
        and long is not None
        and (not _stationary(long) or (window_drift_pct is not None and window_drift_pct > 5.0))
    )
    a_evidence = bool(
        l120 is not None
        and _stationary(l120)
        and wm05 is not None
        and ((not _stationary(wm05)) or (resolution_shift_pct is not None and resolution_shift_pct > 10.0))
    )
    supported = []
    if a_evidence:
        supported.append("a_underresolution_or_grid_viscosity_floor")
    if b_evidence:
        supported.append("b_statistical_nonstationarity")
    if c_signature:
        supported.append("c_wall_model_force_closure_coupling")

    stable_l60 = sorted(
        float(r["nu_floor"])
        for r in results.values()
        if r.get("L") == 60.0
        and r.get("wall_treatment") == "wall_model"
        and _stationary(r)
        and r.get("nu_floor") is not None
    )
    unstable_l60 = sorted(
        float(r["nu_floor"])
        for r in results.values()
        if r.get("L") == 60.0
        and r.get("wall_treatment") == "wall_model"
        and not _stationary(r)
        and r.get("nu_floor") is not None
    )
    floor = {
        "status": "withheld",
        "stable_l60_nu_floor": stable_l60,
        "unstable_l60_nu_floor": unstable_l60,
    }
    if stable_l60 and unstable_l60 and max(unstable_l60) < min(stable_l60):
        threshold = math.sqrt(max(unstable_l60) * min(stable_l60))
        nu60 = 0.06 * 60.0 / 1.2e7
        multiplier = threshold / nu60
        pred120 = multiplier * 0.06 * 120.0 / 1.2e7
        floor = {
            "status": "provisional",
            "threshold_l60": threshold,
            "relation": "nu_floor_min(L,Re) ~= multiplier * u_in * L / Re",
            "multiplier": multiplier,
            "equivalent_at_reference": f"nu_floor_min ~= {threshold:.3e} * (L/60) * (1.2e7/Re)",
            "independent_point": {
                "L": 120.0,
                "Re": 1.2e7,
                "nu_floor_run": 5e-4,
                "predicted_safe_floor": pred120,
                "prediction": "below provisional safe floor; instability or a >10% C_T shift would support the bound",
                "measured_C_T": _ct(l120),
                "measured_stationary": _stationary(l120) if l120 else None,
                "measured_shift_pct_vs_L60": resolution_shift_pct,
            },
        }

    return {
        "anchor": "LBM-SUBOFF-BENCH",
        "lane": "H2",
        "C_T_ref": CT_REF,
        "ct_normalization": "mean_total_x_force/(0.5*rho0*u_in^2*wetted_area_lu2)",
        "execution_mode": "shared_non_exclusive",
        "rows": rows,
        "archived_reanalysis": archived,
        "force_closure_audit": force_audit,
        "comparisons": {
            "wall_model_ratio_nf05_over_nf2": wm_ratio,
            "wall_model_ratio_nf05_over_nf1": wm_ratio_1,
            "pure_bounceback_ratio_nf05_over_nf1": bb_ratio,
            "resolution_ratio_L120_over_L60_nf05": resolution_shift,
            "resolution_shift_pct": resolution_shift_pct,
            "long_window_ratio_over_standard_nf05": window_ratio,
            "long_window_drift_pct": window_drift_pct,
            "yplus_mean_change_pct_nf05_vs_nf1": yplus_change_pct,
            "momentum_exchange_tangential_ratio_nf05_vs_nf1": tangential_ratio,
        },
        "mechanism": {
            "supported": supported,
            "primary_c_signature": c_signature,
            "b_evidence": b_evidence,
            "a_evidence": a_evidence,
            "disposition": "mixed" if len(supported) > 1 else (supported[0] if supported else "inconclusive"),
        },
        "nu_floor_bound": floor,
        "independent_review": "pending",
    }


def make_figures(summary: dict[str, Any], results: dict[str, dict[str, Any]], fig_dir: Path) -> list[dict[str, str]]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    rows = summary["rows"]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for wall, color, marker in (("wall_model", "tab:blue", "o"), ("pure_bounceback", "tab:orange", "s")):
        pts = [r for r in rows if r["wall_treatment"] == wall and r["C_T"] is not None]
        if not pts:
            continue
        xs = np.array([r["nu_floor"] for r in pts])
        ys = np.array([r["C_T"] for r in pts])
        cis = np.array([r["ci95_pct"] if r["ci95_pct"] is not None else 0.0 for r in pts]) / 100.0 * ys
        for r, x, y, ci in zip(pts, xs, ys, cis):
            if r["stationary"]:
                ax.errorbar(x, y, yerr=ci, fmt=marker, color=color, capsize=3)
            else:
                ax.plot(x, y, marker=marker, mfc="none", mec=color, ms=9)
                ax.annotate("not stationary", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.plot([], [], marker=marker, color=color, label=wall.replace("_", " "), linestyle="None")
    ax.set_xscale("log")
    ax.set_xlabel("viscosity floor (lattice units)")
    ax.set_ylabel("total-force C_T")
    ax.set_title("H2: viscosity-floor ladder at Re=1.2e7")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = fig_dir / "H2_fig1_ct_ladder.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    figures.append({"name": path.name, "caption": "Total-force C_T versus viscosity floor. Filled markers pass the frozen stationarity test; open markers do not."})

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for run_id, label, color in (
        ("sah2_wm_nf05_L60", "standard window", "tab:blue"),
        ("sah2_wm_nf05_L60_long", "3x window", "tab:green"),
    ):
        r = results.get(run_id)
        if not r:
            continue
        fx_path = Path(r["_bundle_dir"]) / "fx.txt"
        if not fx_path.exists():
            continue
        fx = np.loadtxt(fx_path, comments="#")
        ss = r.get("solver_summary", {})
        area = float(ss.get("area", r.get("solver_summary", {}).get("area", 1.0)))
        q = 0.5 * float(ss.get("rho0", 1.0)) * float(ss.get("u_in", 0.06)) ** 2 * area
        ax.plot(fx[:, 0], fx[:, 1] / q, label=label, color=color, linewidth=1.2)
    ax.set_xlabel("post-warmup step")
    ax.set_ylabel("total-force C_T")
    ax.set_title("H2: stationarity of the largest-swing point")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = fig_dir / "H2_fig2_window.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    figures.append({"name": path.name, "caption": "Post-warmup C_T histories for the standard and 3x-window runs at nu_floor=5e-4."})

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for run_id, label, color in (
        ("sah2_wm_nf1_L60", "nu_floor=1e-3", "tab:blue"),
        ("sah2_wm_nf05_L60", "nu_floor=5e-4", "tab:red"),
        ("sah2_wm_nf05_L120", "L=120, nu_floor=5e-4", "tab:green"),
    ):
        r = results.get(run_id)
        if not r:
            continue
        for prof in r.get("near_wall_diagnostics", {}).get("profiles", []):
            if prof.get("status") != "ok" or abs(prof.get("x_over_l", 0.0) - 0.5) > 1e-6:
                continue
            ax.plot(prof["y_plus"], prof["u_plus_measured"], "o-", color=color, label=label)
            ax.plot(prof["y_plus"], prof["u_plus_reichardt"], "--", color=color, alpha=0.6)
            break
    ax.set_xscale("log")
    ax.set_xlabel("y+")
    ax.set_ylabel("u+")
    ax.set_title("H2: mid-hull near-wall profiles")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = fig_dir / "H2_fig3_profiles.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    figures.append({"name": path.name, "caption": "Mid-hull near-wall velocity profiles; dashed curves are the Reichardt law evaluated with each snapshot's median friction velocity."})

    return figures


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(value)
    try:
        return f"{float(value):.{digits}g}"
    except Exception:
        return str(value)


def write_markdown(summary: dict[str, Any], out_path: Path, figures: list[dict[str, str]]) -> None:
    lines = [
        "# H2 — wall treatment and viscosity-floor sensitivity at Re=1.2e7",
        "",
        "Status: **pending independent review**.",
        "",
        "## 1. Case and frozen reference",
        "",
        "Object: DARPA SUBOFF bare hull AFF-1, physical length 4.356 m. The frozen anchor is Re_L=1.1647e7 with C_T_exp=0.003142; this lane runs at Re=1.2e7 as specified. Only total-force C_T is used for acceptance. Pressure/friction decomposition is diagnostic only.",
        "",
        "## 2. Method",
        "",
        "The classic two-layer wall model uses a Reichardt profile, mixing-length eddy viscosity, and slip bounce-back. The control arm disables slip and eddy viscosity (pure bounce-back). L=60 uses P=16; the resolution test uses L=120, P=16. Every point is warmed for at least two L/u flow-throughs and sampled for at least 20% of total steps. Stationarity requires split-half difference <=2%, trend <=1%, Student-t CI95 <=1%, and at least eight one-flow-through blocks.",
        "",
        "Execution mode: shared/non-exclusive; timings are not exclusive-node measurements.",
        "",
        "Near-wall diagnostics are reconstructed from the final population field: first-layer y+ quantiles, tangential shear-sign bins along the hull, and three near-wall profiles compared with Reichardt and log laws. These profiles are snapshot diagnostics, not time-averaged validation.",
        "",
        "## 3. Results",
        "",
        "| Run | L | nu_floor | Wall | C_T | rel. err. | Stationary | Warmup / flow | Window / flow | Split % | Trend % | CI95 % | Blocks | Batch | Wall s |",
        "|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in summary["rows"]:
        values = {k: _fmt(r.get(k)) for k in r}
        if r.get("C_T") is not None and not r.get("stationary"):
            values["C_T"] = values["C_T"] + " (未定常)"
        lines.append(
            "| {run_id} | {L} | {nu_floor} | {wall_treatment} | {C_T} | {rel_err} | {stationary} | {warmup_flow_throughs} | {sample_window_flow_throughs} | {split_half_pct} | {trend_pct} | {ci95_pct} | {block_count} | {batch} | {wall_s} |".format(
                **values
            )
        )
    archived = summary.get("archived_reanalysis") or {}
    if archived.get("records"):
        lines += [
            "",
            "### Archived evidence reanalysis (pre-run)",
            "",
            "| Archived run | L | nu_floor | C_T | Stationary | CI95 % | Trend % | Complete | Note |",
            "|---|---:|---:|---:|---|---:|---:|---|---|",
        ]
        for a in archived["records"]:
            lines.append(
                f"| {a.get('run_id')} | {_fmt(a.get('L'))} | {_fmt(a.get('nu_floor'))} | {_fmt(a.get('C_T'))} | {_fmt(a.get('stationary'))} | {_fmt(a.get('ci95_pct'))} | {_fmt(a.get('trend_pct'))} | {_fmt(a.get('complete'))} | {a.get('note','')} |"
            )
    force_audit = summary.get("force_closure_audit") or {}
    if force_audit.get("records"):
        lines += [
            "",
            "### Archived force-closure audit",
            "",
            "| Record | nu_floor | Tail C_T | ME C_T | Tangential ME | Normal ME | Wall-law friction | Wall-law sum | y+ mean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in force_audit["records"]:
            lines.append(
                f"| {a.get('record')} | {_fmt(a.get('nu_floor'))} | {_fmt(a.get('C_T_tail'))} | {_fmt(a.get('C_T_momentum_exchange'))} | {_fmt(a.get('cd_fric_momentum_exchange'))} | {_fmt(a.get('cd_pres_momentum_exchange'))} | {_fmt(a.get('cd_fric_wall_law'))} | {_fmt(a.get('cd_law_sum'))} | {_fmt(a.get('yplus_mean_tail'))} |"
            )
        lines += ["", force_audit.get("interpretation", "")]
        if force_audit.get("code_facts"):
            lines += ["", "Code-path facts:"]
            lines += [f"- {fact}" for fact in force_audit["code_facts"]]
    comp = summary["comparisons"]
    lines += [
        "",
        "### Comparisons",
        "",
        f"- Wall-model C_T ratio (5e-4 / 2e-3): {_fmt(comp['wall_model_ratio_nf05_over_nf2'])}.",
        f"- Wall-model C_T ratio (5e-4 / 1e-3): {_fmt(comp['wall_model_ratio_nf05_over_nf1'])}.",
        f"- Pure-bounce-back C_T ratio (5e-4 / 1e-3): {_fmt(comp['pure_bounceback_ratio_nf05_over_nf1'])}.",
        f"- L=120 / L=60 shift at 5e-4: {_fmt(comp['resolution_shift_pct'])}%.",
        f"- 3x-window / standard-window drift at 5e-4: {_fmt(comp['long_window_drift_pct'])}%.",
        f"- y+ mean change (5e-4 vs 1e-3): {_fmt(comp['yplus_mean_change_pct_nf05_vs_nf1'])}%.",
        f"- Momentum-exchange tangential-force ratio (5e-4 vs 1e-3): {_fmt(comp['momentum_exchange_tangential_ratio_nf05_vs_nf1'])}.",
        "",
        "## 4. Near-wall diagnostics",
        "",
        "| Run | y+ mean | y+ p50 | y+ p95 | Negative shear fraction | Shear sign changes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| {r['run_id']} | {_fmt(r.get('yplus_mean'))} | {_fmt(r.get('yplus_p50'))} | {_fmt(r.get('yplus_p95'))} | {_fmt(r.get('shear_negative_fraction'))} | {len(r.get('shear_sign_changes') or [])} |"
        )
    lines += [
        "",
        "## 5. Mechanism disposition",
        "",
        f"Predeclared disposition: **{summary['mechanism']['disposition']}**.",
        "",
        f"- (a) resolution/grid-viscosity evidence: {summary['mechanism']['a_evidence']}.",
        f"- (b) statistical-nonstationarity evidence: {summary['mechanism']['b_evidence']}.",
        f"- (c) wall-model/force-closure signature: {summary['mechanism']['primary_c_signature']}.",
        "",
        "A non-stationary C_T is reported as `未定常` in the verdict and is not used as a clean mechanism value. Mixed evidence is not resolved by vote.",
        "",
        "## 6. Provisional viscosity-floor lower bound",
        "",
        json.dumps(summary["nu_floor_bound"], ensure_ascii=False, indent=2),
        "",
        "The bound is empirical and uses one Reynolds number. It is not a general design rule until the independent resolution point and additional Re values confirm it.",
        "",
        "## 7. Figures",
        "",
    ]
    for fig in figures:
        lines.append(f"- {fig['name']}: {fig['caption']}")
    lines += [
        "",
        "## 8. Error judgment and limitations",
        "",
        f"The frozen reference is C_T_exp={CT_REF}. Every simulated value is compared with this reference in the table. The answer to whether the key C_T error is below 3% is **no** unless a row explicitly shows otherwise; this lane's purpose is mechanism isolation, not an accuracy pass.",
        "",
        "Limitations: voxel staircase geometry; one Reynolds number; final-field profiles are snapshots; the pure-bounce-back and wall-model arms share the same voxel geometry; no pressure/friction decomposition is used as a gate; independent review is pending.",
        "",
        "## 9. Reproduction",
        "",
        "```bash",
        "python tools/suboff_accuracy/h2_run_case.py --run-id <id> --out-dir results/<id> \\",
        "  --L 60 --P 16 --threads 35 --nu-floor 5e-4 --wall-treatment wall_model \\",
        "  --warm 2000 --steps 40000 --log-every 500",
        "python tools/suboff_accuracy/h2_analyze.py --fx results/<id>/fx.txt \\",
        "  --summary results/<id>/summary.json --warm 2000 --out results/<id>/analysis.json",
        "```",
        "",
        "The exact checkpoint/restart tools are provided for longer studies, but the reported production runs use the unmodified executor through `h2_run_case.py`.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--status", default="")
    ap.add_argument("--archived", default="")
    ap.add_argument("--force-audit", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--fig-dir", required=True)
    args = ap.parse_args(argv)
    results = load_results(Path(args.results))
    status = load_status(Path(args.status)) if args.status else {}
    archived = _load_json(Path(args.archived)) if args.archived else None
    force_audit = _load_json(Path(args.force_audit)) if args.force_audit else None
    summary = build_summary(results, status, archived, force_audit)
    figures = make_figures(summary, results, Path(args.fig_dir))
    summary["figures"] = figures
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(summary, Path(args.out_md), figures)
    print(json.dumps({"runs": len(results), "disposition": summary["mechanism"]["disposition"], "figures": len(figures)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
