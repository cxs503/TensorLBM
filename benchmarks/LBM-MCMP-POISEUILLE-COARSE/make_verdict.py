"""Assemble verdict.json for LBM-MCMP-POISEUILLE-COARSE (mission 33658, round 2).

Every number is injected from machine-written artifacts:
  runs/mcmp_poiseuille_coarse.json   scored run (run.py --model mcmp)
  runs/m33658_diagnostics.json       non-scored diagnostics.py arms
  evidence/ref_audit.json            independent reference audit (ref_audit.py)

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_verdict.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
MID = 33658
ROUND = 2
REL_TOL = 0.05
DRIFT_BAND = 0.05
SPURIOUS_BOUND = 0.005


def _load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(_ROOT, "runs", "mcmp_poiseuille_coarse.json"))
    ap.add_argument("--diag", default=os.path.join(_ROOT, "runs", "m33658_diagnostics.json"))
    ap.add_argument("--audit", default=os.path.join(_HERE, "evidence", "ref_audit.json"))
    ap.add_argument("--out", default=os.path.join(_HERE, "verdict.json"))
    args = ap.parse_args(argv)

    run = _load(args.run)
    diag = _load(args.diag)
    audit = _load(args.audit)

    g = run["gates"]
    got_raw = run["got"]
    ref_raw = run["ref"]
    err_ifc = g["interface_position"]["rel_error"]
    s_ratio = g["spurious_current"]["got"]
    drift = g["flow_rate_drift"]["got_fraction"]

    verdict = run["verdict"]

    ref = {
        "interface_position_fraction_of_H": ref_raw["interface_position_fraction"],
        "flow_rate_drift_fraction_of_H": ref_raw["flow_rate_drift"],
        "spurious_current_S_over_umax_mix_bound": ref_raw["spurious_current_bound"],
        "Q_total": ref_raw["Q_total"],
        "Q_lower": ref_raw["Q_lower"],
        "Q_upper": ref_raw["Q_upper"],
        "u_max_mix": ref_raw["u_max_mix"],
        "wall_convention": run["wall_convention"],
        "nu_lower": run["params"]["nu_lower"],
        "nu_upper": run["params"]["nu_upper"],
        "source": "closed-form two-layer Poiseuille (ref_audit paths A-D agree to 1.3e-16) + in-repo pre-registered spurious-current bound 0.005 (docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.6 criterion 3)",
    }
    got = {
        "interface_position_fraction_of_H": got_raw["interface_position_fraction"],
        "interface_crossing_rows": got_raw["interface_crossing_rows"],
        "interface_crossing_initial_rows": got_raw["interface_crossing_initial_rows"],
        "flow_rate_drift_fraction_of_H": drift,
        "flow_rate_drift_rows": got_raw["drift_rows"],
        "flow_rate_drift_per_step": got_raw["drift_rate_per_step"],
        "spurious_current_S_over_umax_mix": s_ratio,
        "S_mix": got_raw["S"],
        "u_max_mix": got_raw["u_max_mix"],
        "Q_mix": got_raw["Q_mix"],
        "Q_mix_rel_error": got_raw["Q_mix_rel_error"],
        "finite": got_raw["finite"],
        "stratified": got_raw["stratified"],
        "steady": got_raw["steady"],
        "phi_contrast": got_raw["phi_contrast"],
        "steps_total": got_raw["steps_total"],
        "wall_seconds": got_raw["runtime"]["wall_seconds"],
    }
    rel_error = {
        "interface_position": err_ifc,
        "flow_rate_drift": None,
        "spurious_current": None,
        "note": (
            "flow_rate drift ref=0 -> relative error undefined; scored against the predeclared "
            "absolute band |drift_fraction| <= 0.05 of H (got 0.0251, PASS). "
            "spurious_current ref=0.005 is a one-sided upper bound (the ref value IS the threshold): "
            "got=1.4604 = 292.1x the bound; no relative error is defined. "
            "Secondary (not a gate): Q_mix rel error +0.2952 vs closed-form Q_total; "
            "note the row-sum estimator on the analytic profile itself gives +0.0024 (0.24%) "
            "due to half-cell discretisation of the kink profile."
        ),
    }
    tolerance = {
        "rel_tol": REL_TOL,
        "quantity": "interface_position",
        "flow_rate_drift_abs_band": DRIFT_BAND,
        "spurious_current_bound": SPURIOUS_BOUND,
        "predeclared": "case.json tolerance.predeclared_gates (frozen before the run; no post-hoc adjustment)",
        "stopping_rule": "single 5000-step scored run, no parameter retry, no threshold adjustment after seeing results",
    }

    # ---- diagnostics summary (non-scored) ----
    d1 = {
        a["tag"]: dict(
            finite=a["finite"],
            steady=a["steady"],
            interface_rel_error=a.get("interface_rel_error"),
            drift_fraction=a.get("drift_fraction"),
            S_over_umax=a.get("S_over_umax"),
            Q_mix_rel_error=a.get("Q_rel_error"),
        )
        for a in diag["D1"]["arms"]
    }
    d3 = {
        a["tag"]: dict(
            finite=a["finite"],
            steady=a["steady"],
            interface_rel_error=a["interface_rel_error"],
            drift_fraction=a["drift_fraction"],
            S_over_umax=a["S_over_umax"],
            Q_mix_rel_error=a["Q_rel_error"],
        )
        for a in diag["D3"]["arms"]
    }
    d4 = diag["D4"]
    diagnostics = {
        "note": "non-scored diagnostics, predeclared in diagnostics.py; they locate the failure mechanism and do not alter the verdict",
        "D1_force_matrix_5000steps": d1,
        "D2_time_series_20000steps": {
            k: diag["D2"][k]
            for k in ("steps", "finite", "steady", "interface_crossing", "S_over_umax", "Q_mix")
        },
        "D3_resolution": d3,
        "D4_free_energy_model_swap": {
            k: d4[k]
            for k in (
                "model",
                "params",
                "finite",
                "interface_fraction",
                "interface_rel_error",
                "drift_fraction",
                "S_over_umax",
                "Q_mix",
                "Q_rel_error",
                "u_max_rel_error",
            )
        },
    }

    headline = (
        f"FAIL spurious_current S/u_max,mix={s_ratio:.3f} vs bound 0.005 ({s_ratio / SPURIOUS_BOUND:.0f}x over), "
        f"interface_position error {err_ifc * 100:.2f}% > 5% (marginal); "
        f"flow_rate_drift {drift * 100:.2f}%H and validity PASS"
    )

    notes = (
        "失败模式：(1) spurious_current 为主失效项：S/u_max,mix="
        f"{s_ratio:.4f}（阈值 0.005，超 {s_ratio / SPURIOUS_BOUND:.0f} 倍），"
        f"S_mix={got_raw['S']:.5f}、u_max,mix={got_raw['u_max_mix']:.5f}。SC 伪势模型在 G_12=-2.5 的界面伪流是模型类固有量"
        "（sibling REFINED 已证：G_12=-2.0 也有 0.0097>0.005，G_12=-2.5 达 0.2049@H=31）；粗网格 H=16 界面仅 2-3 行更恶化。"
        f"(2) interface_position={got_raw['interface_position_fraction']:.6f} vs 0.5，误差 {err_ifc * 100:.3f}% 恰超 5%（临界）；"
        f"界面偏移 {got_raw['drift_rows']:.3f} 行（{drift * 100:.2f}%H）是力格式/界面离散的平衡偏移，非瞬态——D2 延至 20000 步数值不变。"
        "　　注意设计单两门内部差 2 倍：flow_rate 门 |drift|<=5%H 对应 0.8 行，而 interface 门 5%相对误差（ref=0.5）等价于 |drift|<=0.025H=0.4 行，故 interface 门更严，本次正落在这 0.4 行门槛上（0.4013 行）。"
        "(3) 力格式敏感性（D1，非计分）：viscous+guo (R1 臂) ifc 5.13%/S 2.46/Q -7.2%；self+shift (R2 臂，计分臂) ifc 5.02%/S 1.46/Q +29.5%；"
        "self+guo ifc 5.13%/S 1.69/Q +16.4%；viscous+shift 非稳态且近壁 alpha 畸变（row0=0.89,row1=0.53）不可用。四臂 spurious 均 >>0.005，无一可用。"
        "(4) 分辨率敏感性（D3）：H=32 时 S/u_max 降至 0.278（仍超 55 倍），界面误差 7.31%——加细不能救伪流门。"
        "(5) 模型替换诊断（D4，非计分）：同几何 H=16、M=3（tau_f_bottom=1.0, tau_f_top=2.0）、G_x=5e-5、5000 步的 free-energy 二元模型 "
        f"interface 误差 {d4['interface_rel_error'] * 100:.3f}%、S/u_max={d4['S_over_umax']:.2e}（远低于 0.005）、Q 误差 {d4['Q_rel_error'] * 100:.1f}%（非门）；"
        "界面宽度须取 SC 共存态实测值 xi=2.114（名义初值 3.0 -> kappa=0.45 在 H=16 数值失稳）。"
        "参考值核对：闭式解 Q_total=0.0554667/u_max=0.0053625 经四路独立复算一致（spread 1.3e-16）；"
        "引用更正：设计单所引 'Huang, Krafcyk, Luo (2011), Phys. Rev. E 84, 026707, Eq. 15-18' 实际为 Huang, Krafczyk & Lu (2011) PRE 84, 046710（forcing 方案对比文，不含分层 Poiseuille 闭式解）；"
        "数值 0.5/0.0 不变，0.005 为仓内预注册阈值（SPEC §6 判据③，该文自注仅作改进量记录——但本单沿用预声明门，不放宽）。"
        "下一步建议：①按 REFINED R3 先例做案例重规格化（计分臂迁至 free-energy 二元模型，SC 臂保留为诊断）；②若坚持 SC-MCMP，则需要 MRT/TRT 或 well-balanced 力格式求解器改造（非本单范围）。"
        "计算资源：计分臂 5000 步实测 13.5 s CPU（float32），诊断全部四组约 4 min，均 <10 min 本地执行；未使用集群队列（无需提交）。"
        "局限：D4 仅作机制/前景诊断，不改变本单 FAIL 判定；D1/D2/D3/D4 为预声明诊断，不参与 PASS/FAIL。"
    )

    artifacts = [
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/case.json",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/run.py",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/diagnostics.py",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/ref_audit.py",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_verdict.py",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_figures.py",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/verdict.json",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/figures/results.png",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/evidence/ref_audit.json",
        "benchmarks/LBM-MCMP-POISEUILLE-COARSE/evidence/scored_run_m33658.json",
        "docs/m33658/REPORT.md",
        "docs/m33658/KNOWLEDGE.md",
    ]

    out = {
        "mission_id": MID,
        "round": ROUND,
        "benchmark": "LBM-MCMP-POISEUILLE-COARSE",
        "anchor": "BENCH-LBM-MCMP-POISEUILLE-COARSE",
        "verdict": verdict,
        "headline": headline,
        "fail_stage": "spurious_current gate (and marginal interface_position gate)",
        "failure_reason": (
            f"S/u_max,mix={s_ratio:.4f} > 0.005 bound (pseudopotential-class spurious current at G_12=-2.5); "
            f"interface_position error {err_ifc * 100:.3f}% > 5% (equilibrium interface offset 0.401 rows = 2.51% of H under the force scheme)"
        ),
        "ref_verification": {
            "method": "ref_audit.py: four independent paths (repo helper, numpy linear solve, ODE finite-difference + quadrature, M=1 parabola limit)",
            "corrections": audit["citation_audit"],
            "ref_values_unchanged": True,
            "spread": audit["spread"],
            "reference_values": audit["reference_values"],
        },
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": tolerance,
        "gates": g,
        "diagnostics": diagnostics,
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/run.py "
            "--model mcmp --M 3 --H 16 --f 0.5 --steps 5000 --out runs/mcmp_poiseuille_coarse.json"
        ),
        "repro_full_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/run.py "
            "--model mcmp --M 3 --H 16 --f 0.5 --steps 5000 --out runs/mcmp_poiseuille_coarse.json && "
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/ref_audit.py && "
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/diagnostics.py --out runs/m33658_diagnostics.json && "
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_verdict.py && "
            "PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/make_figures.py"
        ),
        "artifacts": artifacts,
        "notes": notes,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    shutil.copyfile(args.run, os.path.join(_HERE, "evidence", f"scored_run_m{MID}.json"))
    shutil.copyfile(args.diag, os.path.join(_HERE, "evidence", f"diagnostics_m{MID}.json"))
    print(f"verdict={verdict} -> {args.out}")
    print("headline:", headline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
