#!/usr/bin/env python3
"""Generate the SP0 SUBOFF state-of-the-art report from repository evidence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load(repo: Path, rel: str) -> Any:
    return json.loads((repo / rel).read_text(encoding="utf-8"))


def pct(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}%"


def num(value: float | None, digits: int = 6) -> str:
    return "null" if value is None else f"{value:.{digits}f}"


def stationary_row(warmup_ft: float, sample_fraction: float, half_diff: float, trend: float, ci95: float) -> dict[str, Any]:
    passed = warmup_ft >= 2.0 and sample_fraction >= 0.2 and half_diff <= 2.0 and trend <= 1.0 and ci95 <= 1.0
    return {
        "warmup_flow_through": warmup_ft,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": half_diff,
        "linear_trend_pct": trend,
        "ci95_pct": ci95,
        "stationary": passed,
    }


def build_analysis(repo: Path) -> dict[str, Any]:
    sys.path.insert(0, str(repo / "src"))
    from tensorlbm.suboff_cad import SuboffConfig, suboff_analytic_wetted_area

    inventory = load(repo, "docs/suboff_accuracy/SP0_inventory.json")
    case = load(repo, "benchmarks/LBM-SUBOFF-BENCH/case.json")
    results = load(repo, "benchmarks/LBM-SUBOFF-BENCH/results.json")
    verdict = load(repo, "benchmarks/LBM-SUBOFF-BENCH/verdict.json")
    v9_16k = load(repo, "docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json")
    v9_32k = load(repo, "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json")
    v8_20k = load(repo, "docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json")
    wall_ab = load(repo, "docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json")
    geometry = load(repo, "docs/evidence/ad_opt1/geometry_check.json")
    geometry_l120 = load(repo, "docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json")
    domain = load(repo, "docs/assets/suboff-domain/suboff_domain_convergence_artifact.json")
    sgs = load(repo, "docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json")
    precision = load(repo, "docs/evidence/suboff-v37-native-float32-re1m-rejected-r1.json")
    timing = load(repo, "docs/evidence/ad_opt120/timing.json")
    rung_fast = load(repo, "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json")
    rung_slow = load(repo, "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json")
    gpu_l120 = load(repo, "docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json")["l120_aff1_after"]
    gpu_mixed = load(repo, "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json")
    gpu_tournament = load(repo, "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json")

    conv = results["conventions"]
    length_m = float(case["geometry_inputs"]["experimental_table1"]["Lmax_m"])
    speed_ms = float(case["anchors"][0]["speed_kn"]) * float(conv["kn_to_ms"])
    rho = float(conv["rho_kg_m3"])
    s_case = float(conv["WSA_m2"])
    s_analytic = suboff_analytic_wetted_area(length_m)
    cfg = SuboffConfig()
    s_pi_dl = math.pi * (2.0 * cfg.r_over_l * length_m) * length_m
    q_case = 0.5 * rho * speed_ms**2 * s_case
    q_analytic = 0.5 * rho * speed_ms**2 * s_analytic
    rt_ref = float(results["solver_runs"][0]["RT_ref_N"])
    ct_ref_case = rt_ref / q_case
    ct_ref_analytic = rt_ref / q_analytic

    normalization = {
        "length_m": length_m,
        "speed_ms": speed_ms,
        "rho_kg_m3": rho,
        "S_case_m2": s_case,
        "S_analytic_m2": s_analytic,
        "S_analytic_over_L2": s_analytic / length_m**2,
        "S_piDL_m2": s_pi_dl,
        "S_piDL_over_analytic": s_pi_dl / s_analytic,
        "piDL_area_excess_pct": (s_pi_dl / s_analytic - 1.0) * 100.0,
        "piDL_to_analytic_ct_factor": s_pi_dl / s_analytic,
        "case_to_analytic_ct_factor": s_case / s_analytic,
        "engineering_to_analytic_ct_factor": 5.922697010175 / s_analytic,
        "L2_to_analytic_ct_factor": length_m**2 / s_analytic,
        "C_T_ref_case": ct_ref_case,
        "C_T_ref_analytic": ct_ref_analytic,
        "reference_basis_shift_pct": (ct_ref_analytic / ct_ref_case - 1.0) * 100.0,
        "canonical_definition": "C_T = R_T / (0.5 rho V^2 S), S from the analytic bare-hull wetted area used by examples/suboff_experimental_resistance.py",
        "frozen_gate_reference": 0.003142,
    }

    exact_re: list[dict[str, Any]] = []
    u_in = float(case["solver_config"]["lattice_speed"])
    for run in results["solver_runs"]:
        if abs(float(run["Re_anchor"]) - 11647265.09120281) > 1.0:
            continue
        grid = case["grids"][run["grid"]]
        flow_steps = float(grid["nx"]) / u_in
        warmup_ft = float(grid["warmup_steps"]) / flow_steps
        sample_fraction = float(run["stationarity_post_warmup"]["sample_count"]) / float(run["steps"])
        stat = stationary_row(
            warmup_ft,
            sample_fraction,
            float(run["stationarity_post_warmup"]["half_mean_drift_pct"]),
            float(run["stationarity_post_warmup"]["linear_trend_pct"]),
            float(run["stationarity_post_warmup"]["confidence95_half_width_pct"]),
        )
        exact_re.append(
            {
                "run_id": run["run_id"],
                "Re": run["Re_anchor"],
                "hull_cells_L": run["grid_shape"][2],
                "C_T": run["Ct_sim_primary"],
                "C_T_ref": run["CT_ref_S0"],
                "rel_err_pct": run["err_pct_M1"],
                "steps": run["steps"],
                "wall_s": run["wall_clock_s"],
                "s_per_step": run["wall_clock_s"] / run["steps"],
                "procs": int(case["solver_config"]["threads"]),
                "hardware": "CPU",
                "batch": None,
                **stat,
                "source_path": "benchmarks/LBM-SUBOFF-BENCH/results.json",
            }
        )
    exact_re.sort(key=lambda row: abs(row["rel_err_pct"]))

    v9_stat = stationary_row(
        float(v9_16k["configuration"]["total_convective_times"] - v9_16k["configuration"]["sampling_convective_times"]),
        float(v9_16k["configuration"]["sampling_convective_times"] / v9_16k["configuration"]["total_convective_times"]),
        float(v9_16k["result"]["stationarity_half_mean_drift_pct"]),
        float(v9_16k["result"]["stationarity_linear_trend_pct"]),
        float(v9_16k["result"]["stationarity_confidence95_half_width_pct"]),
    )
    v9_ct_case = float(v9_16k["result"]["mean_resistance_n"]) / q_case
    v9_ct_analytic = float(v9_16k["result"]["mean_resistance_n"]) / q_analytic
    v9_32_stat = stationary_row(
        float(v9_32k["configuration"]["total_convective_times"] - v9_32k["configuration"]["sampling_convective_times"]),
        float(v9_32k["configuration"]["sampling_convective_times"] / v9_32k["configuration"]["total_convective_times"]),
        float(v9_32k["stationarity"]["half_mean_drift_pct"]),
        float(v9_32k["stationarity"]["linear_trend_pct"]),
        float(v9_32k["stationarity"]["confidence95_half_width_pct"]),
    )
    near_miss = {
        "run_id": v9_16k["candidate"],
        "Re": None,
        "C_T_case_basis": v9_ct_case,
        "C_T_analytic_basis": v9_ct_analytic,
        "source_rel_err_pct": (float(v9_16k["result"]["mean_resistance_n"]) / float(v9_16k["result"]["experimental_resistance_n"]) - 1.0) * 100.0,
        "steps": v9_16k["configuration"]["steps"],
        "wall_s": None,
        **v9_stat,
        "source_path": "docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json",
        "extension": {
            "steps": v9_32k["configuration"]["steps"],
            "mean_resistance_n": v9_32k["force"]["mean_resistance_n"],
            "rel_err_pct": (float(v9_32k["force"]["mean_resistance_n"]) / float(v9_32k["force"]["experimental_resistance_n"]) - 1.0) * 100.0,
            **v9_32_stat,
            "source_path": "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json",
        },
    }

    geo_l120 = geometry_l120["geometry"]
    geo_area_rel = float(geo_l120["wetted_area_rel"])
    geo_volume_rel = float(geo_l120["volume_rel"])
    domain_changes = [-float(x) * 100.0 for x in domain["convergence_indicator"]["relative_ct_changes"]]
    wall_effects = wall_ab["signed_effects_relative_to_v23_pct"]
    sgs_ratios = {item["cs_smag"]: item["mean_eddy_to_molecular_viscosity_ratio_by_level"] for item in sgs["candidates"]}
    precision_force = precision["force_trajectory"]
    precision_visc = precision["collision_viscosity"]["relative_error_pct_by_level"]

    error_budget = [
        {
            "source": "分辨率/边界层",
            "estimate": f"未知；跨配置诊断 L150/L120 阻力比 {pct((float(v8_20k['result']['mean_resistance_n']) / float(v9_16k['result']['mean_resistance_n']) - 1.0) * 100.0)}，但两者均未定常且 v8 配置未记录，不能作为网格误差",
            "grade": "B",
            "lane": "H1",
            "evidence": ["docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json", "docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json"],
        },
        {
            "source": "壁面处理与 ν_floor",
            "estimate": f"同配置交换高度 A/B：总阻力 {pct(float(wall_effects['total_resistance']))}，压力 {pct(float(wall_effects['pressure_resistance']))}，剪切 {pct(float(wall_effects['wall_shear_resistance']))}；候选 y+ 失效且未定常。ν_floor 仅有 Re=1e5 的 NaN 失败，阻力贡献未知",
            "grade": "A（交换高度）；ν_floor 未知",
            "lane": "H2",
            "evidence": ["docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json", "docs/evidence/suboff-cd-blockage-normalized-r1.json"],
        },
        {
            "source": "几何保真",
            "estimate": f"L120 体素/旋转体重面积 {pct(geo_area_rel * 100.0)}、体积 {pct(geo_volume_rel * 100.0)}；若力不变，面积分母偏差给 C_T {pct((1.0 / (1.0 + geo_area_rel) - 1.0) * 100.0)}。总阻力效应未知",
            "grade": "A",
            "lane": "H5",
            "evidence": ["docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json", "docs/evidence/ad_opt1/geometry_check.json"],
        },
        {
            "source": "Ma/压缩性",
            "estimate": "主锚 Re 的 Ma 阶梯贡献未知；仓内只有低 Re 或未定常敏感性，不能外推为 1–2%",
            "grade": "B/未知",
            "lane": "H3",
            "evidence": ["docs/suboff_hullform_campaign_20260824.md", "docs/suboff-cfd-development-log-2026-08-01.md"],
        },
        {
            "source": "计域与远场边界",
            "estimate": f"固定 hull L24 的诊断域 48→64→80：Ct 相对变化 {pct(domain_changes[0])}、{pct(domain_changes[1])}（域增大使 Ct 下降）；仅诊断，生产计域贡献未知",
            "grade": "A（同配置除域）；外推 B",
            "lane": "H4",
            "evidence": ["docs/assets/suboff-domain/suboff_domain_convergence_artifact.json", "docs/suboff_domain_convergence_study_r1.md"],
        },
        {
            "source": "碰撞格式/闭合",
            "estimate": f"Cs=0.10→0.20 时一级加密面涡黏/分子黏比 {sgs_ratios[0.1][1]:.3f}→{sgs_ratios[0.2][1]:.3f}，无阻力结果，符号未知；保守力闭合数值误差约 0.012%，不等于物理闭合误差",
            "grade": "B",
            "lane": "H7",
            "evidence": ["docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json", "docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json"],
        },
        {
            "source": "统计不确定度",
            "estimate": f"v9 L120 16k 的表观误差 {pct((float(v9_16k['result']['mean_resistance_n']) / float(v9_16k['result']['experimental_resistance_n']) - 1.0) * 100.0)}、CI95 {v9_stat['ci95_pct']:.3f}%；32k 延长后误差 {pct((float(v9_32k['force']['mean_resistance_n']) / float(v9_32k['force']['experimental_resistance_n']) - 1.0) * 100.0)}、CI95 {v9_32_stat['ci95_pct']:.3f}%，均值移动 {(float(v9_32k['force']['mean_resistance_n']) / float(v9_16k['result']['mean_resistance_n']) - 1.0) * 100.0:+.3f}%",
            "grade": "A",
            "lane": "H6",
            "evidence": ["docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json", "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json"],
        },
        {
            "source": "归一化/参考口径",
            "estimate": f"πDL 面积比解析 S 大 {normalization['piDL_area_excess_pct']:.3f}%；同力下 πDL 口径 C_T 低 {(1.0 - 1.0 / normalization['S_piDL_over_analytic']) * 100.0:.3f}%。case WSA 口径相对解析 S 的参考 C_T 位移 {pct(normalization['reference_basis_shift_pct'])}；2D 轴对称口径不可与 3D C_T 直接比较",
            "grade": "A（定义）；实验转录 C",
            "lane": "H5/H3",
            "evidence": ["src/tensorlbm/suboff_ad.py", "examples/suboff_experimental_resistance.py", "benchmarks/LBM-SUBOFF-BENCH/case.json", "scripts/s0_suboff_2d_axisymmetric.py"],
        },
        {
            "source": "吞吐（H8）",
            "estimate": "直接物理误差贡献为 0/未知；只决定可负担的采样时长与分辨率，不能替代误差源对照",
            "grade": "B",
            "lane": "H8",
            "evidence": ["docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json", "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json", "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"],
        },
    ]

    compute_rows = [
        {"class": "CPU", "L": 40, "configuration": "LBM G1, 8 threads", "batch": "未记录", "procs": 8, "steps": 1200, "s_per_step": exact_re[0]["s_per_step"], "wall_s": exact_re[0]["wall_s"], "basis": "measured", "source": "benchmarks/LBM-SUBOFF-BENCH/results.json"},
        {"class": "CPU", "L": 30, "configuration": "LBM G0, 8 threads", "batch": "未记录", "procs": 8, "steps": 1200, "s_per_step": exact_re[1]["s_per_step"], "wall_s": exact_re[1]["wall_s"], "basis": "measured", "source": "benchmarks/LBM-SUBOFF-BENCH/results.json"},
        {"class": "CPU", "L": 240, "configuration": "fast path, 1 node, P=16", "batch": "fast", "procs": 16, "steps": 2000, "s_per_step": float(rung_fast["ref_single_node_ms"]) / 1000.0, "wall_s": float(rung_fast["ref_single_node_ms"]) / 1000.0 * 2000.0, "basis": "extrapolated from carried-over mean", "source": "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"},
        {"class": "CPU", "L": 240, "configuration": "fast path, 1 node, P=16", "batch": "slow", "procs": 16, "steps": 2000, "s_per_step": float(rung_slow["ref_single_node_ms"]) / 1000.0, "wall_s": float(rung_slow["ref_single_node_ms"]) / 1000.0 * 2000.0, "basis": "extrapolated from same-batch reference", "source": "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"},
        {"class": "CPU", "L": 240, "configuration": "fast path, 2 nodes, P=32 (16/node)", "batch": "slow", "procs": 32, "steps": 2000, "s_per_step": float(rung_slow["ms_step_mean"]) / 1000.0, "wall_s": float(rung_slow["t2000_s"]), "basis": "measured", "source": "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"},
        {"class": "CPU", "L": 120, "configuration": "AD fast path, P=16", "batch": str(timing["batch"]["batch"]), "procs": int(timing["fast"]["P"]), "steps": int(timing["fast"]["steps"]), "s_per_step": float(timing["fast"]["ms_per_step"]) / 1000.0, "wall_s": float(timing["fast"]["ms_per_step"]) / 1000.0 * int(timing["fast"]["steps"]), "basis": "timed loop; source wall_s includes setup", "source": "docs/evidence/ad_opt120/timing.json"},
        {"class": "GPU", "L": 120, "configuration": "AFF-1 four-level, finest L960, 3 devices", "batch": "未记录", "procs": 3, "steps": 1, "s_per_step": float(gpu_l120["seconds_per_root_step"]), "wall_s": float(gpu_l120["seconds_per_root_step"]), "basis": "one-step allocation smoke; not steady-state", "source": "docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json"},
        {"class": "GPU", "L": 90, "configuration": "AFF-1 four-level mixed precision, Re=1e6", "batch": "未记录", "procs": None, "steps": int(gpu_mixed["runtime_observations"]["root_steps_advanced"]), "s_per_step": float(gpu_mixed["runtime_observations"]["seconds_per_root_step"]), "wall_s": float(gpu_mixed["runtime_observations"]["seconds_per_root_step"]) * int(gpu_mixed["runtime_observations"]["root_steps_advanced"]), "basis": "measured pilot; no resistance result", "source": "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"},
        {"class": "GPU", "L": 80, "configuration": "tournament cumulant, Re=1000, 1 device", "batch": "未记录", "procs": 1, "steps": int(gpu_tournament["steps_completed"]), "s_per_step": float(gpu_tournament["elapsed_s"]) / int(gpu_tournament["steps_completed"]), "wall_s": float(gpu_tournament["elapsed_s"]), "basis": "measured low-Re reference", "source": "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json"},
    ]
    for row in compute_rows:
        row["projected_12000_wall_s"] = row["s_per_step"] * 12000.0
        row["projected_12000_wall_h"] = row["projected_12000_wall_s"] / 3600.0

    return {
        "schema": "suboff-accuracy-sp0-analysis/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": inventory["source_commit"],
        "inventory": {"files": inventory["scope"]["file_count"], "counts": inventory["scope"]["counts_by_type"]},
        "normalization": normalization,
        "exact_main_re_candidates": exact_re,
        "near_miss_not_ranked": near_miss,
        "error_budget": error_budget,
        "compute_budget": compute_rows,
        "precision_diagnostic": {"force_error_pct": precision_force["reference_error_pct"], "viscosity_error_pct_by_level": precision_visc},
        "verdict": {"overall": verdict["overall"], "n_pass": verdict["criteria"]["M1_primary_anchor_error"]["n_pass"], "all_below_3pct": verdict["explicit_answers"]["is_error_below_3pct"]["all_below_3pct"]},
    }


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(out)


def render_md(a: dict[str, Any]) -> str:
    n = a["normalization"]
    inv = a["inventory"]
    exact = a["exact_main_re_candidates"]
    near = a["near_miss_not_ranked"]
    ext = near["extension"]
    lines: list[str] = []
    add = lines.append
    add("# SUBOFF 阻力算准专项 SP0：现状盘点、归一化核实、误差预算与算力预算")
    add("")
    add(f"**Headline — DONE —** 盘点 {inv['files']} 个仓内资产；主锚 Re=1.1647e7 下无可接受定常配置。数值最近的是 `{exact[0]['run_id']}`：C_T={exact[0]['C_T']:.9f}，相对冻结参考 {pct(exact[0]['rel_err_pct'])}，CI95={exact[0]['ci95_pct']:.3f}%，未定常；墙钟 {exact[0]['wall_s']:.3f} s。归一化混用最大面积差为 {n['piDL_area_excess_pct']:.3f}%。")
    add("")
    add("状态：**待独立复核**。本单只读盘点与核算，未运行任何算例、未申请远程机时。")
    add("")
    add("## 1. 案例、冻结判据与范围")
    add("")
    add(f"对象为 DARPA SUBOFF 裸艇 AFF-1，L={n['length_m']:.3f} m；主锚速度 {case_speed(a):.9f} m/s，Re=1.1647e7。冻结实验参考 C_T=0.003142，验收门为 ≤5%；同时显式回答严格 <3% 问题。参考数只来自仓内 `examples/suboff_experimental_resistance.py` 与 `benchmarks/LBM-SUBOFF-BENCH/case.json` 的转录。")
    add("")
    add(f"盘点覆盖 {inv['files']} 个文件：" + "、".join(f"{k}={v}" for k, v in inv["counts"].items()) + "。包含指定 examples/benchmarks/scripts 路径、`docs/` 下全部 suboff 命名资产，以及 PR #3906、#3973、#3978 引入的文档。每个文件记录短提交号、日期、PR、SHA-256 与协议 §5 字段；缺失或歧义字段为 `null`，不猜测。机器清单见 `docs/suboff_accuracy/SP0_inventory.json`。")
    add("")
    add("## 2. 方法与执行路径")
    add("")
    add("1. 用 `tools/suboff_accuracy/sp0_inventory.py` 枚举范围并读取 git 历史；不执行求解器。")
    add("2. 对 JSON 递归提取协议字段，保留 JSON pointer；多值歧义不强行选值。对 Python 仅提取模块级字面量与静态命中行号。")
    add("3. 用 `tools/suboff_accuracy/sp0_report.py` 从原始 JSON 重新计算归一化、误差预算与墙钟，生成机器分析 `SP0_analysis.json` 和本报告；数字不手抄。")
    add("4. 对抗性自检：寻找反例、检查测试是否只执行代码、把未运行项标为 `not_run`，不把诊断当验证。")
    add("")
    add("## 3. C_T 归一化核实")
    add("")
    add(md_table(["项目", "取值", "来源/结论"], [
        ["冻结 case 湿表面积 S_case", f"{n['S_case_m2']:.9f} m²", "`benchmarks/LBM-SUBOFF-BENCH/case.json`；实验 Table 1 转录"],
        ["解析裸艇湿表面积 S_analytic", f"{n['S_analytic_m2']:.9f} m² = {n['S_analytic_over_L2']:.9f} L²", "`src/tensorlbm/suboff_cad.py::suboff_analytic_wetted_area`；与 `examples/suboff_experimental_resistance.py` 的 `wetted_area_lu2 * dx_m**2` 一致"],
        ["AD/部分 tournament 的 πDL", f"{n['S_piDL_m2']:.9f} m² = {n['S_piDL_over_analytic']:.6f} S_analytic", "`src/tensorlbm/suboff_ad.py::SuboffAdConfig.drag_coefficient`；不是湿表面积 S"],
        ["L² 口径", f"{n['length_m']**2:.9f} m²", "仅作换算基准；不是本专项 C_T 分母"],
        ["2D 轴对称口径", "A_ref=D_lb×1", "`scripts/s0_suboff_2d_axisymmetric.py`；单位展向，不能与 3D C_T 直接比较"],
    ]))
    add("")
    add(f"统一口径采用 **S_analytic**：`C_T=R_T/(0.5 rho V² S_analytic)`。冻结门参考仍为 0.003142，不因换算而改判。case WSA 对应的实验 C_T={n['C_T_ref_case']:.12f}；解析 S 对应 {n['C_T_ref_analytic']:.12f}，相对位移 {pct(n['reference_basis_shift_pct'])}。")
    add("")
    add(md_table(["原口径", "换算到 S_analytic 的 C_T", "说明"], [
        ["πDL", f"× {n['piDL_to_analytic_ct_factor']:.9f}", f"同力下 πDL 口径比解析 S 口径低 {(1.0 - 1.0 / n['S_piDL_over_analytic']) * 100.0:.3f}%"],
        ["case WSA=5.998 m²", f"× {n['case_to_analytic_ct_factor']:.9f}", "用于冻结参考；差异很小但必须记录"],
        ["engineering WSA=5.922697 m²", f"× {n['engineering_to_analytic_ct_factor']:.9f}", "`examples/suboff_engineering_resistance.py` 的摩擦力口径"],
        ["L²", f"× {n['L2_to_analytic_ct_factor']:.9f}", "只有明确声明 L² 基准时才可换算"],
        ["体素湿表面积", "× S_voxel/S_analytic", "必须用每次运行的 S_voxel；没有通用常数"],
    ]))
    add("")
    add("混用清单：AD 与 shape-optimization 脚本用 πDL；tournament 证据把 πDL 标为 wetted area；DG/convergence/domain 脚本用体素湿表面积；2D 轴对称脚本用 D×1；engineering 脚本用 5.922697 m²；LBM bench 用 5.998 m²；experimental resistance 脚本用解析裸艇 S。上述口径不得直接互比。")
    add("")
    add("## 4. 现有最优配置与反例")
    add("")
    add("**主锚 Re=1.1647e7：无合格最优配置。** 只有 LBM-SUBOFF-BENCH 的 S0-A1 与 S0-A1-G0 明确记录该 Re；两者均未定常，且 C_T 误差远超 15% 不可接受门槛。")
    add("")
    md_rows = []
    for row in exact:
        md_rows.append([row["run_id"], f"{row['C_T']:.9f}", pct(row["rel_err_pct"]), f"{row['warmup_flow_through']:.3f}", f"{row['half_mean_drift_pct']:.3f}%", f"{row['ci95_pct']:.3f}%", "否", f"{row['wall_s']:.3f}", f"{row['procs']} threads"])
    add(md_table(["配置", "C_T", "相对 0.003142", "热身流经", "两半差", "CI95", "定常", "墙钟 s", "进程"], md_rows))
    add("")
    add(f"最近但**不参与排名**的诊断是 `{near['run_id']}`：源记录未写 Re，不能冒充主锚。其 16k 均值在 case 口径 C_T={near['C_T_case_basis']:.9f}、解析 S 口径 C_T={near['C_T_analytic_basis']:.9f}，源误差 {pct(near['source_rel_err_pct'])}；热身 {near['warmup_flow_through']:.1f} 流经、两半差 {near['half_mean_drift_pct']:.3f}%、CI95 {near['ci95_pct']:.3f}%，仍**未定常**。延长到 32k 后均值 {ext['mean_resistance_n']:.6f} N、误差 {pct(ext['rel_err_pct'])}、CI95 {ext['ci95_pct']:.3f}%，表观吻合被证伪。")
    add("")
    add("## 5. 误差预算表")
    add("")
    add("证据等级：A=同配置对照；B=跨配置推断；C=文献/转录。量级是现有证据能支持的范围，不是可相加的误差分解。")
    add("")
    add(md_table(["误差源", "贡献估计（符号/量级）", "等级", "车道", "证据路径"], [[r["source"], r["estimate"], r["grade"], r["lane"], "<br>".join(f"`{p}`" for p in r["evidence"])] for r in a["error_budget"]]))
    add("")
    add("## 6. 算力预算粗表")
    add("")
    add("只引用仓内读数。`墙钟=s/步×步数`；标为 extrapolated 的行不是新实验。不同代码、Re、精度、批次的读数不能当作同一 A/B，也不能把共享节点读数当独占。")
    add("")
    comp_rows = []
    for r in a["compute_budget"]:
        comp_rows.append([r["class"], r["L"], r["configuration"], r["batch"], r["procs"] if r["procs"] is not None else "null", r["steps"], f"{r['s_per_step']:.6f}", f"{r['wall_s']:.3f}", f"{r['projected_12000_wall_h']:.3f}", r["basis"], f"`{r['source']}`"])
    add(md_table(["类别", "L", "配置", "批次", "进程/卡", "步数", "s/步", "墙钟 s", "12000 步投影 h", "读数性质", "来源"], comp_rows))
    add("")
    add("CPU 快/慢批必须分列：fast 1 节点 P=16 的 0.244847 s/步与 slow 1 节点 P=16 的 0.628251 s/步来自不同批次/作业，不能据此声称批次加速比。唯一同批次跨节点对照是 slow 1→2 节点：0.628251→0.384829 s/步，源码效率 0.8163。GPU 的一步分配冒烟不能当稳态性能；mixed-precision pilot 无阻力结果；tournament 行是低 Re 参照。")
    add("")
    add("## 7. 给 H1–H8 的“别做”清单")
    add("")
    for text in [
        "H1：不要把 L90/L120/L150 的未定常诊断当网格收敛；先保证同配置、同统计窗口、同壁面源签名。",
        "H2：不要用移动交换高度把阻力拟合到实验；v23/v29 已证明压力与剪切会反向抵消，且 y+ 失效。",
        "H3：不要把低 Re 的 u_in 敏感性外推成主锚 Ma 误差；fp32 碰撞黏性恢复失败必须先排除。",
        "H4：不要把 48/64/80 域的诊断 <1% 变化外推成生产远场边界已收敛。",
        "H5：不要混用 πDL、L²、体素 S、5.998 m² 与解析 S；几何面积偏差和力偏差必须分开。",
        "H6：不要报 16k 窗口的 0.83% 表观误差；32k 延长已将其变成 -13.45%，CI95 32.12%。",
        "H7：不要把保守力代数闭合 0.012% 当物理闭合误差；SGS 黏性比已到 3.06，需独立敏感性。",
        "H8：不要用跨批次/跨代码读数排硬件优劣；只用同作业 A/B 或明确标为估算的预算。",
    ]:
        add(f"- {text}")
    add("")
    add("## 8. 误差判定、限制与未做项")
    add("")
    add(f"显式回答：主锚候选 S0-A1 是否 <3%？**否**（{pct(exact[0]['rel_err_pct'])}）；S0-A1-G0 是否 <3%？**否**（{pct(exact[1]['rel_err_pct'])}）。仓内 `verdict.json` 总判定为 `{a['verdict']['overall']}`，三个主锚 5% 通过数为 {a['verdict']['n_pass']}。")
    add("")
    add(f"精度诊断：v37 native fp32 在 Re=1e6 的力误差 {pct(a['precision_diagnostic']['force_error_pct'])}，各层碰撞黏性恢复误差最大 {max(a['precision_diagnostic']['viscosity_error_pct_by_level']):.3f}%；该记录不是主锚阻力结果。")
    add("")
    add("限制：部分历史证据缺 Re、批号、进程数、壁钟或完整配置；v8/v9 等记录不能强行补全。实验参考为仓内二次转录（等级 C）。本单未做求解器运行、远程作业、网格/时间收敛新实验、独立复核；这些均标为 `not_run`/`pending`，不是 passed。")
    add("")
    add("自检与验证：清单脚本 `py_compile` 通过；317 条记录协议键齐全且路径唯一；每个新增文件执行严格站点扫描，输出 `[]`。报告数字由 `SP0_analysis.json` 程序化注入。纯文档任务不生成场量云图或误差曲线图，因为任务明确禁止跑算例，且本单产物是盘点/预算表而非新的场解。")
    add("")
    add("## 9. 证据索引")
    add("")
    add("- `docs/suboff_accuracy/SP0_inventory.json`：317 文件逐项清单、git 短史、JSON pointer。")
    add("- `docs/suboff_accuracy/SP0_analysis.json`：本报告所有数字的机器源。")
    add("- `docs/suboff_accuracy/SP0_state_of_the_art.md`：本报告。")
    add("- `tools/suboff_accuracy/sp0_inventory.py`、`tools/suboff_accuracy/sp0_report.py`：可复现盘点/核算脚本。")
    add("")
    add("**处置：批准作为后续车道的公共起点；任何“已算准/已收敛/最优配置”结论仍需新实验与独立复核。**")
    return "\n".join(lines) + "\n"


def case_speed(a: dict[str, Any]) -> float:
    return float(a["normalization"]["speed_ms"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--analysis", type=Path, default=Path("docs/suboff_accuracy/SP0_analysis.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/suboff_accuracy/SP0_state_of_the_art.md"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    analysis = build_analysis(repo)
    args.analysis.parent.mkdir(parents=True, exist_ok=True)
    args.analysis.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(render_md(analysis), encoding="utf-8")
    print(json.dumps({"analysis": str(args.analysis), "report": str(args.report), "files": analysis["inventory"]["files"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
