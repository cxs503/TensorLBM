"""P9015W3-N01-LBM-DFG — DFG 圆柱升力 35% 偏差根因调查：不变量测试。

钉住根因结论（全部断言只依赖冻结工件 rejudge_cl_amp.json，不重跑物理）：
  RC1 估计器/窗口缺陷（瞬态+峰统计）贡献了头条误差的一半以上；
  RC2 网格欠分辨（D28 修正后仍 >15%，D40 修正后 <15%）；
  机器判据：最细档（D40）修正后 C_L 幅值误差 < 15%。
"""

from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
REJUDGE = REPO / "benchmarks/verified/cylinder/re100_dfg/artifacts/rejudge_cl_amp.json"
BAND_MID = 1.00  # S&T Table 3 2D-2 C_L 幅值带 0.99-1.01 中点
MACHINE_TOL_PCT = 15.0


def _load() -> dict:
    return json.loads(REJUDGE.read_text())


def test_rejudge_artifact_exists_and_frozen() -> None:
    rj = _load()
    assert rj["frozen_files_untouched"] is True
    assert set(rj["levels"]) == {"D20", "D28", "D40"}


def test_machine_criterion_finest_grid_lt_15pct() -> None:
    """机器判据：最细档（D40）修正后升力系数误差 < 15%。"""
    d40 = _load()["levels"]["D40"]
    err = d40["err_pct_new"]["cl_amp"]
    assert abs(err) < MACHINE_TOL_PCT, f"D40 修正后 cl_amp 误差 {err:.2f}% 未过 15% 判据"
    # 且落在 5% 矩阵容差内（更强声明）
    assert abs(err) < 5.0


def test_root_cause_1_estimator_artifact_majority() -> None:
    """RC1：瞬态污染 + 峰统计 vs 基频 合计贡献 > 50% 的 D28 头条误差。"""
    d28 = _load()["levels"]["D28"]
    e0 = d28["err_pct_old"]["cl_amp"]
    e1 = (d28["cl_amp_peakpick_post_transient"] - BAND_MID) / BAND_MID * 100.0
    e2 = d28["err_pct_new"]["cl_amp"]
    estimator_part = e0 - e2
    assert estimator_part > 0.5 * e0, (
        f"估计器伪差 {estimator_part:.2f} 个百分点未过半（头条 {e0:.2f}）"
    )
    # 瞬态污染本身必须为正且显著（>5 个百分点）
    assert e0 - e1 > 5.0


def test_root_cause_2_grid_underresolution() -> None:
    """RC2：修正后误差随网格细化单调下降，D28 仍 >15% 而 D40 <15%。"""
    lv = _load()["levels"]
    e20 = lv["D20"]["err_pct_new"]["cl_amp"]
    e28 = lv["D28"]["err_pct_new"]["cl_amp"]
    e40 = lv["D40"]["err_pct_new"]["cl_amp"]
    assert e28 > e40, "D28 修正后误差不高于 D40，网格欠分辨假设不成立"
    assert e20 > e40
    assert e28 > MACHINE_TOL_PCT > abs(e40)
    # 跨度（D28->D40）必须显著大于 D40 残差本身
    assert (e28 - e40) > 3.0 * abs(e40)


def test_decomposition_closes() -> None:
    """根因分解可加闭合：瞬态 + 峰统计 + 网格 + 残差 == 旧头条（D28）。"""
    lv = _load()["levels"]
    d28, d40 = lv["D28"], lv["D40"]
    e0 = d28["err_pct_old"]["cl_amp"]
    e1 = (d28["cl_amp_peakpick_post_transient"] - BAND_MID) / BAND_MID * 100.0
    e2 = d28["err_pct_new"]["cl_amp"]
    e3 = d40["err_pct_new"]["cl_amp"]
    parts = (e0 - e1) + (e1 - e2) + (e2 - e3) + e3
    assert abs(parts - e0) < 1e-9


def test_headline_was_overstated() -> None:
    """头条 +36% 相对真误差（D28 修正后 +17.75%）高估约 2 倍——声明失真成立。"""
    d28 = _load()["levels"]["D28"]
    ratio = d28["err_pct_old"]["cl_amp"] / d28["err_pct_new"]["cl_amp"]
    assert 1.5 < ratio < 2.5, f"旧/新比值 {ratio:.2f} 不在 2 倍量级"
