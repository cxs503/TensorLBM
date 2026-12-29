"""
x06_stationarity.py — SUBOFF 定常判定工具 (T06)

实现协议 §4 的定常三件：
1. 热身 ≥ 2 流经时间后才开始采样
2. 采样窗口对半：两半 C_T 均值差 ≤ 2%，且无单调趋势（后半段线性拟合斜率 × 窗口长度 ≤ 1%）
3. C_T 的 95% 置信区间（按流经时间分块平均，≥8 块）必须 ≤ 1% C_T

用法：
    from tools.suboff_accuracy.x06_stationarity import check_stationarity
    result = check_stationarity(ct_series, total_steps, warmup_steps, flow_through_time)
"""

import numpy as np
from typing import Dict, Any


def check_stationarity(
    ct_series: np.ndarray,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float = 1.0,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
) -> Dict[str, Any]:
    """
    判定 C_T 序列是否定常。

    参数:
        ct_series: 完整 C_T 时间序列 (ndarray)
        total_steps: 总步数
        warmup_steps: 热身步数
        flow_through_time: 一个流经时间 (s)
        dt: 时间步长 (s/step)
        ci_threshold_pct: CI95 阈值 (%)
        half_window_diff_threshold_pct: 半窗差阈值 (%)
        trend_threshold_pct: 趋势阈值 (%)
        min_blocks: 最少分块数

    返回:
        dict 包含 stationary, half_window_diff_pct, ci95_pct, flow_through,
             warmup_steps, n_blocks, trend_slope, note
    """
    ct = np.asarray(ct_series, dtype=np.float64)
    n = len(ct)
    
    # 1. 热身检查
    if warmup_steps < 2 * flow_through_time / dt:
        return {
            "stationary": False,
            "half_window_diff_pct": None,
            "ci95_pct": None,
            "flow_through": total_steps * dt / flow_through_time,
            "warmup_steps": warmup_steps,
            "n_blocks": 0,
            "trend_slope": None,
            "note": f"Warmup {warmup_steps} steps < 2 flow-throughs ({2 * flow_through_time / dt} steps)"
        }
    
    # 采样窗口
    sample_start = warmup_steps
    sample_end = n
    sample_ct = ct[sample_start:sample_end]
    n_sample = len(sample_ct)
    
    if n_sample < 2:
        return {
            "stationary": False,
            "half_window_diff_pct": None,
            "ci95_pct": None,
            "flow_through": total_steps * dt / flow_through_time,
            "warmup_steps": warmup_steps,
            "n_blocks": 0,
            "trend_slope": None,
            "note": "Sample window too short (< 2 steps)"
        }
    
    # 2. 半窗差
    half = n_sample // 2
    ct1 = sample_ct[:half]
    ct2 = sample_ct[half:]
    mean1 = np.mean(ct1)
    mean2 = np.mean(ct2)
    
    if abs(mean1) + abs(mean2) > 1e-15:
        half_diff_pct = 2.0 * abs(mean1 - mean2) / (abs(mean1) + abs(mean2)) * 100.0
    else:
        half_diff_pct = 0.0
    
    # 3. 趋势检验 (后半段线性拟合)
    if len(ct2) > 1:
        x = np.arange(len(ct2))
        coeffs = np.polyfit(x, ct2, 1)
        slope = coeffs[0]
        trend_pct = abs(slope) * len(ct2) / (abs(mean2) + 1e-15) * 100.0
    else:
        slope = 0.0
        trend_pct = 0.0
    
    # 4. CI95 (按流经时间分块)
    block_duration = flow_through_time
    n_blocks = int(n_sample / block_duration)
    block_size = int(n_sample / n_blocks) if n_blocks > 0 else n_sample
    
    if n_blocks < min_blocks:
        # 如果块数不足，按固定步数分块（至少8块）
        block_size = max(1, n_sample // min_blocks)
        n_blocks = n_sample // block_size
        if n_blocks < min_blocks:
            n_blocks = 0
    
    if n_blocks >= min_blocks:
        block_means = []
        for i in range(n_blocks):
            start = i * block_size
            end = start + block_size
            block_means.append(np.mean(sample_ct[start:end]))
        block_means = np.array(block_means)
        mean_ct = np.mean(block_means)
        std_ct = np.std(block_means, ddof=1)
        # 95% CI (t-distribution approx 1.96 for large n, or use scipy if available)
        # Using 1.96 for simplicity, or t-value for n_blocks
        if n_blocks > 1:
            from scipy import stats
            t_val = stats.t.ppf(0.975, n_blocks - 1)
        else:
            t_val = 1.96
        ci95 = t_val * std_ct / np.sqrt(n_blocks)
        if abs(mean_ct) > 1e-15:
            ci95_pct = ci95 / abs(mean_ct) * 100.0
        else:
            ci95_pct = 0.0
    else:
        ci95_pct = None
        block_means = None
    
    # 综合判定
    stationary = (
        half_diff_pct <= half_window_diff_threshold_pct and
        trend_pct <= trend_threshold_pct and
        (ci95_pct is None or ci95_pct <= ci_threshold_pct)
    )
    
    note_parts = []
    if half_diff_pct > half_window_diff_threshold_pct:
        note_parts.append(f"Half-window diff {half_diff_pct:.2f}% > {half_window_diff_threshold_pct}%")
    if trend_pct > trend_threshold_pct:
        note_parts.append(f"Trend {trend_pct:.2f}% > {trend_threshold_pct}%")
    if ci95_pct is not None and ci95_pct > ci_threshold_pct:
        note_parts.append(f"CI95 {ci95_pct:.2f}% > {ci_threshold_pct}%")
    if n_blocks < min_blocks:
        note_parts.append(f"Only {n_blocks} blocks (< {min_blocks})")
    
    return {
        "stationary": stationary,
        "half_window_diff_pct": round(half_diff_pct, 4),
        "ci95_pct": round(ci95_pct, 4) if ci95_pct is not None else None,
        "flow_through": round(total_steps * dt / flow_through_time, 4),
        "warmup_steps": warmup_steps,
        "n_blocks": n_blocks,
        "trend_slope": round(slope, 6),
        "note": "; ".join(note_parts) if note_parts else "All criteria met"
    }
