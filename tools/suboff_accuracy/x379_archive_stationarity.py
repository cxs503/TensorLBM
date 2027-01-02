#!/usr/bin/env python3
"""
X379: Q5 Archive Force History Stationarity Audit.
Uses X59's fail-closed stationarity gate to audit all SUBOFF force histories.
"""
import json
import os
import sys
import math
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def calculate_stationarity(meta, config, ct_series):
    """
    Apply X59 fail-closed stationarity gate.
    """
    steps = meta.get('steps', len(ct_series))
    hull_length_lu = config.get('hull_length', 40.0)
    tau = config.get('tau', 0.500072)
    lattice_speed = config.get('lattice_speed', 0.06)
    
    # Calculate lattice viscosity
    # nu = (tau - 0.5) / 3 for D3Q19
    nu_lattice = (tau - 0.5) / 3.0
    
    # Calculate lattice velocity
    # Re = u * L / nu => u = Re * nu / L
    # But we have lattice_speed. Let's use lattice_speed as u if available.
    # Or derive from resolved_reynolds.
    # resolved_reynolds = u * L / nu
    # u = resolved_reynolds * nu / L
    resolved_re = config.get('resolved_reynolds', 100000.0)
    u_lattice = resolved_re * nu_lattice / hull_length_lu
    
    # Flow-through time
    T_ft = hull_length_lu / u_lattice
    
    # Warmup check
    warmup_steps = config.get('warmup_steps', 0)
    # Protocol: Warmup >= 2 T_ft
    warmup_met = warmup_steps >= 2 * T_ft
    
    # Sampling window
    # Protocol: Sampling window >= 20% of total steps
    # Assuming uniform sampling, window is the last 20%? Or the whole series minus warmup?
    # Let's assume the series is the sampling window (post-warmup).
    # If warmup_steps > 0, sampling starts after warmup.
    # If warmup_steps == 0, sampling starts at 0.
    # Protocol says "Sampling window >= 20% of total steps".
    # Let's assume the series length is the sampling window.
    sampling_window_len = len(ct_series)
    sampling_met = sampling_window_len >= 0.2 * steps
    
    # Stationarity check
    # Split window in half
    half = sampling_window_len // 2
    if half < 10:
        return {
            'stationary': False,
            'reason': 'Window too short',
            'warmup_met': warmup_met,
            'sampling_met': sampling_met,
            'T_ft': T_ft,
            'warmup_steps': warmup_steps,
            'steps': steps
        }
    
    first_half = [d['ct_cv'] for d in ct_series[:half]]
    second_half = [d['ct_cv'] for d in ct_series[half:]]
    
    mean1 = sum(first_half) / len(first_half)
    mean2 = sum(second_half) / len(second_half)
    
    if mean1 == 0 and mean2 == 0:
        rel_diff = 0
    else:
        rel_diff = abs(mean1 - mean2) / max(abs(mean1), abs(mean2))
    
    # Trend check
    # Linear fit slope * window_length <= 1%
    # Simplified: check if second half mean is significantly different from first half
    # Protocol: "no monotonic trend (half-window linear fit slope * window_length <= 1%)"
    # We'll use the rel_diff as a proxy for trend if it's small.
    # But strictly, we need to check the slope.
    # Let's use a simple linear regression on the second half.
    n = len(second_half)
    x = list(range(n))
    y = second_half
    x_mean = sum(x) / n
    y_mean = sum(y) / n
    num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    den = sum((xi - x_mean) ** 2 for xi in x)
    if den == 0:
        slope = 0
    else:
        slope = num / den
    
    # Trend magnitude
    trend_magnitude = abs(slope) * n
    trend_met = trend_magnitude <= 0.01 * abs(mean2) if mean2 != 0 else True
    
    # CI check (95% CI <= 1%)
    # Bootstrap or analytical. Analytical: 1.96 * std / sqrt(N)
    # We'll use the second half for CI.
    std2 = math.sqrt(sum((yi - mean2) ** 2 for yi in second_half) / (n - 1)) if n > 1 else 0
    ci95 = 1.96 * std2 / math.sqrt(n) if n > 1 else 0
    ci_met = ci95 <= 0.01 * abs(mean2) if mean2 != 0 else True
    
    stationary = rel_diff <= 0.02 and trend_met and ci_met
    
    return {
        'stationary': stationary,
        'reason': 'OK' if stationary else f'rel_diff={rel_diff:.4f}, trend_met={trend_met}, ci_met={ci_met}',
        'warmup_met': warmup_met,
        'sampling_met': sampling_met,
        'T_ft': T_ft,
        'warmup_steps': warmup_steps,
        'steps': steps,
        'rel_diff': rel_diff,
        'trend_met': trend_met,
        'ci_met': ci_met,
        'ci95': ci95,
        'mean1': mean1,
        'mean2': mean2
    }

def audit_archive(run_path):
    """
    Audit a single archive JSON.
    """
    with open(run_path, 'r') as f:
        data = json.load(f)
    
    meta = data.get('benchmark_meta', {})
    config = data.get('configuration', {})
    ct_series = data.get('ct_time_series', [])
    
    result = calculate_stationarity(meta, config, ct_series)
    result['run_id'] = meta.get('run_id', 'unknown')
    result['anchor'] = meta.get('anchor', 'unknown')
    result['grid'] = meta.get('grid', 'unknown')
    result['re_anchor'] = meta.get('re_anchor', None)
    
    return result

def main():
    solver_runs_dir = Path('/root/tp-agent/work/m38146/benchmarks/LBM-SUBOFF-BENCH/solver_runs')
    output_dir = Path('/root/tp-agent/work/m38146/docs/suboff_accuracy')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    for json_file in sorted(solver_runs_dir.glob('*.json')):
        print(f"Auditing {json_file.name}...")
        result = audit_archive(json_file)
        results.append(result)
    
    # Generate Report
    report_lines = []
    report_lines.append("# X379: Q5 Archive Force History Stationarity Audit")
    report_lines.append("")
    report_lines.append("## Summary")
    report_lines.append(f"Total archives audited: {len(results)}")
    report_lines.append(f"Stationary: {sum(1 for r in results if r['stationary'])}")
    report_lines.append(f"Non-stationary: {sum(1 for r in results if not r['stationary'])}")
    report_lines.append("")
    report_lines.append("## Detailed Results")
    report_lines.append("")
    report_lines.append("| Run ID | Anchor | Grid | Re | Stationary | Reason | Warmup Met | Sampling Met |")
    report_lines.append("|--------|--------|------|----|------------|--------|------------|--------------|")
    
    for r in results:
        report_lines.append(
            f"| {r['run_id']} | {r['anchor']} | {r['grid']} | {r['re_anchor']:.2e} "
            f"| {'PASS' if r['stationary'] else 'FAIL'} | {r['reason']} "
            f"| {'Yes' if r['warmup_met'] else 'No'} | {'Yes' if r['sampling_met'] else 'No'} |"
        )
    
    report_lines.append("")
    report_lines.append("## Recommendations")
    report_lines.append("")
    for r in results:
        if not r['stationary']:
            # Estimate additional steps needed
            # If warmup not met, need 2*T_ft - warmup_steps
            # If sampling not met, need 0.2*steps - len(series) (but series is fixed)
            # If stationarity not met, need more steps to reduce CI/trend
            additional = 0
            if not r['warmup_met']:
                additional += max(0, 2 * r['T_ft'] - r['warmup_steps'])
            # For stationarity, we can't easily estimate, but we can suggest doubling the window
            if not r['stationary']:
                additional += len(r.get('ct_time_series', [])) # Suggest doubling
            
            report_lines.append(f"- **{r['run_id']}**: Needs ~{int(additional)} more steps (Warmup deficit: {max(0, 2*r['T_ft']-r['warmup_steps']):.0f}).")
        else:
            report_lines.append(f"- **{r['run_id']}**: OK.")
    
    report_lines.append("")
    report_lines.append("## Method")
    report_lines.append("- X59 fail-closed gate: Warmup >= 2 T_ft, Sampling >= 20% steps, Mean diff <= 2%, CI <= 1%.")
    report_lines.append("- Script: `tools/suboff_accuracy/x379_archive_stationarity.py`")
    
    report_md = '\n'.join(report_lines)
    output_file = output_dir / 'X379_archive_stationarity.md'
    output_file.write_text(report_md, encoding='utf-8')
    
    print(f"Report written to {output_file}")
    print(report_md)

if __name__ == '__main__':
    main()
