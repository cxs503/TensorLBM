#!/usr/bin/env python3
"""X108: Independent adversarial audit of X06 stationarity tool on synthetic data."""

import json
import sys
import os
import numpy as np
from datetime import datetime, timezone

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tools.suboff_accuracy.x06_stationarity import check_stationarity

def generate_stationary_series(n=100, mean=0.1, std=0.001, seed=42):
    """Generate a stationary force coefficient series."""
    np.random.seed(seed)
    return mean + np.random.randn(n) * std

def generate_trend_series(n=100, mean=0.1, slope=0.001, seed=42):
    """Generate a series with a linear trend."""
    np.random.seed(seed)
    t = np.arange(n)
    return mean + slope * t + np.random.randn(n) * 0.001

def generate_periodic_series(n=100, mean=0.1, freq=0.1, amp=0.01, seed=42):
    """Generate a series with periodic oscillation."""
    np.random.seed(seed)
    t = np.arange(n)
    return mean + amp * np.sin(2 * np.pi * freq * t) + np.random.randn(n) * 0.001

def generate_high_variance_series(n=100, mean=0.1, std=0.01, seed=42):
    """Generate a series with high variance."""
    np.random.seed(seed)
    return mean + np.random.randn(n) * std

def generate_jump_series(n=100, mean=0.1, jump_idx=50, jump_size=0.02, seed=42):
    """Generate a series with a step jump."""
    np.random.seed(seed)
    series = np.full(n, mean)
    series[jump_idx:] += jump_size
    series += np.random.randn(n) * 0.001
    return series

def to_python(obj):
    """Recursively convert numpy types to Python types."""
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    return obj

def run_audit():
    """Run the X108 audit."""
    results = {
        "lane": "X108",
        "run_id": "x108_synthetic_audit_v1",
        "date": datetime.now(timezone.utc).isoformat(),
        "tests": [],
        "summary": {}
    }
    
    # Test cases: (name, generator, expected_stationary)
    test_cases = [
        ("stationary_1", lambda: generate_stationary_series(100, seed=1), True),
        ("stationary_2", lambda: generate_stationary_series(100, seed=2), True),
        ("stationary_3", lambda: generate_stationary_series(100, seed=3), True),
        ("stationary_4", lambda: generate_stationary_series(100, seed=4), True),
        ("stationary_5", lambda: generate_stationary_series(100, seed=5), True),
        ("stationary_6", lambda: generate_stationary_series(100, seed=6), True),
        ("stationary_7", lambda: generate_stationary_series(100, seed=7), True),
        ("stationary_8", lambda: generate_stationary_series(100, seed=8), True),
        ("stationary_9", lambda: generate_stationary_series(100, seed=9), True),
        ("stationary_10", lambda: generate_stationary_series(100, seed=10), True),
        ("trend", lambda: generate_trend_series(100, slope=0.001), False),
        ("periodic", lambda: generate_periodic_series(100, freq=0.1, amp=0.01), False),
        ("high_var", lambda: generate_high_variance_series(100, std=0.01), False),
        ("jump", lambda: generate_jump_series(100, jump_size=0.02), False),
        ("trend_strong", lambda: generate_trend_series(100, slope=0.005), False),
        ("periodic_strong", lambda: generate_periodic_series(100, freq=0.05, amp=0.05), False),
        ("high_var_strong", lambda: generate_high_variance_series(100, std=0.05), False),
        ("jump_large", lambda: generate_jump_series(100, jump_idx=25, jump_size=0.05), False),
        ("trend_then_stationary", lambda: np.concatenate([generate_trend_series(50, slope=0.002), generate_stationary_series(50, seed=42)]), False),
        ("stationary_then_trend", lambda: np.concatenate([generate_stationary_series(50, seed=42), generate_trend_series(50, slope=0.002)]), False),
    ]
    
    passed = 0
    failed = 0
    
    for name, gen_func, expected_stationary in test_cases:
        series = gen_func()
        try:
            # Assume total_steps=100, warmup_steps=20, flow_through_time=1.0, dt=1.0
            result = check_stationarity(series, total_steps=100, warmup_steps=20, flow_through_time=1.0, dt=1.0)
            is_stationary = bool(result.get('stationary', False))
            
            if is_stationary == expected_stationary:
                passed += 1
                status = "PASS"
            else:
                failed += 1
                status = "FAIL"
                
            results["tests"].append({
                "name": name,
                "expected_stationary": expected_stationary,
                "actual_stationary": is_stationary,
                "status": status,
                "details": to_python({k: v for k, v in result.items() if k not in ['ct_series', 'half1', 'half2']})
            })
        except Exception as e:
            failed += 1
            results["tests"].append({
                "name": name,
                "expected_stationary": expected_stationary,
                "actual_stationary": None,
                "status": "ERROR",
                "error": str(e)
            })
            
    results["summary"] = {
        "total": len(test_cases),
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / len(test_cases) if test_cases else 0
    }
    
    return results

if __name__ == "__main__":
    results = run_audit()
    print(json.dumps(results, indent=2, ensure_ascii=False))
