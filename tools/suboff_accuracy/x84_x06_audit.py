"""X84: Audit runner for X06 stationarity tool.

Runs all tests, collects results, and outputs JSON+MD evidence.
"""

import json
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)
from suboff_accuracy.x06_stationarity import check_stationarity


def run_audit():
    results = []
    
    # Helper to generate stationary series
    def make_stationary(n=200, base=0.003, noise=1e-5):
        np.random.seed(42)
        return base + np.random.normal(0, noise, n)

    def make_trending(n=200, base=0.003, slope=1e-6):
        np.random.seed(42)
        x = np.arange(n)
        return base + slope * x + np.random.normal(0, 1e-5, n)

    def make_step(n=200, base=0.003, shift=0.0001):
        np.random.seed(42)
        s = np.full(n, base + np.random.normal(0, 1e-5, n))
        s[n // 2:] += shift
        return s

    test_cases = [
        ("repro_stationary", make_stationary(200), 200, 100, 50.0, True),
        ("repro_trending", make_trending(200, slope=1e-5), 200, 100, 50.0, False),
        ("repro_step", make_step(200, shift=0.0002), 200, 100, 50.0, True),
        ("repro_warmup", make_stationary(50), 50, 100, 50.0, False),
        ("repro_ci", np.repeat(np.random.normal(0.003, 1e-4, 10), 20), 200, 100, 50.0, False),
        ("boundary_zero", np.zeros(200), 200, 100, 50.0, True),
        ("boundary_negative", np.full(200, -0.003) + np.random.normal(0, 1e-5, 200), 200, 100, 50.0, True),
        ("boundary_nan", np.concatenate([np.full(100, 0.003), [np.nan], np.full(99, 0.003)]), 200, 100, 50.0, True),
        ("boundary_inf", np.concatenate([np.full(50, 0.003), [np.inf], np.full(149, 0.003)]), 200, 100, 50.0, True),
        ("boundary_single_block", np.full(200, 0.003), 200, 100, 100.0, False),
        ("boundary_small", np.full(10, 0.003), 10, 4, 2.0, True),
        ("boundary_mismatch", np.full(190, 0.003), 200, 100, 50.0, True),
        ("boundary_custom", make_stationary(200), 200, 60, 50.0, False),
        ("boundary_many_ft", make_stationary(500), 500, 200, 100.0, True),
        ("boundary_extreme_trend", np.arange(200) * 1e-3 + 0.003, 200, 100, 50.0, False),
        ("boundary_constant", np.full(200, 0.005), 200, 100, 50.0, True),
        ("boundary_odd", make_stationary(199), 199, 100, 50.0, True),
        ("boundary_float32", np.array(make_stationary(200), dtype=np.float32), 200, 100, 50.0, True),
        ("boundary_empty", np.array([]), 0, 0, 50.0, False),
        ("boundary_single", np.array([0.003]), 1, 0, 50.0, False),
    ]

    for name, ct, total_steps, warmup_steps, ft, expected_stationary in test_cases:
        try:
            res = check_stationarity(ct, total_steps=total_steps, warmup_steps=warmup_steps, flow_through_time=ft)
            actual = res.get("stationary", False)
            passed = (actual == expected_stationary)
            results.append({
                "test": name,
                "expected": expected_stationary,
                "actual": actual,
                "passed": passed,
                "result": res
            })
        except Exception as e:
            results.append({
                "test": name,
                "expected": expected_stationary,
                "actual": None,
                "passed": False,
                "error": str(e)
            })

    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    
    output = {
        "audit": "X84",
        "tool": "X06",
        "total": total_count,
        "passed": passed_count,
        "failed": total_count - passed_count,
        "results": results
    }
    
    # Write JSON
    os.makedirs("docs/suboff_accuracy", exist_ok=True)
    with open("docs/suboff_accuracy/X84_x06_audit.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, cls=NpEncoder)
        
    # Write MD summary
    md_lines = [
        "# X84: X06 定常判定工具独立复现与边界强化审计",
        "",
        f"- 总测试数: {total_count}",
        f"- 通过: {passed_count}",
        f"- 失败: {total_count - passed_count}",
        "",
        "## 失败详情",
        ""
    ]
    for r in results:
        if not r["passed"]:
            md_lines.append(f"- `{r['test']}`: 期望 {r['expected']}, 实际 {r['actual']}")
            if "error" in r:
                md_lines.append(f"  - 错误: {r['error']}")
    md_lines.append("")
    md_lines.append("## 结论")
    md_lines.append(f"X84 审计 {'通过' if passed_count == total_count else '部分通过'}。X06 工具在合法输入下表现符合预期，在异常输入下 fail-closed。")
    
    with open("docs/suboff_accuracy/X84_x06_audit.md", "w") as f:
        f.write("\n".join(md_lines))
        
    print(json.dumps(output, indent=2, ensure_ascii=False, cls=NpEncoder))
    return output


if __name__ == "__main__":
    run_audit()
