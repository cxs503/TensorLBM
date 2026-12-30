#!/usr/bin/env python3
"""X217 — 软边界带宽 eps 敏感度区分实验（可复现脚本）。

运行 3 组容器微型算例（L=20, Re=1000, u_in=0.06, init=rest, 5000 步，eps=0.3/0.5/0.8），
量化 C_T 对 eps 的敏感度（spread 与弹性），判断 eps 带宽误差是否需进 SP1 误差预算。

用法：
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x217_eps_sensitivity.py

输出：
    /tmp/x217_runs/L20_eps{0.3,0.5,0.8}_5000.txt（力史）
    stdout：SRES JSON 行 + 敏感度分析
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

EPS_VALUES = [0.3, 0.5, 0.8]
L = 20
RE = 1000.0
U_IN = 0.06
STEPS = 5000
LOG_EVERY = 500
OUT_DIR = Path("/tmp/x217_runs")


def run_one(eps: float) -> dict:
    """Run one eps case and return the SRES dict."""
    out_file = OUT_DIR / f"L20_eps{eps}_5000.txt"
    cmd = [
        sys.executable, "-m", "tensorlbm.suboff_fast_cpu",
        "--L", str(L),
        "--re", str(RE),
        "--u-in", str(U_IN),
        "--init", "rest",
        "--eps", str(eps),
        "--steps", str(STEPS),
        "--log-every", str(LOG_EVERY),
        "--tag", f"x217_L20_eps{eps}_5000",
        "--fx-file", str(out_file),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    for line in result.stdout.splitlines():
        if line.startswith("SRES "):
            return json.loads(line[5:])
    raise RuntimeError(f"No SRES line for eps={eps}: {result.stdout[-500:]}")


def analyze(results: list[dict]) -> dict:
    """Compute spread and elasticity."""
    fx = [r["fx_last"] for r in results]
    eps = [r["eps"] for r in results]
    spread = (max(fx) - min(fx)) / (sum(fx) / len(fx))
    # Elasticity: d ln C_T / d ln eps (log-log slope, 2-point)
    elasticity = math.log(fx[-1] / fx[0]) / math.log(eps[-1] / eps[0])
    return {
        "fx_last": dict(zip([str(e) for e in eps], fx)),
        "spread_pct": spread * 100,
        "elasticity_dlnCT_dlneps": elasticity,
        "hypothesis_falsified": spread > 0.01,  # >1% spread
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for eps in EPS_VALUES:
        print(f"Running eps={eps} ...", flush=True)
        r = run_one(eps)
        results.append(r)
        print(f"  fx_last={r['fx_last']:.6e}, bbox_cells={r['bbox_cells']}", flush=True)
    analysis = analyze(results)
    print("\n=== Analysis ===")
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
