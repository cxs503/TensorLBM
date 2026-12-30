#!/usr/bin/env python3
"""X147 SUBOFF 流式方法 (slice vs roll) 对 C_T 的敏感度微型区分实验。

背景
----
SUBOFF 生产快速路径 ``tensorlbm.suboff_fast_cpu`` 的流式 (streaming) 有两种
受校验实现 (``SuboffFastConfig.stream``)：

* ``"slice"`` —— 按方向切片拷贝 (生产默认)；
* ``"roll"``  —— 逐方向 ``torch.roll``。

两者在数学上是同一 D3Q19 格子玻尔兹曼流式。本工具在**单算例**上仅切换
``stream`` 一个变量，量化两臂总阻力系数 C_T 的相对差，为 SUBOFF 误差预算
补一个「数值方法 (流式实现)」误差源的数据点。

H1-H8 八条车道分别覆盖网格/壁面/Ma·u_in/远场边界/面积归一化/表观误差/
SGS 黏性/跨批次硬件；流式实现这一数值方法误差源此前未被任何车道覆盖。

判据 (预注册 prereg/X147.json，盲预测先行)
------------------------------------------
* 相对差 ``|C_T(slice)-C_T(roll)| / C_T(slice) <= 1e-6``  -> 判「等价」(负结果入账)；
* ``> 1e-6`` -> 报告差值量级与方向，标记为流式实现缺陷/边界处理差异候选。

只报总力 C_T；每臂带定常三件 (fx_mean_tail / fx_min_tail / fx_max_tail + 尾窗)；
未定常写「未定常」。归一化口径：解析裸艇湿表面积 S/L^2 = 0.315764851302
(与 examples/suboff_experimental_resistance.py 一致)。

用法
----
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x147_stream_mode_sensitivity.py \
        --L 40 --Re 1000 --steps 60 --out docs/suboff_accuracy/X147_stream_mode_sensitivity.json
    # 加 --check 时按预注册判据退出 (等价 rc=0，不等价 rc=1)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Add src to path for imports (repo-relative, no site info)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402

# 解析裸艇湿表面积归一化常数 (X01 几何保真审计 / SP0 统一口径)
ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2

# 预注册判据 (prereg/X147.json)
EQUIV_TOL = 1e-6


def compute_ct(fx: float) -> float:
    """从无量纲力 fx 计算 C_T，使用解析湿表面积归一化 (S/L^2)。"""
    return fx / ANALYTICAL_AREA_RATIO


def run_arm(stream: str, *, L: float, re: float, u_in: float, steps: int,
            warm: int, P: int, tag: str) -> dict:
    """跑单臂 (固定除 stream 外全部配置)，返回结构化记录。"""
    cfg = SuboffFastConfig(
        L=L,
        steps=steps,
        re=re,
        u_in=u_in,
        P=P,
        stream=stream,
        warm=warm,
        tag=tag,
    )
    t0 = time.perf_counter()
    rec = run_suboff_fast(cfg)
    wall = round(time.perf_counter() - t0, 2)
    if not rec.get("finite", False):
        raise RuntimeError(f"arm {stream}: non-finite field, result invalid")
    fx = rec.get("fx_mean_tail")
    if fx is None:
        raise RuntimeError(f"arm {stream}: no force history")
    return {
        "stream": stream,
        "fx_mean_tail": fx,
        "fx_min_tail": rec.get("fx_min_tail"),
        "fx_max_tail": rec.get("fx_max_tail"),
        "fx_last": rec.get("fx_last"),
        "C_T": compute_ct(fx),
        "finite": rec.get("finite"),
        "tau": rec.get("tau"),
        "grid": rec.get("grid"),
        "n_cells": rec.get("n_cells"),
        "ms_per_step": rec.get("ms_per_step"),
        "wall_s": wall,
        "steps": rec.get("steps"),
        "warm": rec.get("warm"),
        "u_in": rec.get("u_in"),
        "re": rec.get("re"),
        "eps": rec.get("eps"),
        "init": rec.get("init"),
        "gemm_backend": rec.get("gemm_backend"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=float, default=40.0)
    ap.add_argument("--Re", type=float, default=1000.0)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--P", type=int, default=1)
    ap.add_argument("--out", type=str,
                    default="docs/suboff_accuracy/X147_stream_mode_sensitivity.json")
    ap.add_argument("--check", action="store_true",
                    help="按预注册判据退出：等价 rc=0，不等价 rc=1")
    args = ap.parse_args(argv)

    base = {
        "L": args.L, "re": args.Re, "u_in": args.u_in,
        "steps": args.steps, "warm": args.warm, "P": args.P,
    }
    print(f"[X147] base config: {base}", flush=True)

    t0 = time.perf_counter()
    arm_slice = run_arm("slice", **base, tag="x147-slice")
    print(f"[X147] slice done: C_T={arm_slice['C_T']:.8e} wall={arm_slice['wall_s']}s", flush=True)
    arm_roll = run_arm("roll", **base, tag="x147-roll")
    print(f"[X147] roll  done: C_T={arm_roll['C_T']:.8e} wall={arm_roll['wall_s']}s", flush=True)

    ct_s = arm_slice["C_T"]
    ct_r = arm_roll["C_T"]
    rel_diff = abs(ct_s - ct_r) / abs(ct_s) if ct_s != 0 else float("inf")
    equivalent = rel_diff <= EQUIV_TOL

    # 定常三件 (尾窗 = 最后 10% 步)：两臂各自报告；未定常写「未定常」
    def stationarity(arm):
        lo, hi, mean = arm["fx_min_tail"], arm["fx_max_tail"], arm["fx_mean_tail"]
        spread = (hi - lo) / abs(mean) if mean else float("inf")
        # 微型 60 步算例尾窗仅 6 步，不做正式定常判定，如实标「未定常(微型尾窗)」
        return {
            "fx_mean_tail": mean, "fx_min_tail": lo, "fx_max_tail": hi,
            "tail_rel_spread": spread,
            "stationary": "未定常(微型尾窗, 仅 6 步, 不作正式定常判定)",
        }

    result = {
        "schema": "suboff-accuracy-x147-stream-mode-sensitivity/v1",
        "lane": "X147",
        "prereg": "prereg/X147.json",
        "config": dict(base, area_normalization="analytical (S/L^2 = 0.315764851302)"),
        "arms": {"slice": arm_slice, "roll": arm_roll},
        "stationarity": {"slice": stationarity(arm_slice), "roll": stationarity(arm_roll)},
        "comparison": {
            "C_T_slice": ct_s,
            "C_T_roll": ct_r,
            "abs_diff": abs(ct_s - ct_r),
            "rel_diff": rel_diff,
            "equiv_tol": EQUIV_TOL,
            "equivalent": equivalent,
            "verdict": ("等价 (负结果入账：流式实现非误差源)" if equivalent
                        else "不等价 (流式实现缺陷/边界处理差异候选)"),
        },
        "wall_s_total": round(time.perf_counter() - t0, 2),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[X147] rel_diff={rel_diff:.3e} equivalent={equivalent} -> {out}", flush=True)

    if args.check:
        return 0 if equivalent else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
