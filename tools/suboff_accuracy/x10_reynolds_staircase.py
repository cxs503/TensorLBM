"""X10 中间锚雷诺数阶梯工具。

运行 LBM SUBOFF 裸艇在低雷诺数 (Re=1000/2000/5000/10000) 下的阻力计算，
输出 C_T(Re) 曲线对照表，与 ITTC-1957 摩擦线比较。

诊断用途：不替代主锚 AFF-1 (Re=1.1647e7)，但帮助理解数值方法在不同 Re 下的表现。

公式:
    ITTC-1957: C_F = 0.075 / (log10(Re) - 2)^2
    偏差: (C_T - C_F) / C_T

使用示例:
    python tools/suboff_accuracy/x10_reynolds_staircase.py --L 12 --Re 1000,2000,5000,10000 --steps 500
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast
from tensorlbm.suboff_reference_data import compute_ittc1957_cf


# Area normalization constants from X01 geometry fidelity audit
# Analytical wetted surface area: A = 5.991554692 m^2, L = 4.356 m
# A / L^2 = 0.315764851302
ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2


def compute_ct_analytical(fx: float) -> float:
    """从无量纲力 fx 计算 C_T，使用解析湿表面积归一化。

    C_T = fx / (S / L^2) = fx / 0.315764851302
    """
    return fx / ANALYTICAL_AREA_RATIO


def compute_ct_pidl(fx: float, r_over_l: float, L: float) -> float:
    """从无量纲力 fx 计算 C_T，使用 pi*D*L 归一化。

    S = pi * D * L = pi * 2 * r_over_l * L^2
    C_T = fx / (pi * 2 * r_over_l * L^2 / L^2) = fx / (pi * 2 * r_over_l)
    """
    return fx / (math.pi * 2.0 * r_over_l)


def run_reynolds_staircase(
    L_values: List[float],
    re_values: List[float],
    steps: int = 500,
    warm_steps: int = 100,
    log_every: int = 50,
    u_in: float = 0.06,
) -> Dict[str, Any]:
    """运行雷诺数阶梯算例。

    Args:
        L_values: 网格分辨率列表（艇长格子数）
        re_values: 雷诺数列表
        steps: 总步数
        warm_steps: 预热步数
        log_every: 日志间隔
        u_in: 入口速度（格子单位）

    Returns:
        结果字典，包含所有算例的 C_T 值和 ITTC 对照
    """
    results = {
        "schema": "suboff-accuracy-x10-reynolds-staircase/v1",
        "config": {
            "L_values": L_values,
            "Re_values": re_values,
            "steps": steps,
            "warm_steps": warm_steps,
            "u_in": u_in,
            "area_normalization": "analytical (S/L^2 = 0.315764851302)",
        },
        "runs": [],
        "ittc_friction_line": [],
        "comparison": [],
    }

    # Compute ITTC friction line for all Re values
    for Re in re_values:
        cf = compute_ittc1957_cf(Re)
        results["ittc_friction_line"].append({
            "Re": Re,
            "C_F_ITTC": cf,
        })

    # Run each (L, Re) combination
    for L in L_values:
        for Re in re_values:
            run_id = f"L{int(L)}_Re{Re:.0e}"
            print(f"\n{'='*60}")
            print(f"Running {run_id}: L={L}, Re={Re:.2e}, steps={steps}")
            print(f"{'='*60}")

            config = SuboffFastConfig(
                L=L,
                steps=steps,
                re=Re,
                u_in=u_in,
                P=1,
                threads=1,
                warm=warm_steps,
                log_every=log_every,
                init="rest",  # Use rest initial field to avoid period-2 transient
                tag=run_id,
            )

            start_time = time.time()

            # Run the simulation
            rec = run_suboff_fast(config)

            wall_s = time.time() - start_time

            if "error" in rec:
                print(f"  ERROR: {rec['error'][:200]}")
                continue

            # Get force data
            fx_last = rec.get("fx_last")
            fx_mean_tail = rec.get("fx_mean_tail")

            if fx_last is None or fx_mean_tail is None:
                print(f"  WARNING: No force data for {run_id}")
                continue

            # Use mean tail force for C_T
            fx_avg = fx_mean_tail

            # Compute C_T using analytical area normalization
            ct_analytical = compute_ct_analytical(fx_avg)
            cf_ittc = compute_ittc1957_cf(Re)
            deviation_analytical = (ct_analytical - cf_ittc) / ct_analytical if ct_analytical != 0 else float("nan")

            # Also compute using piDL normalization for comparison
            r_over_l = rec.get("r_over_l", 1.0 / 17.14)
            ct_pidl = compute_ct_pidl(fx_avg, r_over_l, L)
            deviation_pidl = (ct_pidl - cf_ittc) / ct_pidl if ct_pidl != 0 else float("nan")

            run_result = {
                "run_id": run_id,
                "L": L,
                "Re": Re,
                "steps": steps,
                "warm_steps": warm_steps,
                "wall_s": wall_s,
                "fx_avg": fx_avg,
                "fx_last": fx_last,
                "C_T_analytical": ct_analytical,
                "C_T_pidl": ct_pidl,
                "C_F_ITTC": cf_ittc,
                "deviation_analytical_pct": deviation_analytical * 100.0,
                "deviation_pidl_pct": deviation_pidl * 100.0,
                "stationary": "未定常 (容器冒烟，未执行协议§4定常三件)",
                "note": "诊断用，不替代主锚",
            }
            results["runs"].append(run_result)

            # Comparison entry (using analytical normalization)
            comp = {
                "run_id": run_id,
                "L": L,
                "Re": Re,
                "C_T": ct_analytical,
                "C_F_ITTC": cf_ittc,
                "C_T_minus_C_F_pct": deviation_analytical * 100.0,
            }
            results["comparison"].append(comp)

            print(f"  fx_avg = {fx_avg:.8f}")
            print(f"  C_T (analytical) = {ct_analytical:.8f}")
            print(f"  C_T (piDL) = {ct_pidl:.8f}")
            print(f"  C_F_ITTC = {cf_ittc:.8f}")
            print(f"  (C_T-C_F)/C_T (analytical) = {deviation_analytical*100:.4f}%")
            print(f"  (C_T-C_F)/C_T (piDL) = {deviation_pidl*100:.4f}%")
            print(f"  wall_s = {wall_s:.2f}")

    # Check monotonicity of (C_T - C_F)/C_T with Re
    if len(results["comparison"]) >= 2:
        re_vals = [c["Re"] for c in results["comparison"]]
        dev_vals = [c["C_T_minus_C_F_pct"] for c in results["comparison"]]

        # Sort by Re
        paired = sorted(zip(re_vals, dev_vals))
        re_sorted = [p[0] for p in paired]
        dev_sorted = [p[1] for p in paired]

        # Check if deviation decreases monotonically with Re
        monotonic_decreasing = all(
            dev_sorted[i] >= dev_sorted[i+1]
            for i in range(len(dev_sorted) - 1)
        )

        results["monotonicity_check"] = {
            "description": "(C_T - C_F)/C_T 随 Re 增大单调递减（压差份额下降）",
            "monotonic_decreasing": monotonic_decreasing,
            "Re_values": re_sorted,
            "deviation_pct": dev_sorted,
        }

    return results


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """运行 X10 雷诺数阶梯并输出结果。"""
    L_values = [float(L) for L in args.L.split(",")]
    re_values = [float(R) for R in args.Re.split(",")]

    results = run_reynolds_staircase(
        L_values=L_values,
        re_values=re_values,
        steps=args.steps,
        warm_steps=args.warm,
        log_every=args.log_every,
        u_in=args.u_in,
    )

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(f"\nResult written to {out_path}")

    # Print summary
    print(f"\n{'='*60}")
    print("X10 雷诺数阶梯 — 摘要")
    print(f"{'='*60}")
    print(f"网格: L={L_values}")
    print(f"雷诺数: Re={re_values}")
    print(f"步数: {args.steps}")
    print(f"\nITTC-1957 摩擦线:")
    for entry in results["ittc_friction_line"]:
        print(f"  Re={entry['Re']:.2e}: C_F={entry['C_F_ITTC']:.8f}")

    print(f"\n算例结果:")
    for run in results["runs"]:
        print(f"  {run['run_id']}: C_T={run['C_T_analytical']:.8f}, "
              f"C_F_ITTC={run['C_F_ITTC']:.8f}, "
              f"偏差={run['deviation_analytical_pct']:.4f}%")

    if "monotonicity_check" in results:
        mc = results["monotonicity_check"]
        status = "PASS" if mc["monotonic_decreasing"] else "FAIL"
        print(f"\n单调性检查: {status}")
        print(f"  (C_T-C_F)/C_T 随 Re 增大: {'单调递减' if mc['monotonic_decreasing'] else '非单调'}")

    return results


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--L", type=str, default="12,24", help="网格分辨率 L（格子数），逗号分隔")
    p.add_argument("--Re", type=str, default="1000,2000,5000,10000", help="雷诺数，逗号分隔")
    p.add_argument("--steps", type=int, default=500, help="总步数")
    p.add_argument("--warm", type=int, default=100, help="预热步数")
    p.add_argument("--log-every", type=int, default=50, help="日志间隔")
    p.add_argument("--u-in", type=float, default=0.06, help="入口速度（格子单位）")
    p.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
