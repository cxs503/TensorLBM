"""ITTC-1957 摩擦阻力系数与 (1+k) 换算工具。

提供 ITTC-1957 摩擦阻力系数 C_F 计算、形状因子 (1+k) 应用、
以及总阻力系数 C_T 估算功能。

公式:
    C_F = 0.075 / (log10(Re) - 2)^2
    C_T = C_F * (1 + k)

使用示例:
    python tools/suboff_accuracy/x11_ittc_conversion.py --re 11647000 --k-factor 1.075
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Any


def ittcf1957_cf(reynolds: float) -> float:
    """计算 ITTC-1957 摩擦阻力系数。

    Args:
        reynolds: 雷诺数 Re，必须 > 0。

    Returns:
        C_F 值。

    Raises:
        ValueError: 如果 Re <= 0。
    """
    if reynolds <= 0:
        raise ValueError(f"Reynolds number must be positive, got {reynolds}")
    return 0.075 / (math.log10(reynolds) - 2.0) ** 2


def compute_ct(cf: float, k_factor: float = 1.075) -> float:
    """计算总阻力系数 C_T = C_F * (1 + k)。

    Args:
        cf: 摩擦阻力系数 C_F。
        k_factor: 形状因子 (1+k)，默认 1.075（AFF-1 裸艇）。

    Returns:
        C_T 值。
    """
    return cf * k_factor


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """运行换算并返回结果字典。"""
    cf = ittcf1957_cf(args.re)
    ct = compute_ct(cf, args.k_factor)

    result = {
        "reynolds": args.re,
        "k_factor": args.k_factor,
        "cf": cf,
        "ct": ct,
        "formula": "ITTC-1957",
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Result written to {out_path}")

    print(f"Re = {args.re:.2e}")
    print(f"k-factor = {args.k_factor}")
    print(f"C_F = {cf:.8f}")
    print(f"C_T = {ct:.8f}")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--re", type=float, required=True, help="雷诺数 Re")
    p.add_argument("--k-factor", type=float, default=1.075, help="形状因子 (1+k)，默认 1.075")
    p.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
