"""
X11: ITTC-1957 friction line, (1+k) decomposition, and uncertainty propagation.

This module provides pure-mathematical tools for ship resistance analysis,
specifically targeting the SUBOFF benchmark context.

Functions:
    ittc1957_cf(Re): Calculate ITTC-1957 friction coefficient.
    decompose_ct(ct, re, k1=1.075): Decompose total resistance coefficient.
    propagate_cf_uncertainty(Re, d_Re): Propagate uncertainty through C_F.

The legacy ittcf1957_cf and compute_ct functions remain available, along
with the --re, --k-factor and --output command-line arguments.
"""

import argparse
import math
from pathlib import Path
from typing import Any, Dict


def ittc1957_cf(Re: float) -> float:
    """
    Calculate the ITTC-1957 friction line coefficient.
    
    Formula: C_F = 0.075 / (log10(Re) - 2)^2
    
    Args:
        Re: Reynolds number based on length. Must be > 100.
        
    Returns:
        Friction coefficient C_F.
    """
    if Re <= 100:
        raise ValueError("Reynolds number must be > 100 for ITTC-1957 formula.")
    log_re = math.log10(Re)
    denom = (log_re - 2.0) ** 2
    if denom == 0:
        raise ValueError("Reynolds number results in zero denominator.")
    return 0.075 / denom


def decompose_ct(ct: float, re: float, k1: float = 1.075) -> dict:
    """
    Decompose total resistance coefficient C_T into friction and form factors.
    
    C_W = C_T / (1 + k)  (Wave-making + residual)
    C_F = ITTC-1957 friction line
    
    Args:
        ct: Total resistance coefficient.
        re: Reynolds number.
        k1: Form factor (1+k). Default 1.075 for SUBOFF AFF-1.
        
    Returns:
        Dictionary with 'cf', 'cw', 'cf_ratio', 'cw_ratio'.
    """
    cf = ittc1957_cf(re)
    cw = ct / k1
    return {
        "cf": cf,
        "cw": cw,
        "cf_ratio": cf / ct if ct != 0 else None,
        "cw_ratio": cw / ct if ct != 0 else None
    }


def propagate_cf_uncertainty(Re: float, d_Re: float) -> float:
    """
    Propagate uncertainty in Reynolds number through ITTC-1957 C_F formula.
    
    dC_F = |dC_F/dRe| * d_Re
    dC_F/dRe = -0.15 / (Re * (log10(Re) - 2)^3 * ln(10))
    
    Args:
        Re: Reynolds number.
        d_Re: Absolute uncertainty in Re.
        
    Returns:
        Absolute uncertainty in C_F.
    """
    if Re <= 100:
        raise ValueError("Reynolds number must be > 100.")
    log_re = math.log10(Re)
    denom = (log_re - 2.0) ** 3  # Cubed for derivative
    if denom == 0:
        raise ValueError("Reynolds number results in zero denominator.")
    
    # Derivative magnitude
    d_cf_d_re = 0.15 / (Re * denom * math.log(10))
    return abs(d_cf_d_re * d_Re)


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
