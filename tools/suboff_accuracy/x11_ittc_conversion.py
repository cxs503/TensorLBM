"""
X11: ITTC-1957 friction line, (1+k) decomposition, and uncertainty propagation.

This module provides pure-mathematical tools for ship resistance analysis,
specifically targeting the SUBOFF benchmark context.

Functions:
    ittc1957_cf(Re): Calculate ITTC-1957 friction coefficient.
    decompose_ct(ct, re, k1=1.075): Decompose total resistance coefficient.
    propagate_cf_uncertainty(Re, d_Re): Propagate uncertainty through C_F.
"""

import math
from typing import Tuple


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
