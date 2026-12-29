"""ITTC-1957 friction resistance coefficient and (1+k) conversion utilities.

This module provides a single source of truth for ITTC-1957 formulas used in
ship resistance calculations:

1. ``cf_ittc1957(Re)``  – ITTC-1957 friction coefficient
2. ``ct_from_cf(cf, k, ca=0.0)`` – Total resistance coefficient from Cf and form factor
3. ``k_from_ct_cf(ct, cf, ca=0.0)`` – Form factor (1+k) from Ct and Cf
4. ``re_from_cf(cf)`` – Inverse ITTC-1957: Reynolds number from Cf

Formulas
--------
- ITTC-1957:  C_F = 0.075 / (log10(Re) - 2)^2
- Resistance: C_T = C_F * (1 + k) + C_A
- Form factor: 1 + k = (C_T - C_A) / C_F
- Inverse:    Re = 10^(2 + sqrt(0.075 / C_F))

References
----------
- ITTC Recommended Procedures (1957), 7.5-02-01-01.
"""

from __future__ import annotations

import math
from typing import Union

Number = Union[float, int]


def cf_ittc1957(Re: Number) -> float:
    """Compute ITTC-1957 friction resistance coefficient C_F.

    Parameters
    ----------
    Re : float
        Reynolds number based on length. Must be > 100 for the formula to be
        mathematically valid (log10(Re) > 2).

    Returns
    -------
    float
        Friction coefficient C_F.

    Raises
    ------
    ValueError
        If Re <= 100.
    """
    if Re <= 100:
        raise ValueError(f"Reynolds number must be > 100, got {Re}")
    log10_re = math.log10(Re)
    denom = log10_re - 2.0
    return 0.075 / (denom * denom)


def ct_from_cf(cf: Number, k: Number, ca: Number = 0.0) -> float:
    """Compute total resistance coefficient C_T from C_F and form factor.

    Parameters
    ----------
    cf : float
        Friction coefficient C_F.
    k : float
        Form factor (1 + k) - 1, i.e., the excess resistance due to
        viscous pressure effects.
    ca : float, optional
        Correlation allowance (default 0.0).

    Returns
    -------
    float
        Total resistance coefficient C_T.
    """
    return cf * (1.0 + k) + ca


def k_from_ct_cf(ct: Number, cf: Number, ca: Number = 0.0) -> float:
    """Compute form factor (1 + k) from C_T and C_F.

    Parameters
    ----------
    ct : float
        Total resistance coefficient C_T.
    cf : float
        Friction coefficient C_F.
    ca : float, optional
        Correlation allowance (default 0.0).

    Returns
    -------
    float
        Form factor (1 + k).

    Raises
    ------
    ValueError
        If cf <= 0.
    """
    if cf <= 0:
        raise ValueError(f"C_F must be positive, got {cf}")
    return (ct - ca) / cf


def re_from_cf(cf: Number) -> float:
    """Inverse ITTC-1957: compute Reynolds number from C_F.

    Parameters
    ----------
    cf : float
        Friction coefficient C_F. Must be in (0, 0.075).

    Returns
    -------
    float
        Reynolds number Re.

    Raises
    ------
    ValueError
        If cf <= 0 or cf >= 0.075.
    """
    if cf <= 0:
        raise ValueError(f"C_F must be positive, got {cf}")
    if cf >= 0.075:
        raise ValueError(f"C_F must be < 0.075, got {cf}")
    exponent = 2.0 + math.sqrt(0.075 / cf)
    return 10.0 ** exponent
