"""ITTC-1957 friction coefficient and (1+k) conversion tool.

This module provides standardized functions for computing the ITTC-1957
friction line coefficient C_F(Re) and the shape factor (1+k), which are
essential for decomposing total resistance into friction and pressure
components in SUBOFF and other ship resistance benchmarks.

Reference:
    ITTC Recommended Procedures and Guidelines, 23rd ITTC, 2002.
    Formula: C_F = 0.075 / (log10(Re) - 2)^2
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class IttcResult:
    """Result of ITTC-1957 calculation."""
    reynolds_number: float
    c_f: float
    shape_factor: float
    c_t_friction_only: float
    valid: bool
    error_message: str | None = None

    def is_valid(self) -> bool:
        return self.valid


def compute_ittc_1957_cf(reynolds_number: float) -> float:
    """Compute ITTC-1957 friction coefficient C_F(Re).

    Args:
        reynolds_number: Reynolds number based on model length. Must be > 100.

    Returns:
        C_F value.

    Raises:
        ValueError: If Reynolds number is out of valid range.
    """
    if reynolds_number <= 100:
        raise ValueError(
            f"Reynolds number {reynolds_number} is below minimum valid value 100"
        )
    log_re = math.log10(reynolds_number)
    denominator = (log_re - 2.0) ** 2
    if denominator <= 0:
        raise ValueError(
            f"Denominator is zero or negative for Re={reynolds_number}"
        )
    return 0.075 / denominator


def compute_shape_factor(shape_factor: float = 1.075) -> float:
    """Return the shape factor (1+k).

    Args:
        shape_factor: Shape factor value. Default is 1.075 for SUBOFF bare hull.

    Returns:
        Shape factor value.
    """
    if shape_factor <= 0:
        raise ValueError("Shape factor must be positive")
    return shape_factor


def compute_ittc_ct(reynolds_number: float, shape_factor: float = 1.075) -> IttcResult:
    """Compute ITTC-1957 total resistance coefficient (friction only).

    This computes C_T = C_F * (1+k), which represents the total resistance
    if only friction is considered (no form drag or appendage resistance).

    Args:
        reynolds_number: Reynolds number based on model length.
        shape_factor: Shape factor (1+k). Default is 1.075.

    Returns:
        IttcResult dataclass with computed values.
    """
    try:
        c_f = compute_ittc_1957_cf(reynolds_number)
        k = compute_shape_factor(shape_factor)
        c_t = c_f * k
        return IttcResult(
            reynolds_number=reynolds_number,
            c_f=c_f,
            shape_factor=k,
            c_t_friction_only=c_t,
            valid=True,
        )
    except ValueError as e:
        return IttcResult(
            reynolds_number=reynolds_number,
            c_f=0.0,
            shape_factor=shape_factor,
            c_t_friction_only=0.0,
            valid=False,
            error_message=str(e),
        )


def validate_ittc_cf_against_reference(reynolds_number: float, tolerance: float = 1e-6) -> bool:
    """Validate C_F(Re) against the ITTC-1957 formula with a tolerance.

    Args:
        reynolds_number: Reynolds number to validate.
        tolerance: Maximum allowed absolute error. Default is 1e-6.

    Returns:
        True if validation passes, False otherwise.
    """
    try:
        c_f = compute_ittc_1957_cf(reynolds_number)
        # Recompute to check consistency
        log_re = math.log10(reynolds_number)
        expected = 0.075 / ((log_re - 2.0) ** 2)
        return abs(c_f - expected) < tolerance
    except ValueError:
        return False
