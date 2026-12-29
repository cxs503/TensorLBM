"""Tests for ITTC-1957 friction coefficient and (1+k) conversion tool.

This module verifies the correctness of the ITTC-1957 formula implementation
and the shape factor conversion.

Reference:
    ITTC Recommended Procedures and Guidelines, 23rd ITTC, 2002.
    Formula: C_F = 0.075 / (log10(Re) - 2)^2
"""

from __future__ import annotations

import math

import pytest

from tools.suboff_accuracy.x01_ittc import (
    IttcResult,
    compute_ittc_1957_cf,
    compute_ittc_ct,
    compute_shape_factor,
    validate_ittc_cf_against_reference,
)


class TestComputeIttc1957Cf:
    """Tests for compute_ittc_1957_cf function."""

    def test_known_value_re_1e6(self):
        """Verify C_F at Re=1e6 against known value."""
        re = 1e6
        c_f = compute_ittc_1957_cf(re)
        # C_F(1e6) = 0.075 / (6-2)^2 = 0.075 / 16 = 0.0046875
        expected = 0.0046875
        assert abs(c_f - expected) < 1e-10, f"C_F mismatch: {c_f} vs {expected}"

    def test_known_value_re_1e7(self):
        """Verify C_F at Re=1e7 against known value."""
        re = 1e7
        c_f = compute_ittc_1957_cf(re)
        # C_F(1e7) = 0.075 / (7-2)^2 = 0.075 / 25 = 0.003
        expected = 0.003
        assert abs(c_f - expected) < 1e-10, f"C_F mismatch: {c_f} vs {expected}"

    def test_known_value_re_1e8(self):
        """Verify C_F at Re=1e8 against known value."""
        re = 1e8
        c_f = compute_ittc_1957_cf(re)
        # C_F(1e8) = 0.075 / (8-2)^2 = 0.075 / 36 = 0.00208333...
        expected = 0.075 / 36
        assert abs(c_f - expected) < 1e-10, f"C_F mismatch: {c_f} vs {expected}"

    def test_suboff_reynolds_number(self):
        """Verify C_F at SUBOFF Re_L=1.1647e7."""
        re = 1.1647e7
        c_f = compute_ittc_1957_cf(re)
        # C_F(1.1647e7) = 0.075 / (log10(1.1647e7)-2)^2
        log_re = math.log10(re)
        expected = 0.075 / ((log_re - 2.0) ** 2)
        assert abs(c_f - expected) < 1e-10, f"C_F mismatch: {c_f} vs {expected}"
        # C_F should be around 0.0029
        assert 0.002 < c_f < 0.004, f"C_F out of expected range: {c_f}"

    def test_invalid_reynolds_number_too_low(self):
        """Verify that Re <= 100 raises ValueError."""
        with pytest.raises(ValueError, match="below minimum"):
            compute_ittc_1957_cf(100)
        with pytest.raises(ValueError, match="below minimum"):
            compute_ittc_1957_cf(50)

    def test_invalid_reynolds_number_zero(self):
        """Verify that Re=0 raises ValueError."""
        with pytest.raises(ValueError, match="below minimum"):
            compute_ittc_1957_cf(0)

    def test_invalid_reynolds_number_negative(self):
        """Verify that Re < 0 raises ValueError."""
        with pytest.raises(ValueError, match="below minimum"):
            compute_ittc_1957_cf(-100)

    def test_monotonic_decrease(self):
        """Verify that C_F decreases monotonically with Re."""
        re_values = [1e5, 1e6, 1e7, 1e8, 1e9]
        c_f_values = [compute_ittc_1957_cf(re) for re in re_values]
        for i in range(len(c_f_values) - 1):
            assert c_f_values[i] > c_f_values[i + 1], (
                f"C_F should decrease: {c_f_values[i]} vs {c_f_values[i + 1]}"
            )


class TestComputeShapeFactor:
    """Tests for compute_shape_factor function."""

    def test_default_shape_factor(self):
        """Verify default shape factor is 1.075."""
        k = compute_shape_factor()
        assert k == 1.075, f"Default shape factor mismatch: {k}"

    def test_custom_shape_factor(self):
        """Verify custom shape factor."""
        k = compute_shape_factor(1.2)
        assert k == 1.2, f"Custom shape factor mismatch: {k}"

    def test_invalid_shape_factor_zero(self):
        """Verify that shape factor <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="positive"):
            compute_shape_factor(0)

    def test_invalid_shape_factor_negative(self):
        """Verify that shape factor < 0 raises ValueError."""
        with pytest.raises(ValueError, match="positive"):
            compute_shape_factor(-1.0)


class TestComputeIttcCt:
    """Tests for compute_ittc_ct function."""

    def test_valid_result(self):
        """Verify valid IttcResult."""
        result = compute_ittc_ct(1e6)
        assert result.valid is True
        assert result.reynolds_number == 1e6
        assert result.c_f == 0.0046875
        assert result.shape_factor == 1.075
        assert abs(result.c_t_friction_only - 0.0046875 * 1.075) < 1e-10

    def test_invalid_result(self):
        """Verify invalid IttcResult for invalid Re."""
        result = compute_ittc_ct(50)
        assert result.valid is False
        assert result.error_message is not None
        assert "below minimum" in result.error_message

    def test_custom_shape_factor(self):
        """Verify custom shape factor in result."""
        result = compute_ittc_ct(1e6, shape_factor=1.2)
        assert result.shape_factor == 1.2
        assert abs(result.c_t_friction_only - 0.0046875 * 1.2) < 1e-10


class TestValidateIttcCfAgainstReference:
    """Tests for validate_ittc_cf_against_reference function."""

    def test_valid_re(self):
        """Verify validation passes for valid Re."""
        assert validate_ittc_cf_against_reference(1e6) is True
        assert validate_ittc_cf_against_reference(1e7) is True
        assert validate_ittc_cf_against_reference(1.1647e7) is True

    def test_invalid_re(self):
        """Verify validation fails for invalid Re."""
        assert validate_ittc_cf_against_reference(50) is False
        assert validate_ittc_cf_against_reference(0) is False


class TestIttcResultDataclass:
    """Tests for IttcResult dataclass."""

    def test_frozen(self):
        """Verify IttcResult is frozen."""
        result = IttcResult(
            reynolds_number=1e6,
            c_f=0.0046875,
            shape_factor=1.075,
            c_t_friction_only=0.0050390625,
            valid=True,
        )
        with pytest.raises(Exception):  # Frozen dataclass raises Exception on assignment
            result.c_f = 0.0

    def test_is_valid_method(self):
        """Verify is_valid method."""
        result_valid = IttcResult(
            reynolds_number=1e6,
            c_f=0.0046875,
            shape_factor=1.075,
            c_t_friction_only=0.0050390625,
            valid=True,
        )
        result_invalid = IttcResult(
            reynolds_number=50,
            c_f=0.0,
            shape_factor=1.075,
            c_t_friction_only=0.0,
            valid=False,
        )
        assert result_valid.is_valid() is True
        assert result_invalid.is_valid() is False
