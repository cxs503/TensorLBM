"""Unit tests for ITTC-1957 friction resistance and (1+k) conversion utilities.

Tests cover:
1. cf_ittc1957: forward calculation against high-precision Decimal reference.
2. ct_from_cf / k_from_ct_cf: round-trip consistency.
3. re_from_cf: inverse calculation accuracy.
4. Edge cases and error handling.
"""

from __future__ import annotations

from decimal import Decimal, getcontext

import pytest

from tensorlbm.ittc1957 import (
    cf_ittc1957,
    ct_from_cf,
    k_from_ct_cf,
    re_from_cf,
)

# High-precision reference for ITTC-1957
getcontext().prec = 50


def cf_ittc1957_decimal(Re: float) -> Decimal:
    """Reference implementation using 50-digit Decimal arithmetic."""
    r = Decimal(str(Re))
    log10 = r.ln() / Decimal(10).ln()
    return Decimal("0.075") / (log10 - Decimal(2)) ** 2


class TestCfIttc1957:
    """Test cf_ittc1957 against Decimal reference."""

    @pytest.mark.parametrize("Re", [1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8])
    def test_cf_accuracy(self, Re: float):
        """C_F relative error vs Decimal reference < 1e-9."""
        cf_float = cf_ittc1957(Re)
        cf_ref = float(cf_ittc1957_decimal(Re))
        rel_err = abs(cf_float - cf_ref) / cf_ref
        assert rel_err < 1e-9, f"Re={Re}: rel_err={rel_err:.2e}"

    def test_cf_boundary(self):
        """C_F at Re=1001 should be ~0.0748."""
        cf = cf_ittc1957(1001.0)
        assert 0.074 < cf < 0.076

    def test_cf_invalid_re(self):
        """Re <= 100 should raise ValueError."""
        with pytest.raises(ValueError, match="must be > 100"):
            cf_ittc1957(100.0)
        with pytest.raises(ValueError, match="must be > 100"):
            cf_ittc1957(50.0)


class TestCtFromCf:
    """Test ct_from_cf and k_from_ct_cf round-trip."""

    @pytest.mark.parametrize(
        "cf, k, ca",
        [
            (0.003, 0.15, 0.0),
            (0.0025, 0.20, 0.0004),
            (0.004, 0.10, 0.0),
            (0.0015, 0.25, 0.0004),
        ],
    )
    def test_roundtrip(self, cf: float, k: float, ca: float):
        """C_T -> (1+k) -> C_T should be identity."""
        ct = ct_from_cf(cf, k, ca)
        k_calc = k_from_ct_cf(ct, cf, ca)
        rel_err = abs(k_calc - (1.0 + k)) / (1.0 + k)
        assert rel_err < 1e-12, f"k={k}: rel_err={rel_err:.2e}"

    def test_ca_zero(self):
        """With ca=0, C_T = C_F * (1+k)."""
        ct = ct_from_cf(0.003, 0.15, 0.0)
        assert abs(ct - 0.003 * 1.15) < 1e-15

    def test_ca_nonzero(self):
        """With ca=0.0004, C_T = C_F * (1+k) + 0.0004."""
        ct = ct_from_cf(0.003, 0.15, 0.0004)
        assert abs(ct - (0.003 * 1.15 + 0.0004)) < 1e-15


class TestKFromCtCf:
    """Test k_from_ct_cf edge cases."""

    def test_k_positive(self):
        """k should be positive for typical ship resistance."""
        k = k_from_ct_cf(0.004, 0.003, 0.0)
        assert k > 0

    def test_k_invalid_cf(self):
        """cf <= 0 should raise ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            k_from_ct_cf(0.004, 0.0)
        with pytest.raises(ValueError, match="must be positive"):
            k_from_ct_cf(0.004, -0.001)


class TestReFromCf:
    """Test inverse ITTC-1957."""

    @pytest.mark.parametrize("Re", [1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8])
    def test_inverse_accuracy(self, Re: float):
        """C_F -> Re should recover original Re within 1e-6 relative error."""
        cf = cf_ittc1957(Re)
        Re_rec = re_from_cf(cf)
        rel_err = abs(Re_rec - Re) / Re
        assert rel_err < 1e-6, f"Re={Re}: rel_err={rel_err:.2e}"

    def test_re_boundary(self):
        """C_F -> Re at Re=1001."""
        cf = cf_ittc1957(1001.0)
        Re_rec = re_from_cf(cf)
        assert abs(Re_rec - 1001.0) / 1001.0 < 1e-6

    def test_re_invalid_cf(self):
        """cf <= 0 or cf >= 0.075 should raise ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            re_from_cf(0.0)
        with pytest.raises(ValueError, match="must be positive"):
            re_from_cf(-0.01)
        with pytest.raises(ValueError, match="must be < 0.075"):
            re_from_cf(0.075)
        with pytest.raises(ValueError, match="must be < 0.075"):
            re_from_cf(0.1)


class TestIntegration:
    """Integration test: full resistance chain."""

    def test_suboff_like_chain(self):
        """Simulate SUBOFF-like calculation: Re -> Cf -> Ct -> k -> Re."""
        Re = 1.1647e7  # Typical SUBOFF Re
        k = 0.185  # Typical form factor for SUBOFF
        ca = 0.0004

        cf = cf_ittc1957(Re)
        ct = ct_from_cf(cf, k, ca)
        k_calc = k_from_ct_cf(ct, cf, ca)
        Re_rec = re_from_cf(cf)

        assert abs(k_calc - (1.0 + k)) / (1.0 + k) < 1e-12
        assert abs(Re_rec - Re) / Re < 1e-6
        # C_T should be in typical range 0.0035-0.0045 for SUBOFF
        assert 0.003 < ct < 0.005
