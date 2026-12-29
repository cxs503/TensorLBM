"""
Tests for X11 ITTC-1957 conversion tools.

Verifies:
1. C_F(1.1647e7) relative error <= 1e-6 against reference 0.002922094.
2. (1+k)=1.075 decomposition correctness.
3. Uncertainty propagation formula verification.
4. Edge cases and error handling.
"""

import math
import unittest

import pytest

from tools.suboff_accuracy.x11_ittc_conversion import (
    compute_ct,
    decompose_ct,
    ittc1957_cf,
    ittcf1957_cf,
    propagate_cf_uncertainty,
)


class TestITTC1957CF:
    def test_cf_reference_value(self):
        """C_F(1.1647e7) should match reference ~0.002922094 within 1e-6."""
        Re = 1.1647e7
        cf = ittc1957_cf(Re)
        ref = 0.002922094
        rel_err = abs(cf - ref) / ref
        assert rel_err <= 1e-6, f"Rel err {rel_err} > 1e-6"

    def test_cf_monotonicity(self):
        """C_F should decrease as Re increases."""
        res = [ittc1957_cf(r) for r in [1e4, 1e5, 1e6, 1e7]]
        assert all(res[i] > res[i + 1] for i in range(len(res) - 1))

    def test_cf_low_re_error(self):
        """Re <= 100 should raise ValueError."""
        with pytest.raises(ValueError):
            ittc1957_cf(100)
        with pytest.raises(ValueError):
            ittc1957_cf(50)

    def test_cf_zero_denom_error(self):
        """Re = 100^2 = 1e4 results in log10(Re)=4, denom=(4-2)^2=4, not zero.
        Re = 100^2 is fine. Re=100^2 -> log10=2 -> denom=0.
        """
        with pytest.raises(ValueError):
            ittc1957_cf(100.0)  # log10(100)=2 -> denom=0

    def test_cf_known_values(self):
        """Check against known ITTC values."""
        # Re=1e6 -> C_F = 0.075 / (6-2)^2 = 0.0046875
        cf = ittc1957_cf(1e6)
        assert abs(cf - 0.0046875) < 1e-10

    def test_cf_dimensionless(self):
        """C_F should be dimensionless and positive."""
        assert ittc1957_cf(1e7) > 0


class TestDecomposeCT:
    def test_decompose_basic(self):
        """Basic decomposition with k1=1.075."""
        ct = 0.003142  # SUBOFF AFF-1
        re = 1.1647e7
        k1 = 1.075
        res = decompose_ct(ct, re, k1)

        cf = ittc1957_cf(re)
        cw = ct / k1

        assert abs(res["cf"] - cf) < 1e-10
        assert abs(res["cw"] - cw) < 1e-10
        assert abs(res["cf_ratio"] - cf / ct) < 1e-10
        assert abs(res["cw_ratio"] - cw / ct) < 1e-10

    def test_decompose_k1_default(self):
        """Default k1=1.075."""
        res = decompose_ct(0.003, 1e7)
        assert res["cw"] == 0.003 / 1.075

    def test_decompose_zero_ct(self):
        """ct=0 should handle division gracefully."""
        res = decompose_ct(0.0, 1e7)
        assert res["cf_ratio"] is None
        assert res["cw_ratio"] is None


class TestPropagateCFUncertainty:
    def test_uncertainty_positive(self):
        """Uncertainty should be positive."""
        u = propagate_cf_uncertainty(1e7, 1e5)
        assert u > 0

    def test_uncertainty_scales_with_dRe(self):
        """Uncertainty should scale linearly with d_Re."""
        u1 = propagate_cf_uncertainty(1e7, 1e4)
        u2 = propagate_cf_uncertainty(1e7, 2e4)
        assert abs(u2 - 2 * u1) < 1e-15

    def test_uncertainty_formula_check(self):
        """Verify derivative formula numerically."""
        Re = 1.1647e7
        d_Re = 1e5
        u = propagate_cf_uncertainty(Re, d_Re)

        # Numerical derivative
        d_Re_small = 1e-2
        cf1 = ittc1957_cf(Re + d_Re_small)
        cf2 = ittc1957_cf(Re - d_Re_small)
        num_deriv = abs((cf1 - cf2) / (2 * d_Re_small))

        # Analytical derivative
        log_re = math.log10(Re)
        denom = (log_re - 2.0) ** 3  # Cubed
        ana_deriv = 0.15 / (Re * denom * math.log(10))

        assert abs(num_deriv - ana_deriv) < 1e-10
        assert u == pytest.approx(num_deriv * d_Re, rel=1e-5, abs=0.0)

    def test_uncertainty_low_re_error(self):
        """Re <= 100 should raise ValueError."""
        with pytest.raises(ValueError):
            propagate_cf_uncertainty(100, 10)


class TestIntegration:
    def test_full_workflow(self):
        """End-to-end workflow: C_F -> Decompose -> Uncertainty."""
        Re = 1.1647e7
        ct = 0.003142
        d_Re = 1e5

        cf = ittc1957_cf(Re)
        res = decompose_ct(ct, Re)
        u_cf = propagate_cf_uncertainty(Re, d_Re)

        # Sanity checks
        assert cf > 0
        assert res["cw"] > 0
        assert u_cf > 0
        # Verify decomposition logic
        assert res["cw"] == ct / 1.075
        assert res["cf"] == cf


class TestITTC1957Conversion(unittest.TestCase):
    """ITTC-1957 换算工具测试。"""

    def test_cf_formula_accuracy(self):
        """验证 C_F 公式精度。"""
        # Re = 1.1647e7
        re = 1.1647e7
        cf = ittcf1957_cf(re)
        expected = 0.075 / (math.log10(re) - 2.0) ** 2
        self.assertAlmostEqual(cf, expected, places=8, msg="C_F 公式计算错误")
        # 检查数量级 (C_F ≈ 0.00292)
        self.assertAlmostEqual(cf, 0.002922, places=5, msg="C_F 数量级错误")

    def test_cf_boundary_re(self):
        """验证边界雷诺数。"""
        # Re = 1e4
        cf_1e4 = ittcf1957_cf(1e4)
        expected_1e4 = 0.075 / (math.log10(1e4) - 2.0) ** 2
        self.assertAlmostEqual(cf_1e4, expected_1e4, places=8, msg="Re=1e4 时 C_F 错误")

        # Re = 1e8
        cf_1e8 = ittcf1957_cf(1e8)
        expected_1e8 = 0.075 / (math.log10(1e8) - 2.0) ** 2
        self.assertAlmostEqual(cf_1e8, expected_1e8, places=8, msg="Re=1e8 时 C_F 错误")

    def test_k_factor_default(self):
        """验证 (1+k) 默认值 1.075。"""
        re = 1.1647e7
        cf = ittcf1957_cf(re)
        ct = compute_ct(cf)  # 使用默认 k_factor
        expected_ct = cf * 1.075
        self.assertAlmostEqual(ct, expected_ct, places=8, msg="默认 k-factor 计算错误")

    def test_k_factor_custom(self):
        """验证自定义 (1+k)。"""
        re = 1.1647e7
        cf = ittcf1957_cf(re)
        ct_custom = compute_ct(cf, k_factor=1.2)
        expected_ct = cf * 1.2
        self.assertAlmostEqual(ct_custom, expected_ct, places=8, msg="自定义 k-factor 计算错误")

    def test_invalid_re(self):
        """验证负/零 Re 报错。"""
        with self.assertRaises(ValueError):
            ittcf1957_cf(0)
        with self.assertRaises(ValueError):
            ittcf1957_cf(-100)

    def test_ct_monotonicity(self):
        """验证 C_T 随 Re 增加而减小（物理合理性）。"""
        re_values = [1e4, 1e5, 1e6, 1e7, 1e8]
        ct_values = [compute_ct(ittcf1957_cf(re)) for re in re_values]
        for i in range(len(ct_values) - 1):
            self.assertLess(
                ct_values[i + 1], ct_values[i], msg=f"C_T 在 Re={re_values[i + 1]} 处不单调递减"
            )
