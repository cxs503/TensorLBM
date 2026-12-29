"""单元测试：ITTC-1957 摩擦阻力系数与 (1+k) 换算工具。

验证：
1. C_F 公式精度（vs 解析值误差 < 1e-6）
2. (1+k) 默认值与自定义
3. 边界 Re（1e4, 1e8）
4. 负/零 Re 报错
"""

import math
import sys
import unittest
from pathlib import Path

# 确保能导入模块
sys.path.insert(0, str(Path(__file__).parent.parent))
from tools.suboff_accuracy.x11_ittc_conversion import compute_ct, ittcf1957_cf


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


if __name__ == "__main__":
    unittest.main()
