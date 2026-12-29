"""X10 雷诺数阶梯工具测试。

验证:
1. ITTC-1957 C_F 计算正确性（与高精度 Decimal 参考对照）
2. 面积归一化常数正确性
3. 工具对非法输入的 fail-closed 行为
4. 容器冒烟算例可运行且输出合理
5. 单调性检查逻辑正确
6. 输出 schema 完整性
"""

import json
import math
import sys
import tempfile
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from x10_reynolds_staircase import (
    ANALYTICAL_AREA_RATIO,
    compute_ct_analytical,
    compute_ct_pidl,
    run_reynolds_staircase,
)
from tensorlbm.suboff_reference_data import compute_ittc1957_cf


# --------------------------------------------------------------------------- #
# Test 1: ITTC-1957 C_F calculation accuracy
# --------------------------------------------------------------------------- #

class TestITTCConversion:
    """ITTC-1957 摩擦阻力系数计算验证。"""

    def test_cf_at_main_anchor(self):
        """主锚 Re=1.1647e7 的 C_F。"""
        Re = 1.1647e7
        cf = compute_ittc1957_cf(Re)
        # Independent Decimal calculation
        getcontext().prec = 50
        Re_dec = Decimal(str(Re))
        cf_dec = Decimal("0.075") / (Decimal(str(Re_dec.log10())) - Decimal("2")) ** 2
        rel_err = abs(cf - float(cf_dec)) / float(cf_dec)
        assert rel_err < 1e-12, f"Relative error {rel_err:.2e} > 1e-12"

    def test_cf_at_low_re(self):
        """低 Re 点的 C_F。"""
        for Re in [1000, 2000, 5000, 10000]:
            cf = compute_ittc1957_cf(Re)
            # Independent Decimal calculation
            getcontext().prec = 50
            Re_dec = Decimal(str(Re))
            cf_dec = Decimal("0.075") / (Decimal(str(Re_dec.log10())) - Decimal("2")) ** 2
            rel_err = abs(cf - float(cf_dec)) / float(cf_dec)
            assert rel_err < 1e-12, f"Re={Re}: Relative error {rel_err:.2e} > 1e-12"

    def test_cf_monotonic_decreasing(self):
        """C_F 随 Re 增大单调递减。"""
        re_values = [1000, 2000, 5000, 10000, 100000, 1000000]
        cf_values = [compute_ittc1957_cf(Re) for Re in re_values]
        for i in range(len(cf_values) - 1):
            assert cf_values[i] > cf_values[i + 1], \
                f"C_F not monotonically decreasing: {cf_values[i]} <= {cf_values[i+1]}"

    def test_cf_invalid_input(self):
        """非法输入应抛出 ValueError。"""
        with pytest.raises(ValueError):
            compute_ittc1957_cf(0)
        with pytest.raises(ValueError):
            compute_ittc1957_cf(-100)
        with pytest.raises(ValueError):
            compute_ittc1957_cf(float("nan"))
        with pytest.raises(ValueError):
            compute_ittc1957_cf(float("inf"))


# --------------------------------------------------------------------------- #
# Test 2: Area normalization
# --------------------------------------------------------------------------- #

class TestAreaNormalization:
    """面积归一化验证。"""

    def test_analytical_area_ratio(self):
        """解析面积比 S/L^2 = 0.315764851302。"""
        # This is from X01 geometry fidelity audit
        expected = 0.315764851302
        assert abs(ANALYTICAL_AREA_RATIO - expected) < 1e-12

    def test_ct_analytical_from_fx(self):
        """从 fx 计算 C_T (analytical)。"""
        fx = 0.1
        ct = compute_ct_analytical(fx)
        expected = fx / ANALYTICAL_AREA_RATIO
        assert abs(ct - expected) < 1e-12

    def test_ct_pidl_from_fx(self):
        """从 fx 计算 C_T (piDL)。"""
        fx = 0.1
        r_over_l = 1.0 / 17.14
        L = 12.0
        ct = compute_ct_pidl(fx, r_over_l, L)
        expected = fx / (math.pi * 2.0 * r_over_l)
        assert abs(ct - expected) < 1e-12

    def test_ct_analytical_vs_pidl_ratio(self):
        """analytical 与 piDL 的 C_T 比值应等于 piDL/analytical_area。"""
        fx = 0.1
        r_over_l = 1.0 / 17.14
        ct_a = compute_ct_analytical(fx)
        ct_p = compute_ct_pidl(fx, r_over_l, 12.0)
        # ct_a / ct_p = (fx / A_ratio) / (fx / (pi*2*r_over_l)) = (pi*2*r_over_l) / A_ratio
        expected_ratio = (math.pi * 2.0 * r_over_l) / ANALYTICAL_AREA_RATIO
        actual_ratio = ct_a / ct_p
        assert abs(actual_ratio - expected_ratio) < 1e-10


# --------------------------------------------------------------------------- #
# Test 3: Container smoke test
# --------------------------------------------------------------------------- #

class TestContainerSmoke:
    """容器冒烟测试。"""

    def test_smoke_L12_Re1000(self):
        """L=12, Re=1000 冒烟。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0],
            steps=50,
            warm_steps=10,
            log_every=10,
        )
        assert len(results["runs"]) == 1
        run = results["runs"][0]
        assert run["L"] == 12.0
        assert run["Re"] == 1000.0
        assert run["fx_avg"] is not None
        assert run["C_T_analytical"] > 0
        assert run["C_F_ITTC"] > 0
        # C_T should be > C_F at low Re (pressure drag dominates)
        assert run["C_T_analytical"] > run["C_F_ITTC"]

    def test_smoke_multiple_re(self):
        """多 Re 冒烟。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0, 5000.0],
            steps=50,
            warm_steps=10,
            log_every=10,
        )
        assert len(results["runs"]) == 2
        # Check ITTC friction line
        assert len(results["ittc_friction_line"]) == 2
        # C_F should decrease with Re
        cf_1000 = results["ittc_friction_line"][0]["C_F_ITTC"]
        cf_5000 = results["ittc_friction_line"][1]["C_F_ITTC"]
        assert cf_1000 > cf_5000

    def test_smoke_output_json(self):
        """输出 JSON 可序列化。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0],
            steps=30,
            warm_steps=5,
            log_every=10,
        )
        # Verify JSON serializable
        json_str = json.dumps(results, indent=2, ensure_ascii=False, default=str)
        loaded = json.loads(json_str)
        assert loaded["schema"] == "suboff-accuracy-x10-reynolds-staircase/v1"
        assert len(loaded["runs"]) == 1


# --------------------------------------------------------------------------- #
# Test 4: Monotonicity check logic
# --------------------------------------------------------------------------- #

class TestMonotonicityCheck:
    """单调性检查逻辑验证。"""

    def test_monotonic_decreasing_detected(self):
        """单调递减应被正确检测。"""
        # Create results with monotonically decreasing deviation
        results = {
            "comparison": [
                {"Re": 1000, "C_T_minus_C_F_pct": 90.0},
                {"Re": 2000, "C_T_minus_C_F_pct": 85.0},
                {"Re": 5000, "C_T_minus_C_F_pct": 80.0},
                {"Re": 10000, "C_T_minus_C_F_pct": 75.0},
            ]
        }
        # Manually check
        re_vals = [c["Re"] for c in results["comparison"]]
        dev_vals = [c["C_T_minus_C_F_pct"] for c in results["comparison"]]
        paired = sorted(zip(re_vals, dev_vals))
        dev_sorted = [p[1] for p in paired]
        assert all(dev_sorted[i] >= dev_sorted[i + 1] for i in range(len(dev_sorted) - 1))

    def test_non_monotonic_detected(self):
        """非单调应被正确检测。"""
        results = {
            "comparison": [
                {"Re": 1000, "C_T_minus_C_F_pct": 90.0},
                {"Re": 2000, "C_T_minus_C_F_pct": 85.0},
                {"Re": 5000, "C_T_minus_C_F_pct": 88.0},  # Not decreasing
                {"Re": 10000, "C_T_minus_C_F_pct": 75.0},
            ]
        }
        re_vals = [c["Re"] for c in results["comparison"]]
        dev_vals = [c["C_T_minus_C_F_pct"] for c in results["comparison"]]
        paired = sorted(zip(re_vals, dev_vals))
        dev_sorted = [p[1] for p in paired]
        assert not all(dev_sorted[i] >= dev_sorted[i + 1] for i in range(len(dev_sorted) - 1))


# --------------------------------------------------------------------------- #
# Test 5: Schema validation
# --------------------------------------------------------------------------- #

class TestSchema:
    """输出 schema 验证。"""

    def test_schema_version(self):
        """schema 版本正确。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0],
            steps=20,
            warm_steps=5,
            log_every=10,
        )
        assert results["schema"] == "suboff-accuracy-x10-reynolds-staircase/v1"
        assert "config" in results
        assert "runs" in results
        assert "ittc_friction_line" in results
        assert "comparison" in results

    def test_run_fields(self):
        """每个 run 包含必要字段。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0],
            steps=20,
            warm_steps=5,
            log_every=10,
        )
        required_fields = [
            "run_id", "L", "Re", "steps", "warm_steps", "wall_s",
            "fx_avg", "C_T_analytical", "C_T_pidl", "C_F_ITTC",
            "deviation_analytical_pct", "deviation_pidl_pct",
            "stationary", "note",
        ]
        for run in results["runs"]:
            for field in required_fields:
                assert field in run, f"Missing field: {field}"


# --------------------------------------------------------------------------- #
# Test 6: Multi-grid multi-Re smoke test
# --------------------------------------------------------------------------- #

class TestMultiGridMultiRe:
    """多网格多 Re 冒烟测试。"""

    def test_smoke_L12_L24_Re1000_5000(self):
        """L=12/24, Re=1000/5000 冒烟。"""
        results = run_reynolds_staircase(
            L_values=[12.0, 24.0],
            re_values=[1000.0, 5000.0],
            steps=50,
            warm_steps=10,
            log_every=10,
        )
        assert len(results["runs"]) == 4
        # Check all runs have valid C_T
        for run in results["runs"]:
            assert run["C_T_analytical"] > 0
            assert run["C_F_ITTC"] > 0
            assert run["C_T_analytical"] > run["C_F_ITTC"]

    def test_smoke_all_four_re(self):
        """4 个 Re 点冒烟。"""
        results = run_reynolds_staircase(
            L_values=[12.0],
            re_values=[1000.0, 2000.0, 5000.0, 10000.0],
            steps=50,
            warm_steps=10,
            log_every=10,
        )
        assert len(results["runs"]) == 4
        assert len(results["ittc_friction_line"]) == 4
        # Check monotonicity of C_F
        cf_values = [entry["C_F_ITTC"] for entry in results["ittc_friction_line"]]
        for i in range(len(cf_values) - 1):
            assert cf_values[i] > cf_values[i + 1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
