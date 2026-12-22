"""Tests for the interface-layer two-term law with analytical ξ (p495w3-n02)."""

import math

import numpy as np
import pytest

from tensorlbm.interface_layer_law import (
    TwoTermLawAnalytic,
    fit_two_term_law_analytic,
    interface_thickness_analytic,
    predict_error,
)


class TestInterfaceThicknessAnalytic:
    def test_basic_value(self):
        xi = interface_thickness_analytic(0.51, 1.0, 5.5e-4, sigma_ref=5.5e-4)
        assert xi == pytest.approx(1.51, rel=1e-6)

    def test_tau_dependence(self):
        xi1 = interface_thickness_analytic(0.51, 1.0, 1.0)
        xi2 = interface_thickness_analytic(0.60, 1.0, 1.0)
        assert xi2 > xi1

    def test_delta_rho_dependence(self):
        xi1 = interface_thickness_analytic(0.51, 1.0, 1.0)
        xi2 = interface_thickness_analytic(0.51, 2.0, 1.0)
        assert xi2 == pytest.approx(2.0 * xi1, rel=1e-6)

    def test_sigma_dependence(self):
        xi1 = interface_thickness_analytic(0.51, 1.0, 1.0)
        xi2 = interface_thickness_analytic(0.51, 1.0, 4.0)
        assert xi2 == pytest.approx(0.5 * xi1, rel=1e-6)

    def test_invalid_tau(self):
        with pytest.raises(ValueError):
            interface_thickness_analytic(0.5, 1.0, 1.0)

    def test_invalid_delta_rho(self):
        with pytest.raises(ValueError):
            interface_thickness_analytic(0.51, 0.0, 1.0)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            interface_thickness_analytic(0.51, 1.0, 0.0)


class TestTwoTermLawAnalytic:
    def test_predict_shape(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        err = law.predict(k=0.075, h=20.0)
        assert isinstance(err, float)
        assert err < 0.0  # negative error expected

    def test_interface_term(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        iface = law.interface_term(k=0.075, h=20.0)
        assert iface < 0.0

    def test_lattice_term(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        lat = law.lattice_term(k=0.075, h=20.0)
        assert lat < 0.0

    def test_predict_decomposition(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        k, h = 0.075, 20.0
        total = law.predict(k, h)
        iface = law.interface_term(k, h)
        lat = law.lattice_term(k, h)
        assert total == pytest.approx(iface + lat, rel=1e-12)

    def test_to_dict(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        d = law.to_dict()
        assert d["c1"] == 1.5
        assert d["c2"] == -1.5
        assert d["xi"] == 1.51


class TestFitTwoTermLawAnalytic:
    def test_fit_recovers_parameters(self):
        # Generate synthetic data from known c1, c2
        xi = 1.51
        c1_true, c2_true = 1.47, -1.56
        measurements = []
        for kh, h in [(0.7, 20.0), (1.0, 20.0), (1.5, 20.0), (2.0, 20.0), (3.0, 20.0), (1.5, 10.0)]:
            k = kh / h
            L1 = k * h / math.sinh(2 * k * h)
            err = -c1_true * (xi / h) * L1 + c2_true * k ** 2
            measurements.append({"k": k, "h": h, "c_rel_error": err})
        law = fit_two_term_law_analytic(measurements, xi)
        assert law.c1 == pytest.approx(c1_true, rel=1e-6)
        assert law.c2 == pytest.approx(c2_true, rel=1e-6)
        assert law.rms_residual < 1e-10

    def test_fit_insufficient_data(self):
        with pytest.raises(ValueError):
            fit_two_term_law_analytic([{"k": 0.1, "h": 20.0, "c_rel_error": -0.03}], 1.51)

    def test_fit_m9103_data(self):
        # Fit to the actual m9103 data
        xi = interface_thickness_analytic(0.51, 1.0, 5.5e-4, sigma_ref=5.5e-4)
        measurements = [
            {"k": 0.7 / 20.0, "h": 20.0, "c_rel_error": -0.04045},
            {"k": 1.0 / 20.0, "h": 20.0, "c_rel_error": -0.03358},
            {"k": 1.5 / 20.0, "h": 20.0, "c_rel_error": -0.02831},
            {"k": 2.0 / 20.0, "h": 20.0, "c_rel_error": -0.02762},
            {"k": 3.0 / 20.0, "h": 20.0, "c_rel_error": -0.03309},
            {"k": 1.5 / 10.0, "h": 10.0, "c_rel_error": -0.06984},
        ]
        law = fit_two_term_law_analytic(measurements, xi)
        assert law.rms_residual < 0.005  # < 0.5%
        assert law.c1 > 0.0
        assert law.c2 < 0.0


class TestPredictError:
    def test_predict_error_keys(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        d = predict_error(law, k=0.075, h=20.0)
        assert "predicted_error" in d
        assert "interface_term" in d
        assert "lattice_term" in d
        assert "L1" in d

    def test_predict_error_consistency(self):
        law = TwoTermLawAnalytic(c1=1.5, c2=-1.5, xi=1.51, rms_residual=0.003)
        d = predict_error(law, k=0.075, h=20.0)
        assert d["predicted_error"] == pytest.approx(
            d["interface_term"] + d["lattice_term"], rel=1e-12
        )
