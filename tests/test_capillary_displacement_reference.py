"""Physics and failure controls for independent reduced-order references.

No LBM result or soil-validation claim is made by this test module.  Geometry
coefficients are checked by force balance and profile quadrature; the numerical
ODE is checked against a different, integrated closed-form representation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorlbm.verification.capillary_displacement import (
    CapillaryGeometry,
    breakthrough_time,
    capillary_pressure,
    finite_channel_position,
    integrate_displacement,
    jurin_height,
    phase_mass_balance,
    sealed_equilibrium_position,
    two_phase_mass_balance,
    washburn_position,
)


@pytest.mark.parametrize("kind", ["slit", "circular"])
def test_laplace_and_jurin_by_surface_force_balance(kind):
    geometry = CapillaryGeometry(kind, 0.001, units="SI")
    sigma, angle = 0.072, 60.0
    # A slit uses unit depth and two contact lines, not a circular circumference.
    area = geometry.size if kind == "slit" else math.pi * geometry.size**2
    wetted_perimeter = 2.0 if kind == "slit" else 2 * math.pi * geometry.size
    vertical_surface_force = wetted_perimeter * sigma * 0.5
    pressure = capillary_pressure(geometry, sigma, angle)
    height = jurin_height(geometry, sigma, angle, rho_liquid=1000, rho_gas=2, gravity=10)
    assert pressure * area == pytest.approx(vertical_surface_force)
    assert (1000 - 2) * 10 * area * height == pytest.approx(vertical_surface_force)


@pytest.mark.parametrize("kind", ["slit", "circular"])
def test_mobility_by_integrating_poiseuille_profile(kind):
    geometry = CapillaryGeometry(kind, 0.7, units="lattice")
    nodes, weights = np.polynomial.legendre.leggauss(20)
    position = 0.5 * geometry.size * (nodes + 1)
    quadrature = 0.5 * geometry.size * weights
    gradient, viscosity = 0.03, 0.17
    if kind == "slit":
        speed = gradient * position * (geometry.size - position) / (2 * viscosity)
        mean = np.sum(quadrature * speed) / geometry.size
    else:
        speed = gradient * (geometry.size**2 - position**2) / (4 * viscosity)
        mean = 2 * np.sum(quadrature * position * speed) / geometry.size**2
    assert geometry.hydraulic_mobility * gradient / viscosity == pytest.approx(mean)


@pytest.mark.parametrize("kind,expected_slope", [("slit", 0.012), ("circular", 0.018)])
def test_washburn_absolute_coefficient_and_initial_length(kind, expected_slope):
    geometry = CapillaryGeometry(kind, 0.001, units="SI")
    times = np.array([0, 0.01, 0.02])
    position = washburn_position(
        times, geometry, sigma=0.072, theta_deg=60, mu_liquid=0.001, x0=0.002
    )
    assert position**2 - 0.002**2 == pytest.approx(expected_slope * times)


def test_explicit_unit_rescaling_preserves_the_physical_position():
    # L0=1e-4 m, T0=1e-3 s, M0=1e-9 kg; derived mu0=.01 Pa s, sigma0=.001 N/m.
    si = washburn_position(
        0.01,
        CapillaryGeometry("slit", 0.001, "SI"),
        sigma=0.072,
        theta_deg=60,
        mu_liquid=0.001,
        x0=0.002,
    )
    lattice = washburn_position(
        10, CapillaryGeometry("slit", 10, "lattice"), sigma=72, theta_deg=60, mu_liquid=0.1, x0=20
    )
    assert lattice * 1e-4 == pytest.approx(si)


def test_capillary_sign_and_forced_nonwetting_invasion():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    assert capillary_pressure(geometry, 0.1, 90) == 0.0
    assert capillary_pressure(geometry, 0.1, 120) < 0
    assert jurin_height(geometry, 0.1, 120, rho_liquid=1, rho_gas=0.1, gravity=0.01) < 0
    with pytest.raises(ValueError, match="driving pressure"):
        washburn_position(1, geometry, sigma=0.1, theta_deg=120, mu_liquid=0.1)
    forced = washburn_position(
        1, geometry, sigma=0.1, theta_deg=120, mu_liquid=0.1, pressure_drop=0.2, x0=1
    )
    assert forced > 1


def _open_parameters():
    return dict(
        channel_length=10.0,
        x0=1.0,
        sigma=0.1,
        theta_deg=60,
        mu_liquid=0.2,
        mu_gas=0.02,
        pressure_drop=0.01,
    )


def test_equal_viscosities_give_constant_speed_not_sqrt_time():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    times = np.array([0, 10, 100])
    position = finite_channel_position(
        times,
        geometry,
        channel_length=10,
        x0=1,
        sigma=0,
        theta_deg=90,
        mu_liquid=0.2,
        mu_gas=0.2,
        pressure_drop=0.05,
    )
    assert position == pytest.approx(1 + (0.05 / (12 * 0.2 * 10)) * times)


@pytest.mark.parametrize("kind", ["slit", "circular"])
def test_zero_gas_resistance_reduces_to_washburn(kind):
    geometry = CapillaryGeometry(kind, 1, "lattice")
    parameters = _open_parameters()
    parameters["mu_gas"] = 0.0
    times = np.linspace(0, 100, 31)
    finite = finite_channel_position(times, geometry, **parameters)
    washburn = washburn_position(
        times,
        geometry,
        **{
            name: parameters[name]
            for name in ("x0", "sigma", "theta_deg", "mu_liquid", "pressure_drop")
        },
    )
    assert finite == pytest.approx(washburn, rel=2e-15)
    parameters["mu_gas"] = 1e-10
    small_gas = finite_channel_position(times, geometry, **parameters)
    assert small_gas == pytest.approx(washburn, rel=5e-9)


def test_zero_initial_length_analytic_limit_and_breakthrough_domain():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    parameters = _open_parameters() | {"x0": 0.0, "mu_gas": 0.0}
    arrival = breakthrough_time(geometry, **parameters)
    assert finite_channel_position([0, arrival], geometry, **parameters) == pytest.approx([0, 10])
    with pytest.raises(ValueError, match="breakthrough"):
        finite_channel_position(arrival * 1.001, geometry, **parameters)


def test_zero_drive_is_stationary():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    parameters = _open_parameters() | {"theta_deg": 90, "pressure_drop": 0}
    assert math.isinf(breakthrough_time(geometry, **parameters))
    assert finite_channel_position([0, 1e10], geometry, **parameters) == pytest.approx([1, 1])
    result = integrate_displacement([0, 1], geometry, gas_pressure0=1, max_step=0.3, **parameters)
    assert result.position == pytest.approx([1, 1])


def test_vented_rk4_converges_to_exact_series_resistance_solution():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    parameters = _open_parameters()
    final_time = 40.0
    exact = float(finite_channel_position(final_time, geometry, **parameters))
    errors = []
    for dt in (10.0, 5.0, 2.5):
        result = integrate_displacement(
            [0, final_time], geometry, gas_pressure0=1, max_step=dt, **parameters
        )
        errors.append(abs(result.position[-1] - exact))
        assert result.gas_pressure[0] > 1  # viscous gas is not an everywhere-fixed pressure.
    assert errors[0] > errors[1] > errors[2] > 0
    assert np.log2(np.array(errors[:-1]) / errors[1:]).min() > 3.5


def test_sealed_gas_pv_invariant_and_static_force_balance():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    parameters = _open_parameters() | {"mu_gas": 0.0}
    # This case's equilibrium relaxation time is about 33 time units; run
    # beyond 18 relaxation times before asserting the static limit.
    result = integrate_displacement(
        np.linspace(0, 600, 51),
        geometry,
        gas_pressure0=1,
        max_step=0.5,
        gas_boundary="sealed",
        **parameters,
    )
    equilibrium = sealed_equilibrium_position(
        geometry,
        **{key: value for key, value in parameters.items() if key not in ("mu_liquid", "mu_gas")},
        gas_pressure0=1,
    )
    assert result.gas_pressure * (10 - result.position) == pytest.approx(np.full(51, 9))
    assert (np.diff(result.position) >= 0).all()
    assert (result.position <= equilibrium).all()
    assert result.position[-1] == pytest.approx(equilibrium, abs=1e-5)
    pc = capillary_pressure(geometry, parameters["sigma"], parameters["theta_deg"])
    assert 9 / (10 - equilibrium) == pytest.approx(1 + parameters["pressure_drop"] + pc)
    assert "not_lbm" in result.to_dict()["model"]
    assert result.to_dict()["units"] == "lattice"


def test_sealed_rk4_convergence_against_implicit_time_integral():
    geometry = CapillaryGeometry("slit", 1, "lattice")
    # Independent antiderivative of dt/dx, rather than a second RK solver.
    length, initial, pressure0, total_pressure, liquid = 10.0, 1.0, 1.0, 1.11, 0.2
    equilibrium = length - pressure0 * (length - initial) / total_pressure
    target = 1.5
    integral = (
        0.5 * (target**2 - initial**2)
        + (equilibrium - length) * (target - initial)
        - equilibrium
        * (length - equilibrium)
        * math.log((equilibrium - target) / (equilibrium - initial))
    )
    final_time = 12 * liquid * integral / total_pressure
    errors = []
    for subdivisions in (4, 8, 16):
        result = integrate_displacement(
            [0, final_time],
            geometry,
            gas_pressure0=pressure0,
            gas_boundary="sealed",
            max_step=final_time / subdivisions,
            **(_open_parameters() | {"mu_gas": 0.0}),
        )
        errors.append(abs(result.position[-1] - target))
    assert errors[0] > errors[1] > errors[2] > 0
    assert np.log2(np.array(errors[:-1]) / errors[1:]).min() > 3.7


def test_sealed_equilibrium_changes_with_absolute_pressure_and_applied_drive():
    geometry = CapillaryGeometry("circular", 1, "lattice")
    common = dict(channel_length=10, x0=1, sigma=0.1, theta_deg=60)
    lower_pressure = sealed_equilibrium_position(geometry, gas_pressure0=1, **common)
    higher_pressure = sealed_equilibrium_position(geometry, gas_pressure0=10, **common)
    forced = sealed_equilibrium_position(geometry, gas_pressure0=1, pressure_drop=0.1, **common)
    assert 1 < higher_pressure < lower_pressure < forced < 10


def test_open_system_mass_change_is_not_a_conservation_error():
    time = np.array([0.0, 0.4, 1.1, 2.0])
    # M(t)=2+3t+t^2 from inflow=4+2t, outflow=2 and signed source=1.
    mass = 2 + 3 * time + time**2
    result = phase_mass_balance(time, mass, 4 + 2 * time, 2, source_rate=1, units="SI")
    assert mass[-1] / mass[0] == 6
    assert result.max_abs_residual < 2e-15
    assert result.cumulative_inflow[-1] == pytest.approx(12)
    assert result.cumulative_outflow[-1] == pytest.approx(4)
    assert result.cumulative_source[-1] == pytest.approx(2)
    assert result.normalization_mass == 18
    missing_source = phase_mass_balance(time, mass, 4 + 2 * time, 2, units="SI")
    assert missing_source.residual[-1] == pytest.approx(2)


def test_two_phase_errors_must_not_cancel_into_a_false_pass():
    time = np.array([0.0, 0.5, 1.0])
    result = two_phase_mass_balance(
        time,
        {"water": 1 - 0.1 * time, "air": 2 + 0.1 * time},
        {"water": 0, "air": 0},
        {"water": 0, "air": 0},
        units="lattice",
    )
    assert result["total"].max_abs_residual == pytest.approx(0)
    assert result["water"].max_abs_residual == pytest.approx(0.1)
    assert result["air"].max_abs_residual == pytest.approx(0.1)
    conversion = two_phase_mass_balance(
        time,
        {"water": 1 - 0.1 * time, "air": 2 + 0.1 * time},
        {"water": 0, "air": 0},
        {"water": 0, "air": 0},
        source_rate={"water": -0.1, "air": 0.1},
        units="lattice",
    )
    assert max(ledger.max_abs_residual for ledger in conversion.values()) < 1e-15


def test_rate_sampling_error_converges_at_trapezoidal_order():
    errors = []
    for intervals in (8, 16, 32):
        time = np.linspace(0, 1, intervals + 1)
        result = phase_mass_balance(time, 1 + time**3, 3 * time**2, 0, units="SI")
        errors.append(result.max_abs_residual)
    assert np.array(errors[:-1]) / errors[1:] == pytest.approx([4, 4])


def test_ledger_catches_intermediate_error_even_if_final_balance_is_zero():
    result = phase_mass_balance([0, 1, 2], [1, 1.1, 1], 0, 0, units="SI")
    assert result.residual[-1] == 0
    assert result.max_abs_residual == pytest.approx(0.1)
    assert result.max_relative_residual == pytest.approx(0.1)


def test_empty_domain_and_normalization_are_explicit():
    empty = phase_mass_balance([0, 1], [0, 0], 0, 0, units="SI")
    assert empty.normalization_mass == empty.max_relative_residual == 0
    leaking = phase_mass_balance([0, 1], [0, 1], 0, 0, units="SI")
    assert math.isinf(leaking.max_relative_residual)
    scaled = phase_mass_balance([0, 1], [0, 1], 0, 0, units="SI", normalization_mass=5)
    assert scaled.max_relative_residual == pytest.approx(0.2)


@pytest.mark.parametrize("size", [0, -1, float("nan"), float("inf"), True, "1"])
def test_invalid_geometry_size_is_rejected(size):
    with pytest.raises(ValueError):
        CapillaryGeometry("slit", size, "SI")


@pytest.mark.parametrize("kind,units", [("sphere", "SI"), ("slit", "m"), ("slit", "consistent")])
def test_geometry_and_unit_conventions_must_be_explicit(kind, units):
    with pytest.raises(ValueError):
        CapillaryGeometry(kind, 1, units)


@pytest.mark.parametrize(
    "changes",
    [
        {"mu_liquid": 0},
        {"mu_gas": -1},
        {"x0": -1},
        {"x0": 10},
        {"channel_length": 0},
        {"sigma": -1},
        {"theta_deg": -1},
        {"theta_deg": 181},
        {"pressure_drop": float("inf")},
    ],
)
def test_invalid_physics_parameters_fail_closed(changes):
    with pytest.raises(ValueError):
        finite_channel_position(
            [0, 1], CapillaryGeometry("slit", 1, "lattice"), **(_open_parameters() | changes)
        )


@pytest.mark.parametrize("time", [[], [-1, 1], [0, float("nan")], [[0, 1]], [True]])
def test_invalid_analytic_times_are_rejected(time):
    with pytest.raises(ValueError):
        finite_channel_position(time, CapillaryGeometry("slit", 1, "lattice"), **_open_parameters())


@pytest.mark.parametrize(
    "changes",
    [
        {"gas_pressure0": 0},
        {"max_step": 0},
        {"x0": 0},
        {"gas_boundary": "periodic"},
        {"gas_boundary": "sealed", "mu_gas": 0.02},
        {"max_steps": 0},
        {"pressure_drop": -2},
    ],
)
def test_invalid_ode_parameters_are_rejected(changes):
    parameters = _open_parameters() | {"gas_pressure0": 1, "max_step": 0.1} | changes
    with pytest.raises(ValueError):
        integrate_displacement([0, 1], CapillaryGeometry("slit", 1, "lattice"), **parameters)


def test_ode_budget_is_enforced():
    with pytest.raises(RuntimeError, match="maximum"):
        integrate_displacement(
            [0, 1],
            CapillaryGeometry("slit", 1, "lattice"),
            gas_pressure0=1,
            max_step=0.1,
            max_steps=1,
            **_open_parameters(),
        )


@pytest.mark.parametrize(
    "time,mass,inflow,outflow,source,units",
    [
        ([0, 0], [1, 1], 0, 0, 0, "SI"),
        ([0, 1], [1], 0, 0, 0, "SI"),
        ([0, 1], [1, -1], 0, 0, 0, "SI"),
        ([0, 1], [1, 1], -1, 0, 0, "SI"),
        ([0, 1], [1, 1], 0, -1, 0, "SI"),
        ([0, 1], [1, 1], 0, 0, float("nan"), "SI"),
        ([0, 1], [1, 1], 0, 0, 0, "mixed"),
    ],
)
def test_invalid_mass_ledger_inputs_are_rejected(time, mass, inflow, outflow, source, units):
    with pytest.raises(ValueError):
        phase_mass_balance(time, mass, inflow, outflow, source_rate=source, units=units)


def test_two_phase_mapping_requires_both_phases():
    with pytest.raises(ValueError, match="exactly"):
        two_phase_mass_balance(
            [0, 1], {"water": [1, 1]}, {"water": 0, "air": 0}, {"water": 0, "air": 0}, units="SI"
        )
