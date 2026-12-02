"""Independent capillary-displacement references and open-system mass ledgers.

These are analytical / one-dimensional reduced-order references, **not LBM
simulations** and not a validated soil model.  The dynamical references assume
rigid, straight, constant-section channels; Newtonian fluids; no slip;
quasisteady fully developed viscous flow; a constant contact angle measured
through the liquid; and negligible inertia, gravity, evaporation and dissolution.
They do not resolve entrance losses, dynamic contact angles, pore topology or
trapping.  Jurin's *static* reference separately includes gravity.

Geometry conventions are deliberately explicit.  For a slit, ``size = H`` is
the **full** plate separation, and its Poiseuille mobility is ``H**2 / 12``.
For a circular tube, ``size = R`` is the radius, and mobility is ``R**2 / 8``.
Both give ``p_g - p_l = 2 sigma cos(theta) / size`` with these different size
conventions.  Thus the zero-gas-resistance Washburn coefficients in ``x**2``
are ``H sigma cos(theta)/(3 mu_l)`` and ``R sigma cos(theta)/(2 mu_l)``.

``units`` must be declared as ``"SI"`` or ``"lattice"``; no conversion occurs.
In SI use m, s, Pa, Pa s, N/m, kg/m**3, m/s**2 and kg (kg/m for a 2D unit-depth
ledger).  In lattice units every quantity must use the *same* length, time and
mass scales.  Validation checks the declaration and numeric domains, but cannot
detect a caller silently mixing SI and lattice numbers.

References: E. W. Washburn, Phys. Rev. 17, 273 (1921),
https://doi.org/10.1103/PhysRev.17.273 ; the finite-gas and sealed-gas equations
below follow directly from series Poiseuille resistances and isothermal ``pV``
conservation, respectively.  No empirical soil parameters are inferred.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "CapillaryGeometry",
    "DisplacementReference",
    "PhaseMassBalance",
    "breakthrough_time",
    "capillary_pressure",
    "finite_channel_position",
    "integrate_displacement",
    "jurin_height",
    "phase_mass_balance",
    "sealed_equilibrium_position",
    "two_phase_mass_balance",
    "washburn_position",
]

FloatArray = NDArray[np.float64]
Units = Literal["SI", "lattice"]


def _scalar(name: str, value: float, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _units(units: str) -> None:
    if units not in ("SI", "lattice"):
        raise ValueError("units must explicitly be 'SI' or 'lattice'")


def _times(time: ArrayLike, *, history: bool = False) -> FloatArray:
    values = np.asarray(time)
    if values.dtype.kind not in "fiu" or values.dtype.kind == "b":
        raise ValueError("time must contain real numbers")
    values = values.astype(np.float64)
    if values.ndim > 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("time must be a nonempty finite scalar or 1D array")
    if (values < 0).any():
        raise ValueError("time must be nonnegative")
    if history and (values.ndim != 1 or values.size < 2 or
                    not (np.diff(values) > 0).all()):
        raise ValueError("time history must have at least two strictly increasing samples")
    return values


@dataclass(frozen=True)
class CapillaryGeometry:
    """A full slit gap ``H`` or a circular radius ``R`` in declared units."""

    kind: Literal["slit", "circular"]
    size: float
    units: Units

    def __post_init__(self) -> None:
        if self.kind not in ("slit", "circular"):
            raise ValueError("kind must be 'slit' or 'circular'")
        _units(self.units)
        object.__setattr__(self, "size", _scalar("size", self.size, positive=True))

    @property
    def hydraulic_mobility(self) -> float:
        """Geometric factor ``k`` in mean speed ``u = k*(-dp/dx)/mu``."""
        return self.size**2 / (12.0 if self.kind == "slit" else 8.0)


def capillary_pressure(geometry: CapillaryGeometry, sigma: float,
                       theta_deg: float) -> float:
    """Signed ``p_g - p_l``; positive for a liquid-wetting wall (<90 degrees)."""
    sigma = _scalar("sigma", sigma, nonnegative=True)
    theta_deg = _scalar("theta_deg", theta_deg)
    if not 0 <= theta_deg <= 180:
        raise ValueError("theta_deg must be in [0, 180], measured through liquid")
    # Exactly neutral walls must not create a tiny numerical capillary drive.
    cosine = 0.0 if theta_deg == 90.0 else math.cos(math.radians(theta_deg))
    return 2.0 * sigma * cosine / geometry.size


def jurin_height(geometry: CapillaryGeometry, sigma: float, theta_deg: float,
                 *, rho_liquid: float, rho_gas: float, gravity: float) -> float:
    """Static rise (or negative depression) relative to an external reservoir.

    Uses ``p_c / ((rho_liquid-rho_gas)*gravity)``.  The gas communicates with
    the reservoir atmosphere; a sealed gas pocket needs a different balance.
    Zero gravity has no finite static rise and is rejected here.
    """
    liquid = _scalar("rho_liquid", rho_liquid, positive=True)
    gas = _scalar("rho_gas", rho_gas, nonnegative=True)
    gravity = _scalar("gravity", gravity, positive=True)
    if liquid <= gas:
        raise ValueError("rho_liquid must exceed rho_gas")
    return capillary_pressure(geometry, sigma, theta_deg) / ((liquid - gas) * gravity)


def _drive(geometry: CapillaryGeometry, sigma: float, theta_deg: float,
           pressure_drop: float) -> float:
    pressure_drop = _scalar("pressure_drop", pressure_drop)
    drive = pressure_drop + capillary_pressure(geometry, sigma, theta_deg)
    if not math.isfinite(drive) or drive < 0:
        raise ValueError("total driving pressure must be finite and nonnegative; "
                         "these dynamic references describe advancing imbibition")
    return drive


def washburn_position(time: ArrayLike, geometry: CapillaryGeometry, *, sigma: float,
                       theta_deg: float, mu_liquid: float, x0: float = 0.0,
                       pressure_drop: float = 0.0) -> FloatArray:
    """Zero-gravity, zero-inertia, **zero gas resistance** Washburn reference.

    ``x(t)^2 = x0^2 + 2*k*(pressure_drop+p_c)*t/mu_liquid``.  The liquid
    reservoir is at ``pressure_drop`` above the gas pressure.  This is not a
    start-up inertial model: at ``x0=0`` its initial speed is singular.  With
    ``x0>0`` one must fit ``x**2-x0**2``, not assume ``x proportional sqrt(t)``.
    """
    times = _times(time)
    mu = _scalar("mu_liquid", mu_liquid, positive=True)
    x0 = _scalar("x0", x0, nonnegative=True)
    drive = _drive(geometry, sigma, theta_deg, pressure_drop)
    return np.sqrt(x0**2 + 2.0 * geometry.hydraulic_mobility * drive * times / mu)


def _channel(channel_length: float, x0: float, mu_liquid: float,
              mu_gas: float) -> tuple[float, float, float, float]:
    length = _scalar("channel_length", channel_length, positive=True)
    x0 = _scalar("x0", x0, nonnegative=True)
    liquid = _scalar("mu_liquid", mu_liquid, positive=True)
    gas = _scalar("mu_gas", mu_gas, nonnegative=True)
    if x0 >= length:
        raise ValueError("x0 must be less than channel_length")
    return length, x0, liquid, gas


def breakthrough_time(geometry: CapillaryGeometry, *, channel_length: float,
                      x0: float, sigma: float, theta_deg: float, mu_liquid: float,
                      mu_gas: float, pressure_drop: float = 0.0) -> float:
    """Time when an open, finite, two-viscosity channel reaches ``x=L``.

    Both phases are incompressible in this reference.  Integrating the series
    resistance ``mu_liquid*x + mu_gas*(L-x)`` gives the exact arrival time.
    Zero driving pressure returns infinity (no breakthrough).
    """
    length, x0, liquid, gas = _channel(channel_length, x0, mu_liquid, mu_gas)
    drive = _drive(geometry, sigma, theta_deg, pressure_drop)
    if drive == 0.0:
        return math.inf
    distance = length - x0
    resistance0 = liquid * x0 + gas * distance
    integral = distance * (resistance0 + 0.5 * (liquid - gas) * distance)
    return integral / (geometry.hydraulic_mobility * drive)


def finite_channel_position(time: ArrayLike, geometry: CapillaryGeometry, *,
                            channel_length: float, x0: float, sigma: float,
                            theta_deg: float, mu_liquid: float, mu_gas: float,
                            pressure_drop: float = 0.0) -> FloatArray:
    """Exact pre-breakthrough solution with finite viscous gas resistance.

    ``xdot = k*(pressure_drop+p_c)/(mu_liquid*x + mu_gas*(L-x))``.
    Gas is incompressible and vents at a fixed outlet pressure.  The quadratic
    integral is inverted with a cancellation-resistant positive root.  Times
    after breakthrough are rejected, not silently clipped or extrapolated.
    """
    times = _times(time)
    length, x0, liquid, gas = _channel(channel_length, x0, mu_liquid, mu_gas)
    drive = _drive(geometry, sigma, theta_deg, pressure_drop)
    if drive == 0.0:
        return np.full_like(times, x0)
    limit = breakthrough_time(
        geometry, channel_length=length, x0=x0, sigma=sigma, theta_deg=theta_deg,
        mu_liquid=liquid, mu_gas=gas, pressure_drop=pressure_drop,
    )
    if (times > limit).any():
        raise ValueError(f"time exceeds breakthrough_time={limit!r}")
    b = liquid * x0 + gas * (length - x0)
    a = liquid - gas
    forcing_time = geometry.hydraulic_mobility * drive * times
    if b == 0.0:  # x0=0 and no gas viscosity: the singular Washburn limit.
        return np.sqrt(2.0 * forcing_time / liquid)
    discriminant = b * b + 2.0 * a * forcing_time
    # The exact discriminant is positive throughout the permitted interval.
    if (discriminant < 0.0).any():
        raise ArithmeticError("quadratic inversion lost precision; rescale the units")
    return x0 + 2.0 * forcing_time / (b + np.sqrt(discriminant))


def sealed_equilibrium_position(geometry: CapillaryGeometry, *, channel_length: float,
                                x0: float, sigma: float, theta_deg: float,
                                gas_pressure0: float, pressure_drop: float = 0.0) -> float:
    """Equilibrium of a sealed, spatially uniform, isothermal ideal-gas pocket.

    ``gas_pressure0`` is **absolute**, not a gauge/LBM pressure perturbation.
    ``p_g*(L-x) = p_g0*(L-x0)`` and the inlet pressure is ``p_g0+pressure_drop``.
    The end state balances gas compression with capillarity and applied pressure.
    No gas viscosity, dissolution, leakage or thermal evolution is represented.
    """
    length = _scalar("channel_length", channel_length, positive=True)
    x0 = _scalar("x0", x0, nonnegative=True)
    if x0 >= length:
        raise ValueError("x0 must be less than channel_length")
    p0 = _scalar("gas_pressure0", gas_pressure0, positive=True)
    drive = _drive(geometry, sigma, theta_deg, pressure_drop)
    if p0 + pressure_drop <= 0:
        raise ValueError("absolute inlet pressure must be positive")
    return x0 + (length - x0) * drive / (p0 + drive)


@dataclass(frozen=True)
class DisplacementReference:
    """Numerically integrated reduced-order history, never a solver evidence claim."""

    time: FloatArray
    position: FloatArray
    gas_pressure: FloatArray
    gas_boundary: str
    units: Units
    max_step: float
    internal_steps: int
    equilibrium_position: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "model": "one_dimensional_reduced_order_reference_not_lbm",
            "schema_version": 1,
            "units": self.units,
            "gas_boundary": self.gas_boundary,
            "time": self.time.tolist(),
            "position": self.position.tolist(),
            "gas_pressure_absolute_at_meniscus": self.gas_pressure.tolist(),
            "max_step": self.max_step,
            "internal_steps": self.internal_steps,
            "equilibrium_position": self.equilibrium_position,
            "assumptions": [
                "rigid_straight_constant_section_channel", "constant_contact_angle",
                "quasisteady_poiseuille_flow", "no_inertia", "no_gravity",
                "no_phase_change_or_dissolution",
                ("incompressible_viscous_gas_fixed_outlet_pressure" if
                 self.gas_boundary == "vented" else
                 "uniform_isothermal_ideal_gas_no_gas_viscous_gradient"),
            ],
        }


def integrate_displacement(time: ArrayLike, geometry: CapillaryGeometry, *,
                           channel_length: float, x0: float, sigma: float,
                           theta_deg: float, mu_liquid: float, gas_pressure0: float,
                           max_step: float, mu_gas: float = 0.0,
                           pressure_drop: float = 0.0,
                           gas_boundary: Literal["vented", "sealed"] = "vented",
                           max_steps: int = 1_000_000) -> DisplacementReference:
    """Independent RK4 integration of the open- or sealed-channel reduced model.

    Vented: use both series viscous resistances, with incompressible gas.
    Sealed: ``xdot=k*(p_in+p_c-p_g)/(mu_liquid*x)`` with uniform ideal-gas
    compression.  ``mu_gas`` must be zero for the sealed model, since a uniform
    gas pressure model cannot also claim to resolve its viscous pressure drop.
    Requested times must start at zero.  ``x0>0`` avoids a singular inertial
    start-up, which this reference deliberately does not model.  Open-channel
    output is restricted to times strictly before breakthrough.  RK4 trials
    leaving the physical interval are halved, never clipped into acceptance.
    """
    times = _times(time, history=True)
    if times[0] != 0:
        raise ValueError("the ODE time history must start at zero")
    length, x0, liquid, gas = _channel(channel_length, x0, mu_liquid, mu_gas)
    if x0 == 0:
        raise ValueError("ODE integration requires x0>0; inertial entry is not modelled")
    p0 = _scalar("gas_pressure0", gas_pressure0, positive=True)
    step_limit = _scalar("max_step", max_step, positive=True)
    drive = _drive(geometry, sigma, theta_deg, pressure_drop)
    if p0 + pressure_drop <= 0:
        raise ValueError("absolute inlet pressure must be positive")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if gas_boundary not in ("vented", "sealed"):
        raise ValueError("gas_boundary must be 'vented' or 'sealed'")
    if gas_boundary == "sealed" and gas != 0:
        raise ValueError("sealed uniform-gas reference requires mu_gas=0")
    k = geometry.hydraulic_mobility
    equilibrium = None
    if gas_boundary == "sealed":
        equilibrium = sealed_equilibrium_position(
            geometry, channel_length=length, x0=x0, sigma=sigma, theta_deg=theta_deg,
            gas_pressure0=p0, pressure_drop=pressure_drop,
        )
        upper = equilibrium
    else:
        limit = breakthrough_time(
            geometry, channel_length=length, x0=x0, sigma=sigma, theta_deg=theta_deg,
            mu_liquid=liquid, mu_gas=gas, pressure_drop=pressure_drop,
        )
        if times[-1] >= limit:
            raise ValueError("ODE output must end strictly before breakthrough")
        upper = length

    def speed(x: float) -> float:
        if not x0 <= x <= upper:
            raise ArithmeticError("RK4 stage outside the physical interval")
        if equilibrium is None:
            return k * drive / (liquid * x + gas * (length - x))
        # This form avoids subtracting two nearly equal absolute pressures.
        net_pressure = (p0 + drive) * (equilibrium - x) / (length - x)
        return k * net_pressure / (liquid * x)

    positions = np.empty_like(times)
    positions[0] = x0
    x = x0
    steps = 0
    for index in range(1, times.size):
        now = float(times[index - 1])
        end = float(times[index])
        while now < end:
            if steps >= max_steps:
                raise RuntimeError("maximum reference integration steps exceeded")
            dt = min(step_limit, end - now)
            for _ in range(60):
                try:
                    a = speed(x)
                    b = speed(x + 0.5 * dt * a)
                    c = speed(x + 0.5 * dt * b)
                    d = speed(x + dt * c)
                    candidate = x + dt * (a + 2 * b + 2 * c + d) / 6.0
                    if not math.isfinite(candidate) or not x <= candidate <= upper:
                        raise ArithmeticError("RK4 result outside the physical interval")
                    break
                except ArithmeticError:
                    dt *= 0.5
            else:
                raise RuntimeError("RK4 could not take a physical step; reduce max_step")
            if now + dt <= now:
                raise RuntimeError("reference time step underflow; rescale the units")
            x = candidate
            now = min(now + dt, end)
            steps += 1
        positions[index] = x
    if equilibrium is not None:
        pressures = p0 * (length - x0) / (length - positions)
    else:
        velocities = k * drive / (liquid * positions + gas * (length - positions))
        pressures = p0 + gas * (length - positions) * velocities / k
    return DisplacementReference(times, positions, pressures, gas_boundary, geometry.units,
                                 step_limit, steps, equilibrium)


@dataclass(frozen=True)
class PhaseMassBalance:
    """One phase's integral mass balance over the entire observation window."""

    time: FloatArray
    observed_mass: FloatArray
    cumulative_inflow: FloatArray
    cumulative_outflow: FloatArray
    cumulative_source: FloatArray
    expected_mass: FloatArray
    residual: FloatArray
    normalization_mass: float
    max_abs_residual: float
    max_relative_residual: float
    units: Units

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "units": self.units,
            "quadrature": "trapezoidal_on_supplied_rate_samples",
            "time": self.time.tolist(),
            "observed_mass": self.observed_mass.tolist(),
            "cumulative_inflow": self.cumulative_inflow.tolist(),
            "cumulative_outflow": self.cumulative_outflow.tolist(),
            "cumulative_source": self.cumulative_source.tolist(),
            "expected_mass": self.expected_mass.tolist(),
            "residual": self.residual.tolist(),
            "normalization_mass": self.normalization_mass,
            "max_abs_residual": self.max_abs_residual,
            "max_relative_residual": self.max_relative_residual,
        }


def _samples(name: str, values: ArrayLike, time: FloatArray, *,
              nonnegative: bool = False) -> FloatArray:
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    array = array.astype(np.float64)
    if array.ndim == 0:
        array = np.full_like(time, array.item())
    if array.shape != time.shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and match time's shape")
    if nonnegative and (array < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    return array


def phase_mass_balance(time: ArrayLike, mass: ArrayLike, inflow_rate: ArrayLike,
                       outflow_rate: ArrayLike, *, units: Units,
                       source_rate: ArrayLike = 0.0,
                       normalization_mass: float | None = None) -> PhaseMassBalance:
    """Audit ``M-M0-integral(inflow-outflow+source) dt``; no mass correction.

    All rates are **mass/time**, integrated over every boundary or over the
    control volume (source).  Inflow and outflow are nonnegative magnitudes;
    source is signed.  For a moving control volume provide relative boundary
    fluxes.  For diffuse-interface solvers include diffusive fluxes and any
    phase conversion/redistribution source; advective ``rho*u`` alone may not
    close the phase balance.  Rates and mass must refer to the same domain.

    Trapezoidal quadrature is used on the supplied samples, so sparse sampling
    introduces a measurable quadrature error.  Default normalization is
    ``max(initial_mass, total_inflow+total_outflow+integral(abs(source)))``.
    A user-specified positive mass scale overrides it.  An empty, source-free
    domain has zero relative residual only if its residual is exactly zero;
    otherwise relative residual is infinity.  The function sets no pass gate.
    Raw mass change alone is not a conservation error for an open system.
    """
    _units(units)
    times = _times(time, history=True)
    masses = _samples("mass", mass, times, nonnegative=True)
    incoming = _samples("inflow_rate", inflow_rate, times, nonnegative=True)
    outgoing = _samples("outflow_rate", outflow_rate, times, nonnegative=True)
    source = _samples("source_rate", source_rate, times)

    def integral(values: FloatArray) -> FloatArray:
        increments = 0.5 * (values[1:] + values[:-1]) * np.diff(times)
        return np.concatenate(([0.0], np.cumsum(increments)))

    mass_in = integral(incoming)
    mass_out = integral(outgoing)
    mass_source = integral(source)
    expected = masses[0] + mass_in - mass_out + mass_source
    residual = masses - expected
    max_residual = float(np.max(np.abs(residual)))
    if normalization_mass is None:
        scale = max(float(masses[0]), float(mass_in[-1] + mass_out[-1] +
                                          integral(np.abs(source))[-1]))
    else:
        scale = _scalar("normalization_mass", normalization_mass, positive=True)
    relative = max_residual / scale if scale else (0.0 if max_residual == 0 else math.inf)
    return PhaseMassBalance(times, masses, mass_in, mass_out, mass_source, expected,
                            residual, scale, max_residual, relative, units)


def two_phase_mass_balance(time: ArrayLike, mass: Mapping[str, ArrayLike],
                           inflow_rate: Mapping[str, ArrayLike],
                           outflow_rate: Mapping[str, ArrayLike], *, units: Units,
                           source_rate: Mapping[str, ArrayLike] | None = None
                           ) -> dict[str, PhaseMassBalance]:
    """Return separate ``water``, ``air`` and ``total`` ledgers.

    Every mapping must have exactly the keys ``water`` and ``air``.  Opposing
    phase errors can cancel in the total, so callers must inspect both phase
    ledgers.  Interphase mass transfer belongs in signed phase sources and
    should cancel in the total source when total fluid mass is conserved.
    """
    for name, mapping in (("mass", mass), ("inflow_rate", inflow_rate),
                          ("outflow_rate", outflow_rate)):
        if set(mapping) != {"water", "air"}:
            raise ValueError(f"{name} must have exactly 'water' and 'air' keys")
    sources = {"water": 0.0, "air": 0.0} if source_rate is None else source_rate
    if set(sources) != {"water", "air"}:
        raise ValueError("source_rate must have exactly 'water' and 'air' keys")
    ledgers = {
        phase: phase_mass_balance(time, mass[phase], inflow_rate[phase],
                                  outflow_rate[phase], units=units,
                                  source_rate=sources[phase])
        for phase in ("water", "air")
    }
    times = ledgers["water"].time

    def combined(mapping: Mapping[str, ArrayLike]) -> FloatArray:
        return (_samples("water", mapping["water"], times) +
                _samples("air", mapping["air"], times))

    ledgers["total"] = phase_mass_balance(
        times, combined(mass), combined(inflow_rate), combined(outflow_rate),
        units=units, source_rate=combined(sources),
    )
    return ledgers
