# Soil water–air development: capillary verification

This case establishes a reproducible **method-verification** entry point for
subsequent soil water–air displacement work. It evolves the actual D2Q9 CAC/HCH
populations and measures the resulting fields. It does not certify a soil
experiment, a physical water/air density ratio, or compressible entrapped air.
Registry ID: `campaign:soil_water_air_capillary`.

See the [recorded three-resolution result and figure](evidence/REPORT.md) for
individual verdicts. The complete campaign is not an all-pass result: pressure
accuracy and residual-flow checks still expose unresolved cases. The full
history and all failed gates are retained alongside the passing measurements.

The implementation adds a conservative impermeable-wall route,
`wall_contact_closure="no_flux"`. The wall ghost is used only in spatial
derivatives. Each population crossing a fluid–solid link is reflected on the
same fluid cell. There is no global mass correction. Both liquid and gas phase
volumes are measured on fluid cells, including transient excursions.

## What is being verified

| Case | Evolved quantity | Independent comparison |
|---|---|---|
| Periodic circular liquid drop | Interior minus exterior bulk pressure | Two-dimensional Young–Laplace, `dp = sigma / R` |
| Periodic circular gas bubble | Interior minus exterior bulk pressure | Same two-dimensional curvature law |
| Sessile drops at 60°, 90°, 120° | Circle fit to the evolved `phi=0.5` contour | Prescribed wall angle; all start from the same 90° cap |
| Every case | `sum(phi)` and `sum(1-phi)` over fluid cells | Zero phase flux across periodic/impermeable boundaries |

Density ratio is 10, with lattice densities 1 and 0.1. Both kinematic
viscosities are 0.1. These are stable verification parameters, not a conversion
of laboratory water–air properties. The hydrodynamic pressure is an
incompressible-model variable; it must not be inserted as an absolute gas
pressure in an ideal-gas law.

The measured radius is `sqrt(area(phi>0.5)/pi)` for a drop and the corresponding
gas inclusion area for a bubble. Pressure averages use bulk phase fractions
above 0.99 and below 0.01. Empty measurement bands fail explicitly. Contact
angles use a circle fit with a 5% contact-region trim. The normalized circle-fit
residual is independently checked; prescribing an angle or initializing a cap
with that angle does not constitute measured agreement.

## Frozen criteria and resolution study

The versioned [configuration](config.json) declares these project acceptance
targets; they are not universal community standards:

| Criterion | Limit |
|---|---:|
| Liquid **and** gas maximum relative phase-volume residual | `1e-8` each |
| Young–Laplace relative pressure error | 3% |
| Contact-angle absolute error | 3° |
| Last three contact-angle samples: range | 0.5° |
| Last three pressure samples: range / reference pressure | 2% |
| Circle-fit RMS / fitted radius | 1% |
| Tail maximum residual-flow capillary number, `mu_l*u_max/sigma` | `1e-3` |

All distributions, reported macroscopic fields, and measurements must be
finite, and the configured final step must be reached. A disappearing interface,
early stop, empty case list, or nonfinite result cannot pass. The residual-flow
gate prevents an apparently stationary angle from concealing a moving field.

Resolution scales are 1, 1.5 and 2. Shape, radius, interface width and wall
thickness scale together. Surface tension scales as `1/s`; simulation steps and
sample intervals scale as `s²`. Viscosity and phase mobility stay constant. This
is diffusive refinement of the **same diffuse-interface problem**, not a
sharp-interface-limit study. Curvature quantization and fixed diffuse-interface
thickness can prevent a clean asymptotic order, so no convergence order is
advertised without supporting evidence.

The initial 2,000-step Laplace trial had visible pressure oscillations. The
recorded configuration uses 6,000 base steps to allow further relaxation;
pressure, residual-flow and stationarity tolerances were not relaxed. The
velocity and circle-fit quality gates were added during independent review,
before the three-resolution campaign. Individual measurement gates remain
visible when an overall case fails.

## Reproduce

From an installed source checkout with the project's development dependencies:

```bash
PYTHONPATH=src python benchmarks/soil_water_air_capillary/run.py \
  --output outputs/soil_water_air_capillary/results.json --require-pass
```

`--require-pass` exits nonzero if any selected case fails. Without it, the runner
still records every failed gate, but returns zero after successfully writing the
receipt. A successful process exit alone is never physical acceptance.

The three independent resolution runs can be distributed across CPU workers:

```bash
PYTHONPATH=src python benchmarks/soil_water_air_capillary/run.py --scales 1 \
  --output outputs/soil_water_air_capillary/scale_1.json
PYTHONPATH=src python benchmarks/soil_water_air_capillary/run.py --scales 1.5 \
  --output outputs/soil_water_air_capillary/scale_1_5.json
PYTHONPATH=src python benchmarks/soil_water_air_capillary/run.py --scales 2 \
  --output outputs/soil_water_air_capillary/scale_2.json
PYTHONPATH=src python benchmarks/soil_water_air_capillary/summarize.py \
  outputs/soil_water_air_capillary/scale_1.json \
  outputs/soil_water_air_capillary/scale_1_5.json \
  outputs/soil_water_air_capillary/scale_2.json
```

The aggregator rejects mixed configuration/source hashes, duplicate cases and
legacy closures. It distinguishes a complete study, all selected cases passing,
and all finest-resolution cases passing. Neither a partial run nor a passing
coarse subset is promoted into full-suite acceptance. Source hashes are taken
before the run and checked afterward. The `base_commit` is the checkout's HEAD
at execution; `source_sha256` identifies the actual uncommitted implementation
used to produce the receipt. Record both when comparing results.

Use `--case contact --scales 1 --closure population` or `potential` for a
separate legacy diagnostic. Those modes are retained as selectable historical
algorithms, not recommended conservative wall models. Float64 quadrature
weights now originate from exact rational constants, so an old algorithm
selected in current code is **not** a byte-identical historical source replay.
The archived old-source comparison uses `git show` on its pinned base revision.

## Independent displacement references

[`capillary_displacement.py`](../../src/tensorlbm/verification/capillary_displacement.py)
provides separate analytical/reduced-order references:

- Full-gap slit `H`: `pc = 2*sigma*cos(theta)/H`, permeability factor `H²/12`.
- Circular tube radius `R`: `pc = 2*sigma*cos(theta)/R`, factor `R²/8`.
- Zero-gas-resistance Washburn: `x²-x0² = 2*k*pc*t/mu_l`.
- Finite incompressible gas resistance: series resistance
  `mu_l*x + mu_g*(L-x)`, exact pre-breakthrough position.
- Sealed, uniform, isothermal ideal-gas pocket: `pg*(L-x)=pg0*(L-x0)`
  with **absolute** `pg0`; independent time integration and equilibrium.
- Jurin: `h = pc / ((rho_l-rho_g)*g)` for a reservoir sharing gas pressure.
- Open-system phase mass ledgers with signed boundary/source integrals,
  including separate water, air and total balances.

`CapillaryGeometry` requires an explicit `units="SI"` or `"lattice"`
declaration and rejects invalid parameter domains. It performs no implicit unit
conversion and cannot detect numerically plausible mixed-unit inputs. Rate
histories in the ledger are integrated with the trapezoidal rule; sparse output
sampling therefore introduces quadrature error for nonconstant boundary fluxes.

The legacy `jurin_height_planar` now delegates to the canonical full-gap
reference. Its missing factor of two is corrected: the zero-angle, 1 mm full-gap
water example (`sigma=.0728`, `rho=998`, `g=9.80665`) gives 14.8768 mm, not the
previous 7.4384 mm. Existing published result files are retained as historical
evidence. These reference functions and their convergence tests do not count as
LBM front-speed or gas-compression validation.

## Development boundaries

The [Jurin diagnostic](../../development/verification/soil_water_air_no_flux/jurin_diagnostic.json)
and its [reproduction script](../../development/verification/soil_water_air_no_flux/reproduce_diagnostic.py)
record actual early checks and old-source negative controls. `ladder.jurin`
now provides a gas connection above the baffles, immerses the baffle feet below
the initial pool and exposes the external reservoir width. The domain is still
closed overall; this connection is not an open pressure outlet. Its periodic
external reservoir is another finite-width slit, so the infinite-reservoir
Jurin height is **not applicable**. The wetting run was not equilibrated at
3,000 steps. It remains a diagnostic, not a passed height benchmark.

Wetting-angle accuracy in this campaign is limited to aligned planar walls.
General masks have a transport-conservation test, but diagonal-only solid
neighbors and pore corners require a stencil audit: the current geometric
ghost construction uses cardinal fluid neighbors while D2Q9 derivatives also
read diagonal nodes. Arbitrary stored solid phase values can therefore affect
corner gradients even when streaming conserves the fluid phase exactly.
The [minimal corner diagnostic](../../development/verification/soil_water_air_no_flux/corner_stencil_diagnostic.json)
contains its full executable reproduction and measured negative control.
D2Q9 also permits a diagonal lattice link between two fluid pixels whose
cardinal neighbors are solid: four-neighbor image connectivity is not the
solver's link topology. Resolve and validate both points before claiming real
pore-geometry wetting accuracy.

Further work is required for phase-consistent open inlet/outlet boundaries,
measured Washburn front speed, a physical compressible-air equation of state,
and soil-column/CT experiment comparison. Existing legacy porous-media runners
must not be treated as accepted water–air displacement simply because they
produce a front or a plot. The [historical wetting report](../../docs/IN32_L01_WETTING_LADDER.md)
retains its original failures and scope.

## Sources

- E. W. Washburn (1921), *The Dynamics of Capillary Flow*,
  [doi:10.1103/PhysRev.17.273](https://doi.org/10.1103/PhysRev.17.273).
- Pooley, Kusumaatmaja & Yeomans (2009), *Modelling capillary filling dynamics
  using lattice Boltzmann simulations*,
  [doi:10.1140/epjst/e2009-01012-0](https://doi.org/10.1140/epjst/e2009-01012-0).
  Liquid–vapour phase change and incompressible binary-fluid displacement have
  different dynamical assumptions; an apparent square-root front alone is
  insufficient to identify the intended water–air model.
- Continuum companion: McWhorter & Sunada (1990),
  [doi:10.1029/WR026i003p00399](https://doi.org/10.1029/WR026i003p00399), and the
  [documented DuMux benchmark](https://dumux.org/docs/doxygen/master/benchmark-mcwhorter-sunada.html).
  The finite-volume counterpart belongs in TensorFVM.
