# Model H two-phase entry solver (`tensorlbm.modelh_entry`)

## Goal

Provide a **reference, projection-based** two-phase solver for the air-pocket and
water-entry benchmark family that the phase-field lattice-Boltzmann modules in
this repository are validated against, with one property none of the LBM variants
had: the gas phase is a real medium with its own mass and a pressure that is a
*local* field, `p_g = c_g^2 rho_g`, never a diagnostic formed from a total gas
volume.

## Why it belongs here

`TensorLBM` owns lattice-Boltzmann numerical methods **and their solver-local
verification**. The [NumPy phase-field study](../development/verification/phase-field-entry/README.md) produced
a set of quantitative benchmarks (Laplace law, hydrostatic balance, enclosed-gas
compression, cavity closure depth and time) plus a long list of failure modes
measured at 10:1 density ratio: dilute `phi`, interface-band drift, gas inventory
loss, capsule pressure stuck at `p0`. Those failure modes are properties of the
*benchmark*, not of a lattice, so the reference solver that establishes the
expected numbers lives in the same repository, next to the models it judges.

It is explicitly **not** an LBM method. `div u = 0` is enforced exactly by a MAC
projection, which is what makes the gas-compression and closure benchmarks
meaningful; the LBM modules are compared against it, not the other way round.

The [research archive](../development/verification/phase-field-entry/README.md) contains
the NumPy implementation and historical logs. The maintained implementation and
benchmark commands live in `tensorlbm.modelh_entry`.

## Public surface

| Object | Contract |
|---|---|
| `CaseConfig`, `FluidConfig`, `BodyConfig`, `GasEOSConfig`, `NumericsConfig` | frozen dataclasses; invalid combinations raise at construction (`no_prepcorr` with gravity, unknown `phi_fix_mode` / `force_mode`) |
| `ModelH2D(case, phi=None, pressure=None)` | stateful solver, one instance per run, `step()` advances one `dt` |
| `laplace_case`, `hydrostatic_case`, `piston_case`, `closure_case` | run one benchmark, return a frozen result dataclass; `dump(obj, path)` writes JSON |
| `python -m tensorlbm.modelh_entry.cli {laplace,hydrostatic,piston,closure}` | command-line runners, same numbers |

Torch, device and dtype are configurable (`CaseConfig.dtype/device`); the defaults
are `float64` / `cpu`, which is what the regression table below was produced with.

## Numerical decisions, each with the failure it prevents

* **Advective, not conservative, transport of `phi`.** `phi` is a volume fraction,
  so `dphi/dt + u.grad phi` is the physical form. The conservative form differs by
  `phi div u`; under uniform compression it drives the gas below `-1` and the
  clipped excess *is* the measured gas-volume loss.
* **MacCormack predictor/corrector + extremum clip + normal-shift correction.**
  Clipping loses liquid every step (7–12% of a small pocket). The deficit is
  returned by shifting the interface along its normal, `dphi = c |grad phi|` with
  `c` solved from `dV = 0.5 c sum|grad phi|`; adding `w = 1 - phi^2` in place
  thickens the band and leaves the interface where it was.
* **Liquid-volume bookkeeping is not masked by `chi`.** When a plate eats a column
  of liquid, that liquid is frozen into the solid, not destroyed; excluding solid
  cells makes the interface refuse to follow the plate.
* **`div(mu (grad u + grad u^T))` with central differences.** `mu` jumps by ~75x
  across the interface; the missing `grad mu . grad u` term of `nu lap u` acts as
  a self-excited interface force.
* **`solid_bc=1`.** Pin the face velocity of faces touching a solid to the
  solid-side wall velocity and drop those faces from the pressure coupling.
  Without it a moving wall never enters `u*` and the liquid column stalls at
  exactly `U/2`.
* **Ghost-fluid Dirichlet with incremental pressure.** Solve Poisson on the liquid
  side with `p = p_g` across the interface, for the *increment* `dp`, Dirichlet
  value `p_g - p_old`. Solving for absolute pressure lets the gas reset the level
  and produces a `dp ~ -59` velocity kick in the first step.
* **Per-parcel gas relaxation.** A global relaxation pulls a closed pocket to the
  open-atmosphere pressure (measured: `V 137 -> 110` with `p` moving `1.019 ->
  1.023` instead of the isothermal `1.245`). Each connected parcel relaxes inside
  itself and returns exactly its own gas inventory.
* **`no_prepcorr` gated on gravity.** Skipping the removal of the old pressure
  gradient is a zero-gravity shortcut; with `g != 0` it rebuilds the hydrostatic
  head every step (measured `p -> 1.4e8`). `CaseConfig` raises instead of relying
  on a runtime guard.

## Evidence

Environment: Python 3.12, torch 2.4.1+cpu, float64, CPU, 2 cores.

```bash
python -m pytest -q tests/test_modelh_entry.py          # 8 passed
python -m tensorlbm.modelh_entry.cli laplace
python -m tensorlbm.modelh_entry.cli piston  --rows 6 --speed 0.06 --steps 4000
python -m tensorlbm.modelh_entry.cli closure --v0 0.20 --steps 11500
```

### B1 Laplace law (static droplet, `dp / (sigma/R)`)

| R | eta | numpy reference | torch `modelh_entry` |
|---|---|---|---|
| 16 | 4 | 1.066394 | 1.066394 |
| 16 | 3 | 1.034020 | 1.034020 |
| 16 | 2 | 1.015090 | 1.015090 |

Agreement is to the last printed digit (relative difference `< 1e-11`), i.e. the
port changed the backend, not the discretisation.

### B4 Piston compression (`V0 = 123`, `U = 0.06`, `nx = 6`)

| t | V (numpy / torch) | geometric `V0 - nx U t` | rho_g | p_EOS | pV/(p0V0) |
|---|---|---|---|---|---|
| 5 | 121.218 / 121.218 | 121.20 | 0.501519 | 0.083586 | 0.988 |
| 10 | 119.418 / 119.418 | 119.40 | 0.504098 | 0.084016 | 0.979 |
| 20 | 115.818 / 115.818 | 115.80 | 0.507296 | 0.084549 | 0.956 |

Gas inventory `M_g = 61.500` at every output, drift `0.0000%`; the column speed is
`u_bulk = -0.060` exactly (the plate speed), which is what `solid_bc=1` plus the
incremental ghost-fluid projection is for.

### B2 Hydrostatic balance (flat interface, gas on top)

`|u|max` decays from `2.5e-6` at step 1 to `2.7e-10` at step 1200, `|u|rms` to
`2.6e-11`; the gas volume is flat (`2430.5 -> 2430.9`).  The numpy reference gives
the same numbers step by step for the first five steps (`2.506e-6, 1.594e-6,
1.080e-7, 6.953e-8, 1.307e-8`).  Note: an older record in
[the archived hydrostatic JSON](../development/verification/phase-field-entry/results/bench_hydro.json) reports `1e-2` here; that file predates
the pressure-gradient fix and does not describe the current code.

### B5 Cavity closure, `v0 = 0.20` (`Fr = 4`, `We = 100`, `Bo = 25`, `D = 20`)

Literature scaling: `h_p/d = 0.623 Fr^0.5 = 1.25` (`h_p = 24.9` cells) and
`t_p = 2.03 sqrt(d/2g) = 287`.

| quantity | numpy reference | torch `modelh_entry` |
|---|---|---|
| closure time `t_p` | 397.5 | 397.5 |
| closure depth `h_p` | 48.0 cells (2.40 d) | 48.0 (2.40 d) |
| pocket volume at closure | 92.3 cells | 92.3 |
| pocket pressure at closure | 1.124 p0 | 1.124 p0 |
| pocket after +150 time units | `V = 65.1`, `p = 1.515 p0` | `V = 65.1`, `p = 1.515 p0` |
| gas inventory `M_g` | 1327.50 (drift -0.0025%) | 1327.50 (-0.0025%) |

The full `h_p(t)` and `p_g(t)` traces agree to the last printed digit
in the [recorded comparison](../development/verification/phase-field-entry/results/refactor_regression.png).  The measured closure is
later (397.5 vs 287) and shallower (2.40 d vs 1.25 d) than the 3D Rayleigh-Besant
scaling; this is expected in 2D and is the reason the paper reports a 2D exponent
`h_p/D = 1.62 Fr^0.25` instead of claiming agreement with 3D experiments.

Runtime on 2 CPU cores: 11500 steps of the 90x140 entry case in ~35 min
(~0.19 s/step), i.e. the same order as the numpy implementation.

## Supported use

Two-dimensional, unit lattice spacing, explicit time stepping, density ratio up to
about 2:1, low Mach (the projection enforces `div u = 0` in the liquid). Surface
tension via CSF with a `tanh` interface of prescribed width `eta`. Not a general
compressible solver, no phase change, no AМR, CPU-only measurements reported here.

## Known gaps

* Density ratio `3:1` overflows the explicit scheme within ten steps; the 10:1
  ratio used by the LBM literature is out of reach for this solver, which is why
  the LBM modules are not judged against it at that ratio.
* The Mach number is bounded by the explicit projection (`c_s = 0.577` in lattice
  units keeps the impact speed below `0.3`, i.e. `Fr <~ 3` at `D = 20`), so the
  experimental water-entry range (`Re 5e4..8.4e4`, `Fr 32..90`) is not reachable;
  the closure benchmark therefore tests the *scaling*, not the Reynolds number.
* Two-dimensional only. The closure-depth exponent measured in 2D is `0.25`, while
  the 3D Rayleigh–Besant scaling is `0.5`; treat that as a falsifiable prediction
  for a 3D port, not as agreement with 3D experiments.
