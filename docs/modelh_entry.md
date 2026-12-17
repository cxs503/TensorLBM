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
verification**. The phase-field free-surface work in `phase-field-entry/` produced
a set of quantitative benchmarks (Laplace law, hydrostatic balance, enclosed-gas
compression, cavity closure depth and time) plus a long list of failure modes
measured at 10:1 density ratio: dilute `phi`, interface-band drift, gas inventory
loss, capsule pressure stuck at `p0`. Those failure modes are properties of the
*benchmark*, not of a lattice, so the reference solver that establishes the
expected numbers lives in the same repository, next to the models it judges.

It is explicitly **not** an LBM method. `div u = 0` is enforced exactly by a MAC
projection, which is what makes the gas-compression and closure benchmarks
meaningful; the LBM modules are compared against it, not the other way round.

Contracts affected: none outside this package. `phase-field-entry/` keeps the
numpy implementation and the historical logs; this package is the maintained
implementation and re-runs the same cases.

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

## Decisions added in the second verification pass

These were added after the JCP verification set was rebuilt; each one is stated
with the measurement that motivated it.

* **Interface coefficients are calibrated (raise, never lower, the energy).**
  `beta = cal(eta) * 3 sigma / (8 eta)`, `kappa = cal(eta) * 3 sigma eta / 4`,
  `cal(eta) = 1 / (1 - min(0.128/eta^2, 0.05))`. The uncalibrated pair gives a
  lattice interface energy of only 0.95-0.97 sigma, so the measured Laplace jump
  is 3 % low before any other error. Calibrating scales both coefficients by the
  same factor, which leaves the interface width `eta` unchanged and restores the
  energy. Applied in `_discrete_sigma_cal`.
* **WENO5 reconstruction + RK3 for `phi` and for the gas density.** MacCormack
  with a clip is second order and loses liquid every step at a moving contact
  line; WENO5 with SSP-RK3 removes the loss and keeps the front sharp. `adv_order`
  is kept as a switch (`1` = MacCormack, `5` = WENO5) so the A/B comparison in the
  paper stays reproducible, but `5` is the default.
* **Compact MAC viscous operator.** `div_tau` is assembled from face-centred
  gradients between adjacent cells only. The nested centred-difference form has a
  four-cell-wide Laplacian whose null space contains the checkerboard mode, which
  shows up as decoupled odd/even grid lines and a wall shear that stalls near a
  third of the analytic value regardless of resolution. With the compact form the
  Poiseuille wall-cell ratio is 1.0323 / 1.0213 / 1.0159 / 1.0105 at 16 / 24 / 32 /
  48 cells across, and `Linf / u_max` falls 0.00392 / 0.00174 / 0.00098 / 0.00043.
* **The gas volume fraction is masked by the solid fraction.** `fg` must be
  multiplied by `1 - (chi > 0.5)` in both `advect_gas` and `enable_gas_eos`. The
  phase field inside an immersed body is extrapolated and reaches -1, so an
  unmasked `fg` makes every body part of the gas parcel: mass flows into the
  solid, the parcel volume is inflated, and the equation of state reports a
  pressure that is far too high. In the cylinder array this gave `p = 1.36`
  (a factor 2.7 in pressure) for a 0.8 % volume change, while the total inventory
  was unchanged — so a mass check alone cannot catch it.
* **`lid_x=(u, v)` for a body-force-free piston**, and `snap_dir` / `snap_every`
  on the benchmark cases so cloud pictures can be replotted without re-running.
* **Spectral (DCT) Poisson solver is retained for Neumann/Dirichlet boxes and
  periodic-in-x channels**; the `porous` case is Neumann on all four sides.

## Evidence

Environment: Python 3.12, torch 2.4.1+cpu, float64, CPU, 2 cores.

, torch 2.4.1+cpu, float64, CPU, 2 cores.

Current numbers (re-run, `tools/paper_figures.py`):

| Case | Setting | Measured |
|---|---|---|
| Laplace, `kort` | eta=2, R/eta=6/8/12, R_eff | 1.0057 / 0.9962 / 0.9894 |
| Laplace, `kort` | eta=3, R/eta=6/8/12, R_eff | 1.0135 / 1.0042 / 0.9976 |
| Poiseuille | 16/24/32/48 cells | Linf/u_max 3.9e-3 / 1.7e-3 / 9.8e-4 / 4.3e-4 |
| Hydrostatic | 1200 steps | max speed 2.0e-10, monotone decay |
| Piston | V 123 -> 79.8, 2400 steps | mass drift 0, pV/(p0V0) = 0.9967 |
| Two-branch, sigma=0 | 1800 steps, t=90 | pA-pB = 5e-5, dV 0.76 % / 2.49 % |
| Two-branch, sigma=0.02 | same | pA-pB = 1.3 %, capillary menisci |
| Porous | 4000 steps, porosity 0.759 | displaced 27.9 %, mass drift -3.2e-5 |
| Dam break | 120x60, 6000 steps | liquid drift -1.3e-3 |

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

| t | V | geometric `V0 - nx U t` | rho_g | p_EOS | p_EOS / isothermal |
|---|---|---|---|---|---|
| 10 | 119.418 | 119.40 | 0.5140 | 0.085674 | 0.998 |
| 50 | 105.018 | 105.00 | 0.5824 | 0.097067 | 0.995 |
| 100 | 87.018 | 87.00 | 0.7010 | 0.116837 | 0.992 |

Gas inventory `M_g = 61.500` at every output, drift `0.0000%`; the column speed is
`u_bulk = -0.060` exactly (the plate speed), which is what `solid_bc=1` plus the
incremental ghost-fluid projection is for.

The `p_EOS` column is the *cell-local* `p_g = c_g^2 rho_g`, never a volume
average.  It used to lag the isothermal value by 16-22 % because the gas
relaxation only equilibrated cells with `fg > 0.75`, so the diffuse interface band
hoarded mass and the dense core ran lean.  Relaxing the whole connected band
(`fg > 0.02`, labels still seeded on the dense core so two pockets across a thin
film stay separate) brings the discrepancy below 1 % **without changing `V(t)`**,
i.e. it was a distribution error, not a dynamics error.

### B2 Hydrostatic balance (flat interface, gas on top)

`|u|max` decays from `2.5e-6` at step 1 to `2.7e-10` at step 1200, `|u|rms` to
`2.6e-11`; the gas volume is flat (`2430.5 -> 2430.9`).  The numpy reference gives
the same numbers step by step for the first five steps (`2.506e-6, 1.594e-6,
1.080e-7, 6.953e-8, 1.307e-8`).  Note: an older record in
`phase-field-entry/results/bench_hydro.json` reports `1e-2` here; that file predates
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
(`phase-field-entry/results/refactor_regression.png`).  The measured closure is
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
* Two-dimensional closure-depth caveat: the exponent measured in 2D is `0.25`, while
  the 3D Rayleigh–Besant scaling is `0.5`; treat that as a falsifiable prediction
  for a 3D port, not as agreement with 3D experiments.

## Three dimensions

`operators3d.py`, `poisson3d.py`, `config3d.py`, `solver3d.py`, `benchmarks3d.py`
mirror the 2-D modules field by field; the physical model is unchanged, only the
stencils, the six-faced ghost-fluid projection and the 6-connected parcel
labelling are new. Fields are `(nz, ny, nx)`; velocities live on faces
(`ux(nz,ny,nx+1)`, `uy(nz,ny+1,nx)`, `uz(nz+1,ny,nx)`).

### Kernel checks

| check | result |
|---|---|
| `dctn3` vs `scipy.fft.dctn(type=2, norm="ortho")` | `4.9e-15` |
| `idctn3(dctn3(x))` round trip | `1.0e-14` |
| Neumann Poisson residual | `8.7e-15` |
| `cg_helmholtz3` recovers a known field | `1.3e-11` |

### B1-3D Laplace law, `dp / (2 sigma / R)` (a *sphere*, not a circle)

| R | eta | grid | `dp / (2 sigma / R)` |
|---|---|---|---|
| 12 | 3 | 78^3 | 1.067 |
| 10 | 2 | 78^3 | 1.042 |
| 16 | 3 | 96^3 | 1.033 |
| 12 | 2 | 78^3 | 1.028 |

The factor is 2, not 1: `sigma (1/R1 + 1/R2)` with `R1 = R2 = R` gives `2 sigma / R`.
The error falls as the interface gets thinner relative to the sphere, which is the
right convergence direction for a `tanh` interface of width `eta`; the residual
3-7 % is the same diffuse-interface bias the 2-D cases show.

### B4-3D Piston compression (`side = 6`, `U = 0.06`, `V0 = 738`)

| t | V | geometric | p_EOS | p_EOS / isothermal | u_bulk |
|---|---|---|---|---|---|
| 10 | 716.51 | 716.40 | 0.08567 | 0.998 | -0.0600 |
| 50 | 642.11 | 642.00 | 0.09760 | 0.994 | -0.0600 |
| 100 | 522.11 | 522.00 | 0.11779 | 0.992 | -0.0600 |

Gas inventory drift `0.0000 %`; the geometric volume uses `side^2` columns. The
plate speed is reproduced to four digits, so the projection plus the moving-wall
mask behaves the same in 3-D as in 2-D.

### B6-3D Buoyant pocket

A closed pocket has no gas/liquid interface reaching a wall, so the ghost-fluid
Dirichlet boundary has no level to pin: the coupling is the local-EOS `beta*p`
form instead (`dirichlet=False`). With a free surface above the pocket (a closed
box without one has *no* hydrostatic gradient, hence no buoyancy at all), the
inventory stays put to `0.0000 %`, the pocket rises monotonically, and the gas
pressure is reported from the cell-local EOS.

The rise speed is *not* yet validated. At `R = 4`, `Delta rho = 0.5`, `g = 5e-3`,
`mu = 0.02` the Stokes speed is `2 Delta rho g R^2 / (9 mu) ~ 0.5`; the measured
`vz` grows from `0.010` to `0.015` between `t = 12` and `t = 45` (still
accelerating), i.e. 30x below Stokes at the longest run completed. The viscous time
`R^2 / nu = 800` is far longer than the 45 time units simulated, so what is
established is the direction, the monotone acceleration and the exact inventory;
the terminal speed is an open quantitative gap, not a validated benchmark.

### Cost

| grid | cells | s/step |
|---|---|---|
| 48 x 20 x 20 | 19 k | 0.09 |
| 78^3 | 474 k | 0.9 |
| 96^3 | 884 k | 2.0 |

### Bugs the 3-D port exposed (all fixed, with tests)

1. **`cg_helmholtz3` returned the zero vector.** `apply_variable` already carries
   `-beta q`, so building the EOS shift as `diag = deg + beta` while iterating
   `deg - beta` made the operator indefinite; `d.A.d < 0` broke the loop on the
   first pass. A closed pocket therefore never built pressure. Now the positive
   shift is assembled explicitly and the solver recovers a known field to `1e-11`.
2. **Ghost-fluid projection diverged on a boxed-in liquid cell.** Solid faces
   enter as `w = 1/1e30 ~ 0`; a cell whose every face is a wall has `deg ~ 0`, and
   the Jacobi preconditioner then amplified instead of damping (`p ~ 1e23` after
   one step). Such cells are now detected (`deg > 1e-6 max deg`), frozen, and the
   right-hand side is made compatible with the Neumann part before iterating.
3. **Wall masks were built on the cell grid.** The 2-D code stored `ux` and `chi`
   with the same shape; in 3-D `ux` has `nx+1` entries, so the mask has to be
   built on the face average, not on the padded cell field.
4. **Four-operand `einsum` for the three-axis DCT** made PyTorch try to allocate
   `1.8 TB`. Three successive `tensordot` calls along each axis are used instead.
5. **The gas relaxation band** (see B4) - found in 2-D while porting, fixed in
   both.
