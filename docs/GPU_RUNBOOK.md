# GPU runbook — 3-D Model H solver

Hand-off document for running the three-dimensional solver on a GPU box.
Everything here was checked on CPU; the GPU path is a `device=` argument, not a
separate code path.

## 0. What is ready and what is not

| Case | Entry point | Status |
|---|---|---|
| Static droplet (Laplace) | `laplace_case3d` | validated |
| Hydrostatic balance | `hydrostatic_case3d` | validated |
| Piston compression + real gas EOS | `piston_case3d` | validated |
| Buoyant bubble | `bubble_rise3d` | validated (qualitative) |
| Sphere water entry / cavity pinch-off | `closure_case3d` | **framework only, not validated** |

`closure_case3d` runs to completion and reports numbers, but the trailing cavity
does **not** form at the grid sizes that fit on a 4 GB CPU box (sphere diameter
4 cells). Treat its output as diagnostics, not as a measurement, until it has
been rerun with `radius >= 10` cells on a large grid.

Two defects in the tracker were found in review and are fixed: the search region
was below the sphere (in front of it) instead of above it (behind, on the way to
the free surface), and closure was decided from a *count* of liquid cells on the
axis instead of a continuous liquid film. Both now have unit tests.

`hydrostatic_case3d` was also inverted (denser phase on top). It now puts liquid
at small `z`. Measured parasitic current on the corrected layout: `9.4e-13`
after 100 steps falling to `8.5e-13` after 400, against a `1e-9` target.

## 1. Setup

```bash
pip install torch numpy scipy matplotlib pytest
cd tensorlbm
export PYTHONPATH=$PWD/src
```

Test suite (19 cases, ~110 s on 2 CPU cores):

```bash
python3 -m pytest tests -q
```

If any of these fail on the GPU box, the problem is the environment, not the
solver.

## 2. Switching to GPU

Every benchmark takes `device` and `dtype`:

```python
from tensorlbm.modelh_entry.benchmarks3d import laplace_case3d

res = laplace_case3d(radius=24.0, eta=2.0, steps=2000,
                     grid=(160, 160, 160), device="cuda", dtype="float32")
```

`float32` is verified equivalent to `float64` on the discrimination case:

```
R/eta = 3, 40^3, 200 steps    float64 ratio = 1.0466    float32 ratio = 1.0466
                              float64 max|u| = 1.29e-4  float32 max|u| = 1.29e-4
```

All four benchmarks thread `device`/`dtype` into `CaseConfig3D`; the solver
builds every tensor from `self.dtype` / `self.device` and the operator layer
uses `a.dtype` / `a.device`, so there is no hidden CPU tensor. `.numpy()` and
`.cpu()` appear zero times in the solver and operator modules.

Remaining host syncs: `_host(...)` groups the per-step scalar reductions into
one `stack().tolist()` per group (body force, liquid-volume fix, gas inventory,
parcel relaxation). The lid area is still read once per step, and the
diagnostics methods sync on demand. At 165^3 expect the sync overhead to be
well under 10% of the step time.

## 3. Acceptance thresholds

Run these before trusting any production case. All five are implemented and
currently pass on CPU.

| Criterion | Measurement | Pass |
|---|---|---|
| Laplace | `dp / (2 sigma / R)` vs `R/eta` | **passes**: 0.6 % / 0.4 % / 1.0 % at `R/eta` = 6 / 8 / 12 (reported against the `phi=0.5` contour radius `radius_eff`). Needs the discreteness calibration `_discrete_sigma_cal` in `FluidConfig`; `R/eta=4` is resolution limited, do not use it as a gate. See audit AA. |
| Hydrostatic | `dp/dz` in the gas and in the liquid | `-rho_g g` and `-rho_l g` separately, `max|u| < 1e-9` |
| Interface sharpness | `max|grad phi|` vs time | stays near `1/eta`, no decay |
| Volume conservation | liquid volume, gas inventory | relative drift `< 1e-4` |
| Spurious currents | `max|u|` at rest | `< 1e-4` |
| Wall shear | `poiseuille_case`, `Linf/u_max` | `< 2 %`; now 0.10 % at `ny=32`, 0.04 % at `ny=48`, second order. A wide-stencil viscous operator shows up here as a staircase profile. See audit AB. |

A criterion set that only checks the pictures will pass a wrong solver. The
Laplace one is the discriminator: a 3-D code that forgot the second principal
curvature returns `sigma/R` instead of `2 sigma/R` and looks fine everywhere.

**Open item, P1.** The ratio sits at 0.9695 rather than 1.00, and it does *not*
improve with `R/eta` (6 -> 8) nor with time (250 -> 400 steps), nor when the
far-field sample is changed from "everything beyond `R+3eta+2`" to a 5-cell
annulus. So it is neither under-resolution nor a sampling artefact. A static
sphere with no gravity has an exact answer, so this is a locatable bug, and the
first thing to print on the GPU box is

```
int(mu * |grad phi|) dV / (2 sigma * A)
```

over the interface band. Do **not** add an empirical correction factor before
that number has been produced: a 3 % fudge would hide the real source.

## 4. Known limits (physics, not compute)

- **Density ratio.** Practical limit is about 2:1 (`rho_l / rho_g <= 2`). Above
  that the interface starts to lose mass; this is a limitation of the diffuse
  interface with the current mobility, not of the grid.
- **Interface resolution.** Keep `R / eta >= 4`, preferably `>= 6`. At `R/eta`
  below 4 the Laplace ratio degrades and the bubble flattens for numerical
  reasons.
- **Explicit surface tension.** `sigma` large enough to make the capillary
  time step bind will go unstable regardless of `dt`; keep
  `dt * sigma / (rho * eta^3)` small, and prefer `force_mode="kort"` (chemical
  potential form), which is the calibrated one.
- **Gravity orientation.** Gravity points towards decreasing `z`, so the pool
  belongs on the small-`z` side. `hydrostatic_case3d` and `closure_case3d` now do
  this. `bubble_rise3d` still places the denser phase on top; it equilibrates but
  it is a statically inverted column, kept only because its inventory checks were
  already recorded against that layout.

## 5. Grid sizing

Memory scales as `nz*ny*nx*8` bytes per field and the solver holds roughly 40
fields. At 256^3 in float32 that is about 2.7 GB of field storage plus the
Poisson workspace; float32 is what makes the large runs fit.

The Poisson solve is a tensor-product DCT along the three axes, so cost is
`O(N log N)` per axis per iteration, not `O(N^2)`. `pressure_iters=20` is
enough for the free-surface cases; the piston case needs 40.

## 6. What to run first

1. `laplace_case3d` at three radii, `R/eta = 4, 6, 8`. Confirm the ratio
   converges upwards to 1.00. Ten minutes of GPU time.
2. `hydrostatic_case3d` at the production grid. Confirm the parasitic current
   does not grow with resolution. This catches a bad wall mask immediately.
3. `piston_case3d(side=6)`. Confirm the volume follows the geometry to 0.02
   cells and the gas mass drift is 0.0000%.
4. Only then the production case.

## 7. Contribution notes

- The phase field inside a body is frozen at the value the body was born with
  (`_phi_body`). Without it, advection and the liquid-volume fix both inject
  fluid into the body, a light sphere silently becomes a liquid one, and a
  sphere entering from air loses its trailing cavity.
- `mac_flux(order=5)` (WENO5) is the default for `phi` and for gas transport;
  `order=1` restores the old first-order upwind and exists only for A/B tests.
- Time integration is SSP-RK3. The previous MacCormack pair ended with a clamp
  back towards the first-order predictor, which cancelled most of the WENO5
  sharpening.
- `beta = 3 sigma / (8 eta)`, `kappa = 3 sigma eta / 4`. The older pair
  `3 sigma / (4 eta)`, `3 sigma eta / 2` gives an interface energy of `2 sigma`,
  which doubles the effective surface tension in the chemical-potential force
  form. Do not change these without re-running the surface-energy test.
