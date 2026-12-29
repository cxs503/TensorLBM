# Preregistration — SUBOFF soft/hard drag comparison

Task key: `theme-siteadapt-1229-1609-71`

## Decision and alternatives

Decide whether the production soft SUBOFF geometry at `L=60`, `Re=1000`,
`u_in=0.06`, and `epsilon=0.5` has a time-averaged drag coefficient about 1.94
times the hard no-slip voxel geometry when both use the same D3Q19 GEMM solver.

- **H1 (supported):** the soft/hard `C_D` ratio is in `[1.80, 2.08]` and both
  force histories satisfy the stationarity gate.
- **H0 (not supported):** the ratio is outside that interval, either arm is
  non-finite, or the force tail is not stationary.

## Hypothesis and primary metric

The primary metric is

```
R = C_D_soft / C_D_hard
```

where each `C_D` is computed from the mean x-force over the last 10% of logged
sample steps:

```
C_D = mean(F_x) / (0.5 * rho0 * u_in^2 * pi * D * L)
D = 2 * r_over_l * L
```

The preregistered point prediction is `R = 1.94`. The acceptance interval is
deliberately wider than a 3% reproducibility check so that ordinary run-to-run
variation is not mistaken for a different mechanism; the report separately
states the relative deviation from 1.94 and whether it is below 3%.

## Baseline and controlled comparison

The hard arm is the control: fluid weight `w=1` where the mother SDF is positive
and `w=0` inside or on the zero level set. The soft arm uses the production
mapping `w=sigmoid(phi/epsilon)`, saturated outside `|phi/epsilon|=30`.

Both arms share:

- grid `126 x 126 x 360` (`nx=6L`, `ny=nz=2.1L`);
- bare-hull mother SDF and `r_over_l`;
- `Re=1e5`, `u_in=0.06`, `rho0=1`, and the resulting relaxation time;
- `init=rest`, equilibrium inlet, copy outlet, and free-slip lateral walls;
- the same GEMM collision, streaming, bounce-back, and momentum-force closure;
- 4000 warm-up steps followed by 8000 sampled steps;
- the same process/thread configuration within a repeat.

Only the fluid-weight map changes.

## Gates and stopping rule

The run is fixed at 12000 total steps per arm (4000 warm-up plus 8000 sampled); thresholds are not tuned after seeing
results. A repeat passes only if:

1. the final field and all logged forces are finite;
2. the tail coefficient of variation is below 0.05 for each arm;
3. the tail mean recomputed from the fx file agrees with the solver SRES value
   to relative error below `1e-5`;
4. `R` lies in `[1.80, 2.08]`;
5. the hard voxel geometry has `L/B` in `[8.3, 8.9]` and voxel block coefficient
   in `[0.55, 0.68]`.

If more than one repeat is requested, the spread of `R` must not exceed 0.10.
The default production evidence uses one repeat because of the compute budget;
it therefore supports a deterministic reproduction claim, not a statistical
uncertainty estimate.

## Confounders and controls

- **Initial transient:** use the rest-state solid interior and 4000 warm-up
  steps; report the tail CV rather than only the final sample.
- **Non-stationarity:** retain every logged force row and apply the CV gate.
- **Force-closure or normalization differences:** use the same executor and
  recompute `C_D` from raw fx rows with the same wetted-area formula.
- **Geometry mismatch:** generate both maps from the same SDF and record the
  soft-threshold mismatch count, which must be zero.
- **Placement effects:** use identical process/thread settings for both arms;
  record solver timing and source hashes.

## Reynolds-number screen before the main run

A preliminary `Re=1e5` screen at the same `L=60` grid produced `NaN` in the
soft-arm force history from the first logged sample and was aborted. That
regime is therefore excluded rather than interpreted as a drag result. The
main comparison uses `Re=1000`, matching the existing SUBOFF shape-optimisation
path and its documented soft-boundary width. This exclusion was made before
inspecting any finite `Re=1000` comparison result.

## Environment, analysis, and limitations

The harness records Python version, solver source hash, script source hash,
solver timing, and raw stdout/fx evidence. It does not require a specific
hardware vendor or scheduler. The comparison is a numerical mechanism check,
not a validation against experimental resistance. A single repeat cannot
quantify stochastic variability, and the result applies only to the stated
Reynolds number, grid, and boundary treatment.
