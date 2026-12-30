# Full-step GEMM drag/energy consistency witness

## Scope and reference qualification

This artifact closes a residual T10 evidence gap: earlier checks compared collision outputs or population moments, while this check compares the full production-style step chain and its drag coefficient and kinetic-energy histories. The reference is the in-repo eager implementation, not experimental data. The result is an internal numerical-consistency measurement and is not an engineering-accuracy or independent-verification claim.

## Case

- Grid `(nz, ny, nx) = (8, 10, 20)`; 50 synchronous steps; `float64`.
- Soft sphere radius `2.3` lattice units, epsilon `0.02`; inlet speed `0.08`; tau `0.5036`.
- Closures: equilibrium inlet, copy outlet, free-slip lateral walls.
- `C_D = Fx / (0.5 rho0 U_in^2 pi r^2)`; `E = 0.5 sum_cells w_fluid rho |u|^2`.

## Method

Each arm starts from the same deterministic off-equilibrium field. At every step the probe force is evaluated with the same solid weight, and the post-step fluid-weighted kinetic energy is evaluated with the same fluid weight. The eager arm uses `differentiable_step`; the two candidates use `differentiable_step_gemm` with `form='split'` and `form='packed'`. A separate GEMM arm uses `tau * 1.01` as a sensitivity control.

## Measured deviations

| Comparison | C_D history max rel | Energy history max rel | Final population max rel | Window-mean C_D rel | Window-mean energy rel |
|---|---:|---:|---:|---:|---:|
| eager vs GEMM split | 2.420e-15 | 2.617e-15 | 1.613e-14 | 2.260e-15 | 1.421e-15 |
| eager vs GEMM packed | 2.277e-15 | 2.916e-15 | 1.478e-14 | 2.260e-15 | 1.421e-15 |
| negative control: tau +1% | 1.956e-02 | 1.231e-02 | 1.614e-01 | 8.107e-02 | 7.827e-03 |

Predeclared bounds: C_D, energy and final-population maximum relative differences `<= 1e-10`; negative-control sensitivity floor `> 1e-06`. Both candidate arms are within the bound, and the negative control exceeds the sensitivity floor.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1230_2053_65_full_step_witness.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_siteadapt_1230_2053_65_full_step_witness.py
```

The focused test run reported 11 passed. The JSON artifact contains the complete machine-readable results and SHA-256 bindings for the measured source files.

## Limitations

- The case is a small soft-sphere domain using SUBOFF-style closures; it does not reproduce SUBOFF hull geometry, turbulence, wall resolution or experimental resistance.
- The bound is a relative consistency bound between two implementations, not a bound against physical truth.
- No remote computation was used. Independent engineering verification remains pending.
