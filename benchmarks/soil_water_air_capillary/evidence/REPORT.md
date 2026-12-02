# Recorded capillary verification campaign

These are measurements from evolved CPU float64 LBM distributions.

- Complete configured study: **True**.
- All selected cases passed: **False**.
- All finest-resolution cases passed: **False**.
- Source hashes unchanged during all runs: **True**.

A passed individual angle or pressure comparison does not override other failed checks. This campaign does not establish experimental soil, compressible-air or Washburn-speed validation.

| Case | Variant | Scale | Pressure error | Angle error (deg) | Tail Ca | Max phase residual | Failed checks |
|---|---|---:|---:|---:|---:|---:|---|
| contact | 120.0 | 1 | — | 0.41343 | 0.003458 | 2.5839e-13 | stationary_flow |
| contact | 120.0 | 1.5 | — | 0.22562 | 0.0027381 | 5.7961e-13 | stationary_flow |
| contact | 120.0 | 2 | — | 0.59441 | 0.0024376 | 1.0332e-12 | stationary_flow |
| contact | 60.0 | 1 | — | 0.19704 | 0.0013507 | 2.5912e-13 | stationary_flow |
| contact | 60.0 | 1.5 | — | 0.22299 | 0.00070153 | 5.8042e-13 | none (PASS) |
| contact | 60.0 | 2 | — | 0.42086 | 0.001151 | 1.0318e-12 | stationary_flow |
| contact | 90.0 | 1 | — | 0.0078941 | 0.00045842 | 2.5876e-13 | none (PASS) |
| contact | 90.0 | 1.5 | — | 0.0075934 | 6.7607e-05 | 5.8123e-13 | none (PASS) |
| contact | 90.0 | 2 | — | 0.0059829 | 6.9841e-05 | 1.0314e-12 | none (PASS) |
| laplace | bubble | 1 | 5.4389% | — | 0.00037825 | 2.8481e-12 | laplace_pressure |
| laplace | bubble | 1.5 | 3.2919% | — | 0.00017638 | 6.4104e-12 | laplace_pressure |
| laplace | bubble | 2 | 3.1792% | — | 0.00014497 | 1.1395e-11 | laplace_pressure;stationary_tail |
| laplace | droplet | 1 | 6.8602% | — | 0.00042916 | 5.1497e-13 | laplace_pressure |
| laplace | droplet | 1.5 | 3.1815% | — | 4.6836e-05 | 1.1628e-12 | laplace_pressure |
| laplace | droplet | 2 | 1.6398% | — | 1.4027e-05 | 2.0682e-12 | none (PASS) |

![Recorded pressure, angle, residual flow and conservation](summary.svg)

The shaded bands and dotted lines are configured limits, not fitted targets. The time coordinate uses diffusive scaling; no analytical curve replaces a measured trajectory.

[Full metrics and trajectories](results.json) · [Machine-readable summary](summary.csv) · [Case assumptions, commands and limitations](../README.md)

## Source identity

Execution checkout base: `6ffe3fd561bcc516c6b0d4655cbb09ac715748bd`. Exact executed source SHA-256 hashes are stored in results.json. This is a versioned run receipt; it is not acceptance of arbitrary future source versions.
