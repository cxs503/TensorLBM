# H5-r2 plan: SUBOFF geometry fidelity

## Decision and hypothesis

Measure the wall-treatment/geometry contribution to total drag by comparing
half-way stair-step bounce-back with Bouzidi interpolated bounce-back (BFL) on
the same analytic SUBOFF bare-hull mask.  The frozen hypothesis is that the
relative difference decays as `O(1/L)` and that `L >= 120` is required for a
2% difference at `Re=1e3`.

## Predeclared matrix

| Reynolds number | Mach number | Hull length L | Wall treatments |
|---:|---:|---:|---|
| 1e3 | 0.1 | 60, 90, 120 | stair, BFL |
| 1e5 | 0.1 | 90 | stair, BFL |

An `L=180` pair is optional and will only be run if the measured cost leaves
enough budget.  The high-Reynolds-number pair is a single spot check and will
not be extrapolated.

## Common numerical setup

- D3Q19 BGK, float32.  Production runs use a runtime-compiled C/OpenMP kernel; the Python GEMM path is retained as an independent implementation check.
- The C lattice tables and a 12-step stair/BFL smoke comparison are covered by focused tests.
- `u_in = Ma/sqrt(3)`; `nu = u_in L/Re`; `tau = 3 nu + 0.5`.
- Analytic bare-hull voxel mask, identical for both wall treatments.
- BFL fractional distances from the analytic SUBOFF surface.
- Nominal domain lengths `3.0 L x 0.8 L x 0.8 L`; cross-grid counts are odd and centred on the hull so the lateral directions are exactly symmetric.
- L=120 uses a z-midplane symmetry half-domain to fit the per-job time limit. The force reconstruction removes the shared centre-layer contribution (`2 F_upper - F_center`). Full/half 40-step L=20 checks agree within 0.0013% for BFL and 0.0003% for stair.
- Spurious BFL links on far-field faces from periodic geometry preprocessing are excluded.
- Total x force from an interior control volume around the hull, observed after wall/boundary operators so BFL momentum transfer at fluid boundary nodes is included.
- Drag normalization uses the analytic surface-of-revolution wetted area,
  not the voxel face count.
- Warmup at least two flow-through times; sampling at least eight
  one-flow-through blocks.  Force samples are taken every 20 steps.
- Stationarity requires at least eight complete blocks, half-window drift
  <=2%, linear trend <=1%, and Student-t 95% half-width <=1%.

## Analysis plan

For each L, compute

`Delta(L) = abs(C_T_stair - C_T_BFL) / C_T_BFL`.

Fit `log(Delta) = a + p log(L)` and report the slope, R-squared, and the
critical L at `Delta=0.02`.  A fixed `p=-1` fit is reported as a check on the
frozen hypothesis.  The three-point fit has one residual degree of freedom;
its critical-L uncertainty will be reported rather than hidden.

## Execution and stopping rules

1. Run the `L=60`, `Re=1e3` stair case first and persist its JSON immediately
   after the compute log confirms completion.
2. Run the matching BFL case, then the remaining pairs in increasing L.
3. Append one ledger row and one findings subsection after every run,
   including failures.
4. Stop new submissions if fewer than three points are available after four
   hours or if the compute budget is exhausted; report an honest partial
   result.
5. Keep all run JSON files under `docs/suboff_accuracy/H5R2_results/` with the
   `sah5r2_` prefix.

## Independence and limitations

The executor does not approve its own result.  The final report is marked
pending independent review.  No experimental reference is used at `Re=1e3`
or for the single `Re=1e5` spot check; only absolute `C_T` and the
stair/BFL difference are reported.
