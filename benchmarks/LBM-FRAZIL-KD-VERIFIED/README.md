# LBM-FRAZIL-KD-VERIFIED

Anchor: `BENCH-LBM-FRAZIL-KD-VERIFIED` (mission m35438).

## What is verified

Frazil-ice suspension relative-viscosity closure

    mu_r(phi) = (1 - phi/phi_max)^(-[eta] * phi_max),  phi_max = 0.60, [eta] = 2.5

as implemented in `tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty`,
at phi = 0.1, 0.2, 0.3, 0.4 (float64). Pure closure evaluation, no LBM
simulation.

Reference: Krieger, I. M. & Dougherty, T. J. (1959), *Trans. Soc. Rheol.*
3(1), 137-152. Reference values were independently recomputed in-environment
from `(1-phi/0.6)**(-1.5)`; all four match the design values to machine
precision (no correction needed):

| phi | mu_r (reference = got) |
|-----|------------------------|
| 0.1 | 1.314534138012399 |
| 0.2 | 1.8371173070873836 |
| 0.3 | 2.8284271247461903 |
| 0.4 | 5.196152422706634 |

## Gates

| gate | check | criterion |
|------|-------|-----------|
| G1 | mu_r vs independent closed form at 4 phi | rel_error <= 0.1 (case tolerance) |
| G2 | Einstein (1906) dilute slope d(mu_r)/dphi at 0 | rel_error vs [eta] <= 1e-3 |
| G3 | phi = 0 -> mu_r == 1 | exact |
| G4 | phi >= phi_max and phi < 0 raise FrazilRheologyError | both raise |

Informational (not gates): torch float64 tensor parity, logarithmic
sensitivities dln(mu)/dln(phi_max), dln(mu)/dln(phi), float32-vs-float64
precision deviation.

## Run

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VERIFIED/run.py \
        --phi 0.1,0.2,0.3,0.4 --phi-max 0.6 --intrinsic 2.5 \
        --out runs/lbm_frazil_kd_verified

Writes `results.json` and `verdict.json` under `runs/lbm_frazil_kd_verified/`.
For `--out path/results.json`, the verdict goes to `path/results.verdict.json`.
The checked-in verdict is the archived result of the original campaign. Exit
code 0 means the current closure run passed its gates.

## Result

`verdict.json` (round 1, m35438): **PASS**, max rel_error = 0.0 at all four
concentrations.

## Notes / limitations

* Closure only — this does not test any LBM transport or rheology coupling;
  see `benchmarks/LBM-FRAZIL-KD-CLOSURE` and `LBM-FRAZIL-POWERLAW-CHAIN` for
  the coupled paths.
* The 10% tolerance of the case spec is very loose relative to the actual
  machine-precision agreement; a 1e-12 relative tolerance would also pass.
* The dilute Einstein linear law 1 + [eta]*phi deviates from K-D by ~5.2% at
  phi = 0.1 by construction of the closure (valid for phi ≲ 0.05); that is
  informational only.
