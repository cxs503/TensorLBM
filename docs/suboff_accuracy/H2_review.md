# H2 adversarial review checklist

## Scope reviewed

- Preregistration and frozen decision rules.
- Force-history stationarity implementation.
- Final-field y+, shear-sign, and near-wall profile reconstruction.
- Exact checkpoint/restart implementation.
- Report aggregation and API payload construction.
- Archived L=60/L=120 evidence reanalysis and force-closure audit.

## Independence limitation

This is an executor self-review, not independent verification. The coordinator's separate reviewer remains pending. No production mechanism claim is approved by this document.

## Checks performed

- Python compilation for every new tool.
- Strict site scan returned `[]` for every repository artifact.
- Synthetic stationary force history passed all frozen criteria.
- Archived L=60 histories reproduced C_T=0.010824 (stationary) and C_T=0.201366 (not stationary).
- An independent NumPy/SciPy recomputation matched C_T, trend, and CI95 to roundoff; a sample-count split differed from the step-midpoint split by only 0.244 percentage points on the failing arm and did not change the verdict.
- A two-step/three-step micro-case verified the analysis path.
- P=1 and P=2 checkpoint/restart micro-cases were bitwise-identical to uninterrupted runs, including a restart exactly at a wall-model update boundary.
- Synthetic result bundles exercised report tables, non-stationary labeling, figures, and mechanism logic.

## Findings

No blocking correctness defect was found in the evidence tools. The main operational risk is persistence of the shared checkpoint directory between sequential jobs; this must be confirmed by the first L=120 or long-window chain. The archived force-closure signature is material, but the 5e-4 archived record is non-stationary, so it cannot alone establish the mechanism. The original prediction of a >10x tangential-force change is falsified: the archived tangential ratio is 1.8756; the 18.6x total-C_T ratio is a near-cancellation effect. The frozen threshold is not rewritten.

## Checks not run

- Production L=60 ladder/control runs: blocked by the account queue allocation limit.
- Production L=120 resolution point: blocked.
- Production 3x-window point: blocked.
- Full repository test suite: not run; this lane adds isolated tools and does not modify existing solver behavior.
- Independent model review: not run.

## Overclaim guard

The provisional report must not state that the 19x swing is resolved, that a viscosity-floor lower bound is validated, or that any new production point is stationary until the corresponding result bundle exists and passes the frozen criteria.

## Disposition

Request independent review of the tools and archived evidence. Production disposition remains BLOCKED until scheduler capacity returns.
