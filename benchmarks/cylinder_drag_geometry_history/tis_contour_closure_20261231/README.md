# TIS near-wall recovery and nested continuum contour closure (2026-12-31)

TensorLBM-local diagnostic; unchanged collision, BFL, long trajectory and
admission gates. The direct wall pressure/velocity-gradient and wall CE
extrapolations failed in #4612/#4616. Instead recover **integrated** body load
from a fluid circle with the one-step balance
F_body = integral(-p*n + viscous stress*n - rho*u*(u dot n)) - dP_fluid/dt.
Use separate cumulant trace/shear CE factors, fluid-only bilinear interpolation,
endpoint-averaged fluxes, and the same cell-centred annular inventory used
by the accompanying exact kinetic control volume. This is not a pointwise
surface pressure/shear result and cannot be used as a drag bias correction.

Four true adjacent D20 solver pairs (5501/6001/10001/14001) with three
full force-prefix histories bitwise equal to the original trajectory at
14500. Five predetermined offsets 2/4/8/12/16 cells per pair. All 20
continuum contours close within 1% against original CV (0.2594–0.7650%),
all 20 exact kinetic annuli within 0.000714%. Doubling angular samples
1440->2880 changes Cd by at most 0.000404% relative to original CV.
This establishes sampled integrated continuum momentum-budget agreement
away from the wall, not full physical drag or pointwise wall stress.

A second independent fluid-node local polynomial recovery uses signed
distance times a linear velocity polynomial (exact no-slip) and quadratic
density, weighted local least squares, with donor rank and condition
reporting. Predetermined support radii 3/3.5/4 cells. All manufactured
tests pass; twelve real midpoint estimates have 4.2916–7.1029% closure
error. Local wall recovery is still rejected. Do not select an offset
or fit a force correction to the reference.

D20 partial independent history audit at 14000 steps: 10000 samples,
Cd=1.43858952, St=.17442034, 6.9768 cycles. Completion, Cd, St, wake and
eight-cycle gates fail; no AMR/SUBOFF admission. Full lossless FP64
raw histories archived. D20 remains a uniform warm-started case.

Reproduction: for original checkpoint snapshots (exact SHA256 in JSON),
replay ONE step with the original solver config into a copied checkpoint,
as documented in tis_moment_stress_20261231. Run audit_contours.py and
audit_mls.py with repeated --pair BEFORE AFTER, --reference the later
unmodified trajectory checkpoint, and --out. PYTHONPATH=src
OMP_NUM_THREADS=1 for postprocessing; use original 2 threads for replay.
Local regression: 31 passed. Binary checkpoints retained locally.
