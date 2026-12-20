# Yin et al. 2026 3-D Rayleigh–Taylor instability — P0 diagnostic, NOT reproduced

**State: pending / failed physical startup gates.** This is a real double-precision
TensorLBM/PyTorch calculation, not a visual mock or a validated RTI result.

Source: Z. Yin et al., *Applied Sciences* 16(24), 12295 (2026),
[DOI 10.3390/app162412295](https://doi.org/10.3390/app162412295).
Pinned TensorLBM parent: `03be0dbe73dc20d068851928954a1d74eb338fe3`.
Local run used the exact parent `src/tensorlbm/d3q19.py` (C, W_EXACT64,
OPPOSITE, equilibrium3d) and the new module, CPU torch 2.6.0+cpu, FP64,
two PyTorch threads per job. Direct Git checkout was blocked in the environment;
the exact source file was retrieved through the GitHub connector; the tests
were run against the retrieved module without executing the repository's
full package initializer or full regression suite.

## Paper lock vs pilot assumptions

- Physical channel 20 x 20 x 70 mm; `(nx,ny,nz)=(2 NL,2 NL,7 NL)`.
- `U*=0.04`, `g*=U*²/nx`, `nu_H*=U*nx/Re`,
  `rho_H*=1`, `rho_L*=(1-At)/(1+At)`. Width-based nondimensional time
  reported here as `t*=step*U*/nx`. No physical time fit is attempted.
- Top/bottom halfway no-slip bounce-back; horizontal periodic in these
  diagnostic cases; optional solid sidewalls. The paper allows both horizontal
  choices; case-specific settings need confirmation.
- Paper grid ladder NL=50,100,150,200, production NL=150 (94.5M cells);
  pilot NL=8 (14,336 cells) and NL=16 (114,688 cells). Two-component FP64
  populations alone take 28.7 GB at NL=150 for one state (excluding temporaries).
- Paper Re sweep at At=.5: 100,500,1000,5000; At sweep at Re=1000:
  .1,.3,.5,.7; PIV comparisons at At=.1. Reported maximum 200,000 steps.
- Implementation follows paper polynomial moment basis, conserved component
  mass/momentum rows, five stress rows 9/11/13/14/15, per-mode Guo factor,
  global Germano–Lilly coefficient (negative clipped to zero),
  interface damping and two-component cross force. Paper weights use
  x+c sign; the existing TensorLBM SC gather uses x-c and reverse coupling
  convention. Existing multiphase MRT helper uses different shear indexing
  and scalar Guo prefactor, so neither helper is silently reused.
- Unlocked choices: linear psi, G=2 (repulsive), equal kinematic viscosities,
  eta=.5, fixed non-shear rates (1.19,1.4,1.2,1.4,1.0),
  resolved velocity as grid-filtered field with separable trapezoid test
  filter, mirrored SC ghosts, seed 20261220, tanh composition width 1.5 cells,
  relative noise .01, mixture equilibrium velocity. These are explicit
  provisional choices; the accessible paper does not give a complete
  numerical parameter lock for them. Raw-equilibrium initialization and
  half-force-corrected rest are distinguished. The latter ensures mixture
  macro velocity starts at zero.
- `apparent_atwood` is a signed contrast of mean total density in the upper
  and lower eighths; after mixing it is not a material density ratio.
  Fronts are sampled extrema of normalised composition threshold 0.5 at
  cell centers (not paper-digitalized front trajectories). Sampling every
  5 steps, `c_dsm` and `nu_t_max` are from the preceding collision.
  The histories record diagnostic failures, not calibrated physics.

## Results (2026-12-20)

| Case | NL | Steps sampled through | Sampled max Ma | Final apparent At |
|---|---:|---:|---:|---:|
| At=.5 Re=100 g>0 | 8 | 80 | .71510 | -.40022 |
| matched zero gravity | 8 | 80 | .71412 | -.39432 |
| At=.1 Re=100 g>0 | 8 | 80 | .30173 | -.07456 |
| At=.1 Re=5000 g>0 | 8 | 80 | .30595 | -.07508 |
| corrected rest, g=0 | 8 | 80 | .71576 | -.39333 |
| corrected rest, g=0, finer | 16 | 20 | .67803 | .50000 |
| corrected rest, g=0, DSM off | 8 | 80 | .73185 | -.39301 |
| equal density, coupling on, g=0 | 8 | 80 | .23283 | -.00002 |
| unequal density, coupling off, g=0 | 8 | 30 | .59088 | .44529 |
| equal density, coupling off, g=0 | 8 | 30 | 3.88e-16 | 0 |

All ten conserved component mass to relative error <= 2.54e-16 at sampled
times; all ten had negative populations at some sampled times (including the
uncoupled equal-density composition diagnostic). A local Ma<=.1 diagnostic
gate failed in nine. Negative density was observed in four cases at step 80.
Six targeted mechanics tests passed, including moment/force conservation,
closed-wall streaming, rest state, scale and SGS damping. Ruff passed on
changed Python files. No external-reference acceptance criterion passed.

The nearly identical gravity and no-gravity outcomes, persistence with
initial-rest correction, DSM disabled, and finer grid, and the uncoupled
control isolate a large startup artifact **in this provisional implementation**.
Eq.10 also implies a pressure mismatch for nearly pure bulk phases:
p_H - p_L = (1-rho_L)/3 when cross interaction vanishes in either pure bulk.
At=.5 this is .2222 lattice pressure, about 139 times rho_H U*²;
at=.1 it is .0606, about 38 times rho_H U*². This motivates a pressure/coexistence
audit; it does not prove the published method itself fails, because the exact
initial coexistence state, pseudopotential and calibration are not locked.
The equal-density coupled control also has startup transients and negative
populations, so pressure mismatch is not the sole mechanism.

## Reproduce

From the repository root in an environment with torch, NumPy, matplotlib:

```sh
PYTHONPATH=src python -m pytest -q tests/test_rti3d_dsm.py
B=benchmarks/pending/rti3d_yin2026
PYTHONPATH=src python "$B/run.py" --out /tmp/rti/gravity
PYTHONPATH=src python "$B/run.py" --gravity-factor 0 --out /tmp/rti/zero_gravity
PYTHONPATH=src python "$B/run.py" --atwood .1 --out /tmp/rti/at01_re100
PYTHONPATH=src python "$B/run.py" --atwood .1 --re 5000 --out /tmp/rti/at01_re5000
PYTHONPATH=src python "$B/run.py" --gravity-factor 0 --force-corrected-rest --out /tmp/rti/rest_zero_g
PYTHONPATH=src python "$B/run.py" --nl 16 --steps 20 --gravity-factor 0 --force-corrected-rest --out /tmp/rti/rest_fine_zero_g
PYTHONPATH=src python "$B/run.py" --gravity-factor 0 --force-corrected-rest --no-dsm --out /tmp/rti/rest_zero_g_no_dsm
PYTHONPATH=src python "$B/run.py" --atwood 0 --gravity-factor 0 --force-corrected-rest --out /tmp/rti/equal_density_zero_g
PYTHONPATH=src python "$B/run.py" --steps 30 --coupling 0 --gravity-factor 0 --force-corrected-rest --out /tmp/rti/uncoupled_unequal
PYTHONPATH=src python "$B/run.py" --atwood 0 --steps 30 --coupling 0 --gravity-factor 0 --force-corrected-rest --out /tmp/rti/uncoupled_equal
python "$B/plot.py" "$B/evidence" /tmp/diagnostics.png
```

Raw diagnostic histories and metadata are under evidence; the runner saves
actual midplane composition, total density, ux and uz in compressed NumPy files.

## Next gates (not waived)

1. Request author input/source for psi, G, coexistence initialization,
   viscosity ratio, fixed MRT rates, filters, eta, gravity/time conversions,
   surface tension and exact BCs. Reconcile initial pressure and density
   ratio, run flat interface at zero gravity and hydrostatic stable layering.
   Require pressure equilibrium, phase separation, measured density contrast
   and low spurious velocity; fit surface tension from Laplace law on >=3
   radii and report Mach/negative population/conservation throughout.
2. Recover linear 3-D RT growth with pressure-matched, surface-tension-
   calibrated model; compare with independent finite-depth viscous reference.
   Compare DSM off, fixed SGS and DSM with the same grid/parameters.
3. Digitize paper density/velocity profiles (Fig.3) and fronts (Figs.10+)
   with uncertainty and freeze the comparison. Run NL=50/100/150/200
   before any claim, with blocked/chunked multi-GPU implementation as needed;
   retain raw profiles, front histories and full fields.
4. Compare Re/At sweeps and independently defined phase transition metrics,
   including measured PIV uncertainties, rather than tuning to 29/32 s.
   A material change of model must be labelled as an independent comparison,
   not exact reproduction. Scientifically promote only after independent
   review with <=10% front/velocity/profile error on declared windows and
   demonstrated grid independence; the proposed threshold is Tensor's
   gate, not an accuracy claim by the paper.

Do not move this benchmark into verified while startup gates fail.

## P1: executable pressure-based comparator (2026-12-20)

The SC startup fault is **not** concealed by replacing the paper model. The
separate `tensorlbm.rti3d_cac` path reuses the repository's D3Q19 CAC/HCH
equilibrium, phase advection source, pressure source and prior W=4 Laplace
calibration (see `benchmarks/verified/laplace_cac_phasefield/`). It solves
variable-density RTI with conservative phase evolution, capillary force and
hydrostatic initialization, conservative halfway no-slip z walls, periodic x/y
(default), optional side walls, TRT or experimental raw moment MRT, and optional
globally reduced, interface-damped DSM. Molecular stress relaxation is
preserved when blending non-stress MRT rates. This is a different interface,
EOS and force formulation from Yin's Shan–Chen; not a strict reproduction.

FP64 CPU evidence from the pinned modules, not a full repository import or
GPU run (see `evidence/p1/`). The older TRT receipts predate addition of the
MRT-specific blend field; the TRT collision is unchanged. Sampled health gates
are not reference accuracy and do not bound unobserved steps.

| Case | Steps reached | Sampled maximum Ma | Phase inventory relative error |
|---|---:|---:|---:|
| Flat, g=0 | 300 | 8.87e-7 | 2.50e-14 |
| Stable gravity-stratified rest | 300 | 2.69e-6 | 2.65e-14 |
| At=.5, Re=100, perturbed | 600 | .006881 | 5.16e-14 |
| At=.5, Re=5000, TRT+DSM | 600 | .011614 | 5.16e-14 |
| At=.5, Re=5000, MRT+DSM blend .05 | 600 | .011608 | 5.16e-14 |
| same, blend .1 | 570 (failed) | .131867 | 4.89e-14 |
| same, blend .25 | 300 (failed) | .631016 | 2.59e-14 |
| same, blend 1 | 120 (failed) | .370134 | 1.05e-14 |
| At=.5, Re=500, g=0, perturbed | 600 | .000301 | 5.18e-14 |

Perturbation amplitude increased from .25 to .7801 lattice cells at Re=100,
and to .9907 at Re=5000; in the matched zero-g control at Re=500 it decreased
to .1763. This demonstrates qualitative instability vs capillary decay, not
a validated growth rate. The three static Laplace radii 6, 8, 10 have terminal
sigma error +2.013%, -0.622%, -0.384%, respectively; the last three sampled
error magnitudes are all <=2.013%. The calibration is provisional on coarse
grids. No exact paper growth-rate, bubble, spike or turbulence statistics
have yet been matched. NL=8 gives only four cells across the interface.
CPU split/restart at 20 to 40 steps matches uninterrupted f/g/prev bitwise,
including sampled history. 12 focused mechanics tests passed. Default TRT
is preferred for GPU screening. Raw MRT blend=.05 is experimental and not
recommended for production until independently converged.

**GPU dispatch**: [GPU_MISSION.md](GPU_MISSION.md). The executable
`gpu_preflight.py` requires CUDA and compares deterministic cases against
these CPU receipts, aborting at the first failure. The full volume phase
field can be recorded at arbitrary sampling stride; NPZ phase slice and
profile arrays are computed from actual simulated fields. Checkpoints are
atomic; keep large results outside Git, return manifests and hashes.
The case remains pending.
