# Equal-area section drag | NGO-02 to NGO-05

TensorLBM owns the wall, D2Q9 evolution and load verification. The optional
benchmark reads [TensorCAD section v1](https://github.com/cxs503/TensorCAD/blob/c5d43a971cd8bae0828ccd63d55acb69f62314e1/benchmarks/neural_airfoil/SECTION.md)
tables and sends the identical geometry to an independent
[TensorFEM calculation](https://github.com/cxs503/TensorFEM/tree/32727acf858ee68ad5d6c3f7fdebc98b1219dd08/benchmarks/ngo05).
No external repository is needed to import the new solver-local module.

## Reproduction

Use sibling checkouts of TensorCAD c5d43a971cd8bae0828ccd63d55acb69f62314e1
and TensorFEM 32727acf858ee68ad5d6c3f7fdebc98b1219dd08. From the TensorLBM
root on Linux, with g++, Python 3.12, CPU torch, numpy, scipy, safetensors
and pytest installed, run the following commands.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
B=benchmarks/ngo_airfoil
OUT=outputs/ngo
CAD=../TensorCAD
FEM=../TensorFEM
PYTHONPATH=src python -m pytest -q tests/test_section_links.py
PYTHONPATH="$CAD" python "$CAD/benchmarks/neural_airfoil/run.py" --output "$OUT/model"
PYTHONPATH="$CAD:$CAD/benchmarks/neural_airfoil" python "$B/cases.py" \
  --weights "$OUT/model/weights.safetensors" --out "$OUT/input"
PYTHONPATH=src python "$B/optimize.py" --inputs "$OUT/input" --out "$OUT/lbm" --full
PYTHONPATH="$FEM/src" python "$B/compare_fem.py" --inputs "$OUT/input" \
  --result "$OUT/lbm/result.json" --fem "$FEM" --out "$OUT/fem.json"
```

Omit `--full` for the PR-sized coarse search and gradient checks. The workflow
also runs FEM on PRs. It runs the larger LBM matrix on main and manual dispatch.
The executable compiles the local C++17 source into a temporary shared object.
Use trusted compiler and checkout paths. Weights are safetensors. Every CSV
comes with dimensions, controls and SHA-256 digests for both payload and model.
Retraining on different Torch builds can produce different sections.
Check input hashes before comparing exact cases.

## Discretization and checks

* Unit chord, symmetric section, zero incidence, Re=40. In the reference CAD
  implementation a neural field trained on closed NACA 00xx sections supplies
  upper and lower crossings. The half-width is symmetrized and blended with
  analytic ends. The conditioning variable t changes the learned profile.
  Its value differs from final thickness after area normalization. The second
  coordinate z scales half-height by exp(z(2x-1)) before normalization.
  The admissible tables preserve chord, have positive interior and full
  thickness between 0.10 and 0.16, and have common trapezoid area to 1e-12.
  Each solver fits its own discrete boundary to the same table.
* D2Q9 FP64, BGK tau=0.5+3 U N/Re, nonperiodic Zou-He inlet and density outlet
  with zero transverse velocity, specular horizontal sides. The domain is
  7 by 4 chords. The nose is 2+shift/N chords downstream of the inlet.
  FEM uses a fixed 2-chord upstream extent and a natural stress outlet.
  Outlet and compressibility differences remain. A smooth error-function
  inlet ramp over 30 convective units suppresses the startup pressure waves
  seen in initial abrupt-start trials. Each production run goes to time 50.
  The last 10 units are averaged and compared with the previous 10.
* The wall uses linear interpolation in sqrt(x), 48 bisections then the
  first-order implicit derivative at fixed cut links. Pinned axial tips have
  zero derivative. Changes of lattice occupancy, interpolation interval,
  tangency and BFL branch can invalidate linearization. The derivative tests
  check both the occupancy and donor masks at both FD endpoints. Sparse
  signs cannot exclude subcell features or multiple intersections in
  arbitrary profiles. Only resolved, simple crossings are supported.
* The Torch reference calls the existing GEMM collision and common BFL
  interpolation. The long run precomputes BFL weights through that same
  interpolation and JVP, then propagates a scalar forward tangent through
  the full population history using dual arithmetic. Cross-checks compare
  all final populations, the full load history and both mean drag derivatives
  against Torch reverse AD for two short trajectories. Stationary body force
  sums (outgoing + reflected) times the lattice direction. CD=2 Fx/(U² N).
* Exploratory regression guards require positive finite final populations,
  density within [0.95,1.05], positive drag, |CL| below 1e-8, final relative
  volumetric flow mismatch below 0.005 and CD window drift below 1e-4.
  The standard deviation must be below 2e-4. These thresholds describe this
  prototype. They do not certify grid independence. No rest-mass repair
  is applied. The maximum measured flow mismatch was 0.245%.
* One bounded coordinate sweep takes z first and recalculates the t slope
  at the accepted profile. Each move requires a fresh primal solve with an
  Armijo decrease. A separate 12-design discrete search on N=24 picks the
  holdout candidate. The two choices agreed. Higher-resolution LBM and FEM
  results do not enter the objective. All accepted profiles here lie on
  the sampled parameter bounds. Continuous optimality remains open.

## CPU evidence

[Raw per-run metrics](cpu.json) cover 47 trajectories evaluated in batches.
Wall times include concurrent work and are unsuitable for speedup claims.
At N=24 the two steps changed CD from 0.79928530 to 0.79336799 and then
0.79306043. Final t=0.14, z=0.65. The projected area was 0.0817248843981
for both baseline and candidate. The maximum full thickness changed from
0.118396 to 0.110753. Baseline gradient comparisons used fully regenerated
CAD profiles at ±1e-5, with maximum absolute discrepancies 2.16e-10 (N=24)
and 4.16e-11 (N=40). The local derivatives vary with the grid.

| Solver | Case | Baseline CD | Candidate CD | Relative drop |
| --- | --- | ---: | ---: | ---: |
| LBM | N=24, U=.075 | .799285 | .793060 | .779% |
| LBM | N=40, U=.075 | .793487 | .786967 | .822% |
| LBM | N=64, U=.075 | .791499 | .784607 | .871% |
| LBM | N=40, U=.075, shift=.73 | .794918 | .788362 | .825% |
| LBM | N=40, U=.05 | .792673 | .786039 | .837% |
| LBM | N=64, U=.05 | .790535 | .783591 | .878% |
| Q2/Q1 FEM | 1920 elements, extent 2 | .786722 | .781003 | .727% |
| Q2/Q1 FEM | 1920 elements, extent 4 | .736256 | .731600 | .632% |

The common shift is .37 unless specified. Re remains fixed throughout.
At N=40, U=.075 an equal six-value z sweep with fixed t gave a .813%
reduction for the hybrid section and .818% for an area-matched analytic
NACA control, each against its own baseline. The analytic control reached
CD=.786888. The additional t optimization reached .786967. Mesh and domain
sensitivity exceed this gap. The calculations support a drag reduction
relative to the hybrid baseline. Superiority over analytic geometry,
unbounded-flow predictions, experimental validation, 3D or high-Re
performance and universal gradients across topology changes remain open.
