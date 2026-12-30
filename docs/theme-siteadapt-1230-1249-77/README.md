# Production D3Q19 torch-wheel smoke extension

## ① Case introduction

This is a software-compatibility case for the production three-dimensional LBM path used by SUBOFF-class calculations. It does **not** compute SUBOFF geometry, forces, or a drag coefficient. The added physical kernel is one periodic D3Q19 BGK collision followed by one periodic streaming step.

| Parameter | Value |
|---|---:|
| Lattice | D3Q19, 19 directions |
| Grid `(nz, ny, nx)` | 6 × 5 × 4 |
| State dtype | float64 |
| Relaxation time `tau` | 0.8 |
| Threads | 1 |
| Initial field | Deterministic sinusoidal density and three velocity components |
| Numerical gate | 1e-12 |

The existing four-check wheel suite remains the baseline: import/public API, FP64 linear algebra, FP64 GEMM against a scalar reference, and a D2Q9 single step. The new check adds the production D3Q19 kernel so a candidate interpreter cannot pass only the two-dimensional path.

## ② Method

1. Run the existing four-check suite unchanged.
2. Build the initial D3Q19 equilibrium field with an independent NumPy implementation and an explicit local lattice table.
3. Run production `collide_bgk3d`, `stream3d`, and `stream3d_roll` from `tensorlbm.solver3d`.
4. Compare production moments and equilibrium with the deterministic fields; compare the streamed state with an independent NumPy BGK-plus-`roll` reference; compare the two production streaming paths.
5. Validate exact report schemas, numeric types, timestamp order, duration coverage, mass/drift consistency, hash shape, source-file hashes, and all predeclared numerical gates.
6. Authenticate a saved report with `--check`: validate it, rerun all five checks, and compare every semantic field except timestamps and durations.

The independent reference does not import production lattice velocities or weights. A separate test confirms that its direction order and rational weights match the production table, so a future table-order change cannot silently invalidate the comparison.

## ③ Calculation results

The real run produced **5/5 PASS** (base PASS, D3Q19 PASS). The combined regression run reported **65 passed** (1 third-party deprecation warning) in 23.89 s.

| Quantity | Observed | Gate | Result |
|---|---:|---:|---|
| Mass relative drift | 0 | ≤ 1e-12 | within gate |
| Moment max absolute error | 4.4408920985006262e-16 | ≤ 1e-12 | within gate |
| Equilibrium max absolute error | 1.6653345369377348e-16 | ≤ 1e-12 | within gate |
| Independent-reference max absolute error | 1.6653345369377348e-16 | ≤ 1e-12 | within gate |
| `stream3d` vs `stream3d_roll` max absolute difference | 0 | ≤ 1e-12 | within gate |
| Minimum population | 0.024368548808211814 | > 0 | positive |
| Input SHA-256 | `821fdb052051cd8bb8ae7b120aae0b2b4d046246fc2cf4ae085e1eaa628bd2fb` | 64 lowercase hex | valid |
| Output SHA-256 | `5a96ca3bac565948e4531b4a4434416a4d10cc0c5232da64183029d918c2b62c` | 64 lowercase hex | valid |

The saved report passed fresh replay with zero mismatches. A coherent output-hash forgery that remains structurally valid was rejected by replay with one mismatch and CLI exit code 1.

## ④ Figures

No field cloud map or physical comparison curve is included. This task is a deterministic software-contract and kernel-equivalence smoke test, not a physical flow simulation; a cloud map would not add evidence about wheel compatibility. The numerical comparison is fully specified by the table and raw JSON.

## ⑤ Notes, pitfalls, and scope

- The suite runs in the current interpreter only. No alternate wheel was installed or downloaded.
- The D3Q19 case is one tiny periodic step. It does not establish long-run stability, grid convergence, turbulence-model accuracy, or SUBOFF drag accuracy.
- Structural validation alone cannot prove that a number was executed. The `--check` replay path is therefore required for authentication.
- Replay is not a cryptographic signature: a report copied from an identical fresh execution is intentionally indistinguishable.
- The source hashes bind the tool, base suite, and strict validator. Changing any of them invalidates old evidence.
- The test does not replace independent engineering verification or legally required professional review and sign-off.

## ⑥ Error judgment

There is no experimental or literature baseline for this software smoke case, so a physical **“<3%”** judgment is **not applicable**. Relative to the predeclared software gate, the largest observed error is 4.4408920985006262e-16, which is 0.044409% of the 1e-12 gate and therefore also below 3% of that gate. This is a numerical-consistency statement only, not a claim of engineering accuracy.

## Experimental design (predeclared)

- **Decision:** whether candidate-wheel qualification should include the production D3Q19 path.
- **Alternatives:** A = keep D2Q9 only; B = add a D3Q19 numerical check; C = B plus dual-stream comparison and strict fresh replay. C was selected.
- **Hypothesis:** the existing suite can pass while leaving production D3Q19 untested; C will reproduce 5/5 PASS on the real interpreter and reject coherent non-executed reports.
- **Baseline/control:** unchanged four-check suite; independent NumPy reference; `stream3d` versus `stream3d_roll`.
- **Thresholds:** all errors and mass drift ≤ 1e-12; minimum population > 0; finite outputs; stable replay fields exactly equal.
- **Variables/confounders:** fixed FP64, grid, `tau`, deterministic fields, and thread count. No performance comparison or hardware attribution is made.
- **Repetitions:** one real suite per pytest session plus CLI replay; the deterministic micro-case does not support statistical performance inference.
- **Environment:** repository Python, CPU torch, `PYTHONPATH=src`, one thread by default; no download, installation, remote job, or GPU.
- **Analysis:** validate the real baseline first, then replay predeclared structural and coherent semantic mutations. Missing checks are reported as not run.
- **Stopping/interpretation:** two failed repair rounds would be reported as HONEST-FAIL. A PASS here means only that the tested software paths agree on this interpreter and deterministic case.

## Adversarial self-review

**Reviewed artifacts:** the new tool, its tests, `evidence.json`, replay output, and the combined pytest log.

**Independence limitation:** this review is by the implementing agent in the same repository and interpreter. It is a self-review, not an independent model-family verification.

**Scope/checks performed:** real 5/5 execution; independent NumPy reference; production dual-stream comparison; 48 new tests; 17 unchanged base-suite tests; 18 invalid structural mutations; 14 coherent semantic forgeries passed through structural validation and then rejected by replay; CLI positive and negative checks; source-hash binding; site gate.

**Findings:**

1. **Medium, fixed — duplicated deterministic field definitions.** The first draft generated the density/velocity fields in two places, creating a silent drift risk. Both paths now call one `_deterministic_fields()` helper; deterministic replay tests pass.
2. **Medium, mitigated — valid numbers need not be executed numbers.** Structural validation cannot authenticate execution. Fresh replay was added and rejects all 14 predeclared coherent forgeries.
3. **Low, accepted limitation — replay is not cryptographic.** An identical report from an identical fresh run remains acceptable by design. Consumers requiring signature semantics must add an external signing layer.
4. **Low, accepted limitation — single interpreter and one step.** Alternate wheels, no-LAPACK execution of this wrapper, GPU, distributed execution, long-run stability, and physical benchmarks were not run.

**Checks not run:** alternate torch wheel; full wrapper under LAPACK fault injection; GPU; multi-node; long-run stability; physical SUBOFF benchmark.

**Overstated claims avoided:** no “engineering validated”, no physical accuracy claim, no performance promise, and no claim that all possible malformed reports are detected.

**Disposition:** implementation and local evidence are ready for independent review. The executor does not self-approve engineering usability; final disposition is **pending independent verification**.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py \
  --threads 1 --output docs/theme-siteadapt-1230-1249-77/evidence.json

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py \
  --check docs/theme-siteadapt-1230-1249-77/evidence.json --threads 1

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_1625_80_wheel_smoke.py \
  tests/test_theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py
```

## Resource use and deduplication

- Smoke wall time: 3.447 s; base 3.435 s; D3Q19 step 0.011681 s.
- Combined pytest wall time: 23.89 s.
- Remote jobs: 0; node-hours: 0; GPU jobs: 0.
- Deduplication checked the theme claim ledger, the latest 30 repository commits, open pull requests, the existing four-check wheel suite, the no-LAPACK smoke, and the installed-wheel isolation/inventory gates. The increment is the first production D3Q19 BGK plus dual-stream single-step check with independent NumPy comparison and fresh replay authentication.
