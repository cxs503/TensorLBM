# GEMM dispatcher-backend multi-step equivalence

## Decision and hypothesis

**Decision:** whether the `torch` and `smallk` collision matrix-product backends
can be treated as numerically equivalent to the eager path, and to each other,
for the frozen multi-step D3Q19 soft-sphere case.

**Hypothesis:** with identical FP64 initial populations, geometry, relaxation
time and step count, every sampled drag coefficient, kinetic-energy value and
final population element has maximum relative difference at most `1e-10`.
The evidence must also prove that the optional small-K kernel was actually
called rather than silently replaced by the default backend.

## Case

| Item | Value |
|---|---|
| Lattice | D3Q19 |
| Grid `(nz, ny, nx)` | `[8, 10, 20]` |
| Steps | 20 |
| Relaxation time | 0.8 |
| Density | 1.0 |
| Uniform inlet speed | 0.08 |
| Soft sphere radius | 2.3 |
| Soft epsilon | 0.02 |
| Deterministic seed | 23 |
| Arithmetic | float64 |
| Dispatcher backends | `torch`, `smallk` |
| GEMM forms | `split`, `packed` |

The initial state is uniform equilibrium plus deterministic off-equilibrium
noise. All paths use the same initial tensor object and the same soft geometry.

## Method

1. Resolve `TENSORLBM_GEMM_MM` through the production dispatcher and record the
   requested and resolved backend for each run.
2. Require four direct small-K kernel calls with the production product shapes
   `(4,19)`, `(19,29)`, `(19,4)` and `(19,6)` against 1600 cells. A declined call
   fails the evidence contract instead of being reported as a kernel result.
   Wrap the real kernel entry point with a counter during each rollout; the
   `smallk` backend must return a tensor on every attempt and the `torch`
   backend must never call it.
3. Run eager, split and packed paths for each backend and collect post-stream /
   pre-bounce-back probes for all 20 steps.
4. At every probe compute signed lattice-unit drag coefficient
   `C_D = Fx / (0.5*rho0*U^2*pi*r^2)` and fluid kinetic energy
   `E = 0.5*sum(w*rho*|u|^2)`.
5. Compare both backend/form pairs against eager and compare the two backends
   directly for each form. The same `1e-10` maximum-relative threshold is applied
   to `C_D`, energy and the final population field.
6. Bind the JSON to the exact benchmark and implementation files with SHA-256.
   The verifier rejects non-finite values, incomplete histories, false checks,
   backend mislabelling, fallback probes, stale source hashes and other
   predeclared mutations.

This is a numerical-equivalence test. `C_D` is a lattice-unit normalized
observable, not a physically calibrated drag prediction.

## Results

All values below are read directly from `results.json`.

| Backend | Form | max rel `C_D` vs eager | max rel energy vs eager | max rel final state vs eager |
|---|---|---:|---:|---:|
| `torch` | split | 1.4424701048639337e-15 | 1.9888901013975314e-16 | 5.698271983627333e-15 |
| `torch` | packed | 1.2589587108650995e-15 | 2.2093420686107175e-16 | 5.698271983627333e-15 |
| `smallk` | split | 1.4424701048639337e-15 | 1.9888901013975314e-16 | 5.698271983627333e-15 |
| `smallk` | packed | 1.2589587108650995e-15 | 2.2093420686107175e-16 | 5.698271983627333e-15 |

The direct cross-backend comparison is bit-identical for both forms: maximum
relative difference `0.0` for `C_D`, energy and final state. All four small-K
probe calls returned tensors and had maximum absolute difference `0.0` against
the reference matrix product. Dispatch instrumentation recorded `100` attempts,
`100` kernel returns and `0` fallbacks for the `smallk` rollout; the `torch`
rollout recorded zero small-K calls. The top-level gate is `all_pass = true`.

The test suite reports `45 passed`; it includes 24 predeclared evidence
mutations plus short-history, non-finite-metric, invalid-argmax and CLI
negatives.

## Reproduction

From the repository root:

```bash
PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py \
  --out docs/theme_siteadapt_1230_0003_31/results.json --threads 1
PYTHONPATH=src python benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py \
  --check docs/theme_siteadapt_1230_0003_31/results.json
PYTHONPATH=src python -m pytest -q \
  tests/test_theme_siteadapt_1230_0003_31_gemm_backend_consistency.py
```

Expected verifier summary:

```json
{"backend_form_pairs":4,"check":"PASS","cross_backend_pairs":2,"max_rel_cross_backend":0.0,"max_rel_vs_eager":5.698271983627333e-15,"schema_version":1,"smallk_probe_calls":4,"source_files":4}
```

## Limitations and review status

- The case is intentionally microscopic; it does not establish large-grid
  performance, physical drag accuracy or production deployment validity.
- Only FP64 is covered by the `1e-10` contract.
- Bit-identical results in this case do not imply bit-identical results for all
  shapes, inputs, architectures or future kernel implementations.
- The small-K kernel must build successfully. Unavailability fails closed rather
  than being presented as kernel evidence.
- Independent review: pending.
