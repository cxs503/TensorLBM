# SME GEMM benchmark timing-availability contract

## 1. Case and contract

The FP64 and BF16 SME GEMM microbenchmarks probe a native route before timing it. The required contract is that a route returning `False` after a successful availability probe must abort the benchmark rather than contribute a timing sample or a GFLOPS value. Routes returning `None` or `True` retain their existing meaning.

This is a solver-local benchmark-integrity change. It does not alter numerical kernels, solver APIs, or cross-repository contracts.

## 2. Method

The pre-fix source at commit `23577e7b874a5f52894eb018d69ba828849f7a45` was loaded directly and driven with a scripted SME route that succeeded for availability/equivalence and then returned `False`. The same route was failed during warmup and during the first timed call. After the fix, the identical control-flow matrix was rerun against both benchmark modules. Legal `None` and `True` returns were retained as controls.

## 3. Results

### Pre-fix counterexample (not a performance measurement)

| Benchmark | Failure phase | Available flag | Reported GFLOPS | Samples |
|---|---|---:|---:|---:|
| fp64 | warmup | True | 170.579701 | 2 |
| bf16 | warmup | True | 2074.852543 | 2 |
| fp64 | timed | True | 178.527859 | 2 |
| bf16 | timed | True | 1070.074257 | 2 |

All four pre-fix rows were marked available and contained finite positive timing samples despite the route returning `False`.

### Post-fix contract probes

| Benchmark | Phase | Position | Rejected | Calls |
|---|---|---|---:|---:|
| fp64 | warmup | first | True | 1 |
| fp64 | warmup | later | True | 2 |
| fp64 | timing | first | True | 2 |
| fp64 | timing | later | True | 3 |
| bf16 | warmup | first | True | 1 |
| bf16 | warmup | later | True | 2 |
| bf16 | timing | first | True | 2 |
| bf16 | timing | later | True | 3 |

Failure rejection: 8/8; false accepts: 0. Legal controls: 4/4.

### Test and smoke evidence

| Command group | Exit code | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| new_contract_tests | 0 | 23 | 0 | 0 |
| existing_sme_tests | 0 | 14 | 0 | 29 |
| variant_and_t08_tests | 0 | 75 | 0 | 0 |
| contract_check | 0 | 0 | 0 | 0 |

| Benchmark smoke | Rows | Available | Max relative error | Finite timings |
|---|---:|---:|---:|---|
| fp64 | 12 | 9 | 2.303e-17 | True |
| bf16 | 12 | 9 | 1.672e-06 | True |

## 4. Figures

No field plot or physical comparison curve is included: this task exercises benchmark control flow with scripted route returns, not a fluid field or a physical performance claim. The relevant evidence is the tabulated call/return matrix and numerical smoke errors.

## 5. Limitations and notes

- The scripted failures are contract probes, not measurements of native-kernel reliability or performance.
- Native SME execution was unavailable in the test container; native-only tests were skipped. Portable and wheel routes were exercised.
- The fix checks the boolean route contract exactly: only `False` aborts. `None` remains valid for routes that historically returned no value.
- No remote job was used.

## 6. Error judgment

There is no physical or experimental baseline in this task, so the scientific `<3%` criterion is not applicable. The software acceptance criteria are explicit: 8/8 scripted failures rejected, 0 false accepts, and 4/4 legal controls passed. Numerical smoke errors were compared with the existing benchmark tolerances: FP64 max 2.303e-17 <= 1e-12; BF16 max 1.672e-06 <= 1e-2.

Disposition: implementation and container evidence complete; pending independent review.
