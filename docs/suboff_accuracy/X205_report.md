DONE — implementation complete, pending independent verification — X205: 17/17 mutations rejected

## 1. Case introduction
This audit challenges the completion claim of unmerged commit `de86feee2ebd5a177c480f875c618834db75183a`. The target presents a fast-path GEMM equivalence micro-benchmark for the SUBOFF bare-hull workflow. The physical object is the DARPA SUBOFF AFF-1 bare hull, but this report does **not** compute a stationary drag coefficient. The audit asks whether the target exercises the production soft-geometry, boundary and force-observer chain or only a periodic collision kernel.

| parameter | value |
|---|---|
| lattice / collision | D3Q19 / BGK |
| L | 12 and 20 lattice units |
| Re | 1000 |
| u_in | 0.06 |
| soft-band eps | 0.5 |
| steps per controlled case | 50 |
| initial field | uniform equilibrium |
| backend | default torch |
| remote / GPU work | none |

## 2. Method
The exact target source was snapshotted and hashed. The audit combined static AST inspection, an unmodified target pytest replay, runtime call instrumentation, and a three-arm production-faithful comparison: actual production executor, independent `_mm_out` reference, and the same reference with only the two collision products routed through `_mm`. Geometry, initial field, boundary order, force observer, dtype, relaxation time and step count were held fixed. A strict evidence gate then challenged the result with predeclared mutations and legal controls.

## 3. Results
The target pytest reports **6 passed**, but the target has zero direct `_mm`/`_mm_out` call sites and zero soft-geometry, boundary or force-observer calls. Its timing assertion only checks `dt > 0.0`.

| L | steps | production vs reference field maxrel | production vs reference force maxrel | `_mm` vs `_mm_out` field maxrel | `_mm` vs `_mm_out` force maxrel |
|---:|---:|---:|---:|---:|---:|
| 12 | 50 | 0.000e+00 | 3.457e-08 | 0.000e+00 | 0.000e+00 |
| 20 | 50 | 0.000e+00 | 4.030e-08 | 0.000e+00 | 0.000e+00 |

The strict gate rejected **17/17** mutations and accepted **4/4** legal controls. The regression suite reports **38 passed**.

## 4. Figure
The figure shows a final density field, the complete force history, and the force-route difference for the L=12 controlled case. The `_mm` and `_mm_out` curves overlap; the production-reference difference is at force-text rounding scale.

## 5. Caveats and limitations
- All controlled cases are **未定常**: warm-up is zero, flow-through is below five, and no block confidence interval is claimed.
- No `C_T`, experimental-anchor error, grid-convergence or engineering-acceptance claim is made.
- The target's six passing tests do not establish production-semantic coverage.
- The review uses the same executor and production kernels; different-model independent review remains pending.
- No remote compute, GPU, concurrency, permission, rollback or resource-exhaustion campaign was run.

## 6. Error determination
| quantity | result | reference / threshold | error | <3%? |
|---|---|---|---|---|
| final field, production vs reference | 0.000e+00 / 0.000e+00 | maxrel ≤ 1e-6 | within numerical route threshold | not a physical-accuracy test |
| force history, production vs reference | 3.457e-08 / 4.030e-08 | maxrel ≤ 1e-6 | within numerical route threshold | not a physical-accuracy test |
| `_mm` vs `_mm_out` | 0.0 / 0.0 | maxrel ≤ 1e-6 | bitwise equal | not a physical-accuracy test |
| stationary `C_T` vs experiment | not computed | AFF-1 anchor not invoked | not evaluated | **not evaluated** |

The answer to “within 3% of the experimental anchor?” is **not evaluated**, because this audit intentionally produces no stationary physical `C_T`. The supported conclusion is narrower: the two matrix-product routes are numerically equivalent on the production-faithful micro-probe, while the target's own evidence does not cover that production chain.

**Disposition: REQUEST_CHANGES_TO_X198; pending independent review.**
