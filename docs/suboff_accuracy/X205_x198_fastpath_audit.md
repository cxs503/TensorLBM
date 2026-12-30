# X205 — adversarial audit of the X198 fast-path GEMM equivalence claim

**Disposition: REQUEST_CHANGES_TO_X198. Status: pending independent review.**

## 1. Case and acceptance contract

Reviewed commit: `de86feee2ebd5a177c480f875c618834db75183a`.  Target: `tools/suboff_accuracy/x198_fastpath_gemm.py`.
The claim under review is that the target tests the production fast path through `gemm_step._mm` with bitwise/`1e-6` equivalence.  The audit separates operator equivalence from production-semantic coverage.

## 2. Method

The audit parses the exact target snapshot, replays its pytest, instruments runtime calls, and builds an independent single-process reference with the production soft geometry, initial field, boundary order, force observer, dtype and buffers.  The only changed variable in the routed arm is `_mm_out` versus `_mm` for the two collision products.  The actual production executor is a third arm.

## 3. Results

- Target pytest: rc=0, counts={'passed': 6, 'failed': 0, 'errors': 0, 'skipped': 0}, wall=111.169 s.
- Target direct `_mm` call sites: 0; direct `_mm_out`: 0.
- Target direct soft-geometry/boundary/force call sites: fluid_weight=0, band_plan=0, soft_mix=0, soft_bounce=0, band_momentum=0, boundaries=0.
- Target timing assertion is tautological: True (only checks elapsed time is positive; no fast/reference ratio or threshold).
- Runtime target probe: `_mm`=16 (canonical arm only), `_mm_out`=0, band_plan=0, boundaries=0, band_momentum=0.

| L | steps | production vs `_mm_out` field | production vs `_mm_out` force | `_mm` vs `_mm_out` field | `_mm` vs `_mm_out` force |
|---:|---:|---:|---:|---:|---:|
| 12 | 50 | 0.000e+00 | 3.457e-08 | 0.000e+00 | 0.000e+00 |
| 20 | 50 | 0.000e+00 | 4.030e-08 | 0.000e+00 | 0.000e+00 |

- Strict mutation campaign: 17/17 rejected.
- Legal controls: 4/4 accepted.
- All controlled cases are **未定常**; no `C_T`, experimental-anchor error, grid-convergence or engineering-acceptance claim is made.

## 4. Severity-ranked findings

### X205-F1 HIGH — target does not exercise production semantics
The target uses `SuboffGrid.big(L)` only for array shape.  It never constructs the hull weight, band plan, inlet/outlet/walls, band momentum or bounce-back.  Therefore a green target test cannot support a production fast-path equivalence claim.

### X205-F2 HIGH — the claimed `_mm` wrapper is not the target fast-path arm
The target fast-path function calls `torch.mm` directly.  `_mm` is reached only indirectly by the canonical `collide_gemm` arm.  The source contains zero direct `_mm` call sites, so the claimed wrapper is not implemented as described.

### X205-F3 MEDIUM — timing assertion is tautological
`test_timing_positive` asserts only that an elapsed-time difference is positive.  It does not compare the two arms, report a ratio, or enforce a performance threshold.

### X205-F4 MEDIUM — no force history or stationarity evidence
The target compares only final populations.  It has no force observer, no `C_T`, no warm-up/sampling split and no confidence interval.  The acceptance language about stationarity is unsupported.

## 5. Checks not run and overstated claims

- No remote compute, GPU, concurrency, permission, rollback or resource-exhaustion campaign.
- No stationary physical `C_T`, experimental-anchor error, grid convergence or engineering acceptance.
- The target's six passing tests are not treated as evidence of production coverage.
- Timing is recorded for provenance only and is not used as a correctness or performance gate.

## 6. Error decision

The reported errors are numerical reconstruction errors against the production-faithful `_mm_out` reference, not errors against the experimental resistance anchor.  All controlled field and force errors are compared with the frozen `1e-6` threshold.  The question “within 3% of the experimental anchor?” is not evaluated because no stationary physical `C_T` is produced.

## 7. Remediation

Replace the target's periodic-only probe with the production-faithful three-arm comparison in this audit; call `_mm` explicitly in the routed arm; retain complete force histories; report stationarity as 未定常 for micro-probes; and keep the strict evidence gate before using the result in a confirmation budget.

## 8. Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x205_x198_fastpath_audit.py --check
PYTHONPATH=src python3 tools/suboff_accuracy/x205_x198_fastpath_audit.py --self-test
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x205_test_x198_fastpath_audit.py
```
