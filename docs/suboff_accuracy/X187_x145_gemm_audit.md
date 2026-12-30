# X187 — adversarial audit of the X145 fast-path GEMM completion claim

**Disposition: REQUEST_CHANGES_TO_X145. Status: pending independent review.**

## 1. Case and acceptance contract

X145 claims a 50-step comparison between the production fast executor and a GEMM reference, with field and force relative differences at most `1e-6`. The reviewed commit is `5a3a4be9f4456ba16d9aa712f18ee4f28b615a94`.

## 2. Method

The audit uses static call-graph inspection, the unmodified X145 pytest and script, and an independently written single-process reference that reproduces the production geometry, initial field, boundary order, force observer and float32 collision buffers. The only changed variable in the routed arm is `_mm_out` versus `_mm` for the two collision products.

## 3. Results

- X145 pytest: rc=1, counts={"errors": 3, "failed": 1, "passed": 0, "skipped": 1}.
- X145 test reference call sites: 0; `pass_timing=True` is constant: True.
- X145 `run_audit`: `FileNotFoundError` after 50 fast steps and 0 reference steps.
- X145 inlet probe: `TypeError`.

| L | steps | fast vs `_mm_out` field | fast vs `_mm_out` force | `_mm` vs `_mm_out` field | `_mm` vs `_mm_out` force |
|---:|---:|---:|---:|---:|---:|
| 12 | 50 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 20 | 50 | 0.000e+00 | 7.064e-08 | 0.000e+00 | 0.000e+00 |

- Strict mutation campaign: 18/18 rejected.
- Legal controls: 4/4 accepted.

## 4. Interpretation

The controlled probe supports numerical equivalence of the two matrix-product routes at the predeclared `1e-6` threshold. It does not support X145's completion claim: the committed tests never call the reference path, the timing assertion is unconditional, the force parser reads zero rows, and the standalone script fails before making its comparison.

## 5. Limitations

- Micro probes are transient equivalence checks, not stationary drag calculations.
- No experimental `C_T`, grid-convergence, remote-compute or engineering-acceptance claim is made.
- Same-executor review; independent model-family review remains pending.
- Timing includes process startup for the fast arm and is not used as a correctness gate.

## 6. Error decision

The relevant errors are numerical reconstruction errors against the production-faithful `_mm_out` reference, not errors against the experimental resistance anchor. All controlled field and force errors are compared with the frozen `1e-6` threshold. The question “within 3% of the experimental anchor?” is not evaluated because no stationary physical `C_T` is produced.

## 7. Remediation

Replace the tautological X145 tests with the controlled probe, parse numeric force rows, consume `run_suboff_fast`'s returned dump arrays, use `InletSpec(ux=...)`, and record all 50 force samples. Keep the strict evidence gate before using the result in a confirmation budget.
