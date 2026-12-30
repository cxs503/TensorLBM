# Common GEMM output-dispatcher storage-overlap guard

## 1. Case and contract

`tensorlbm.gemm_step._mm_out` is the allocation-free output dispatcher used by the SUBOFF fast-path collision products. Its contract is inference-only `out = a @ x`; the output must not overlap either input while the product is being read.

The failure mode is specific to the dispatcher fallback: the small-K kernel rejects an overlapping output, but the subsequent `torch.mm(..., out=out)` can silently overwrite an input and return a wrong result. The production executor also uses disjoint views of one packed storage, so a correct guard must distinguish **shared storage** from **overlapping byte ranges**.

| Case family | `a` shape | `x` shape | `out` shape | Purpose |
|---|---:|---:|---:|---|
| FP32/FP64, `out=a` | 4×7 | 7×7 | 4×7 | Exact input/output overlap |
| FP32/FP64, `out=x` | 7×7 | 7×4 | 7×4 | Exact input/output overlap |
| Legal controls | 4×19 | 19×257 | 4×257 | FP32/FP64 × torch/smallk × contiguous/noncontiguous |
| Production-layout control | 4×19 | 19×257 view | 4×257 view | Disjoint slices of one 29×257 storage |

## 2. Method and predeclared decision rule

The decision was whether `_mm_out` needed a pre-dispatch overlap guard. The alternative was to rely on the small-K kernel rejection; that alternative is insufficient because the torch fallback remains reachable.

- Hypothesis: four same-shape alias cases are silently accepted by the current dispatcher, mutate one input, and differ from an independent `torch.mm` reference by more than `1e-3` absolute error.
- Primary metric: alias rejection count and input bitwise preservation.
- Secondary metric: legal-output bitwise equality with `torch.mm`.
- Predeclared pass rule: 4/4 alias cases rejected before backend resolution; 0/4 inputs mutated; 8/8 legal controls bitwise equal; no tolerance relaxation.
- Controlled variables: dtype, alias target, backend, output layout, shapes, and seeds were fixed in the audit script.
- Confounders checked: disjoint same-storage views, noncontiguous outputs, small-K unavailability/fallback, and shifted overlapping views.
- Repetitions: one deterministic audit per case plus parameterized pytest coverage; this is a correctness contract, so timing variance is not a decision variable.
- Environment: CPU-only micro tensors; no remote jobs; no production service access.
- Analysis: compare against `torch.mm` computed from cloned inputs; hash inputs before/after; record exact exception type; require bitwise equality for legal controls.
- Safety/resource limits: tens matrices and unit tests only; no downloads, no credential access, no node-exclusive work.
- Interpretation limit: operator-contract evidence only; it is not a SUBOFF engineering-accuracy or performance claim.

## 3. Results

All numbers below are injected from `before.json`, `after.json`, and `validation.json`.

| Alias case | Before outcome | Before max abs error | Before inputs unchanged (a/x) | After outcome | After inputs unchanged (a/x) |
|---|---|---:|---|---|---|
| float32_out_a | returned | 6.564111709594727 | False/True | rejected (ValueError) | True/True |
| float32_out_x | returned | 6.874291896820068 | True/False | rejected (ValueError) | True/True |
| float64_out_a | returned | 6.229444513663283 | False/True | rejected (ValueError) | True/True |
| float64_out_x | returned | 5.196304751726553 | True/False | rejected (ValueError) | True/True |

- Before: 4/4 alias cases returned, 4/4 mutated an input, maximum absolute error 6.8742918968200684.
- After: 4/4 alias cases rejected with `ValueError`, 0/4 mutated an input.
- Legal controls: 8/8 bitwise equal to `torch.mm` after the fix; the same 8/8 were bitwise equal before the fix.
- Additional pytest controls: disjoint same-storage views remain legal for FP32/FP64 × torch/smallk, and shifted overlapping views are rejected.

| Test suite | Exit code | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| `gemm_step_regression` | 0 | 37 | 0 | 0 |
| `new_alias_tests` | 0 | 24 | 0 | 0 |
| `route_audit_related` | 1 | 24 | 2 | 0 |
| `smallk_out_contract` | 0 | 18 | 0 | 0 |

The related route-audit suite has two failures. `executed_kernel_missing` was reproduced on the unchanged `origin/main` version of `gemm_step.py`; it is a pre-existing small-K fallback-contract failure. `source_digest_mismatch` is expected because that historical evidence binds the previous source hash; it was not rewritten to pretend the old run used the new source.

## 4. Figures

No field plot is included. This is a backend buffer-contract fix with scalar error and bitwise-equality evidence, not a flow-field computation; a contour plot would not test the claimed invariant. The tabulated raw evidence is in `before.json` and `after.json`.

## 5. Notes, limitations, and adversarial review

- The guard uses a conservative byte interval for strided tensors. It permits disjoint slices of one storage while rejecting exact and shifted overlaps. Non-strided inputs now fail closed before backend dispatch.
- The small-K kernel still conservatively rejects all same-storage outputs, including disjoint production views, and falls back to torch. This behavior predates the fix and is recorded by the related route-audit failure.
- The full repository suite was not run. The historical route-audit evidence was not regenerated because its current verifier already rejects the pre-existing fallback behavior.
- Independence limitation: the same agent authored the fix and its tests. This is a self-adversarial review, not independent model-family verification.
- Severity-ranked finding: **High, confirmed** — silent wrong results and input mutation in the common output dispatcher when `out` overlaps `a` or `x`. Reproduction and remediation are bound to the source hashes in the JSON evidence.
- Checks not run: full-suite regression, remote performance measurement, multi-node production run, and engineering `C_T` comparison.
- Overstated claims explicitly avoided: no claim of engineering validity, performance improvement, or independent acceptance.
- Disposition: **implementation complete; request independent verification**.

## 6. Error judgment

- Legal operator controls: 0/8 bitwise mismatches, i.e. 0% relative error; **yes, this is <3%** for the tested operator contract.
- Alias cases after the fix: no numerical output is produced by design, so a post-fix error percentage is not applicable. Before the fix, absolute errors were 5.1963047517265526 to 6.8742918968200684; the silent wrong-result behavior is unacceptable.
- Engineering accuracy: no experimental or grid-converged `C_T` baseline is part of this task, so the engineering **<3%** question is **not evaluated** and is not claimed.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-siteadapt-1230-1858-75_mm_out_alias_audit.py --phase after --out docs/theme-siteadapt-1230-1858-75/after.json
PYTHONPATH=src python3 -m pytest -q tests/test-theme-siteadapt-1230-1858-75_mm_out_alias.py
PYTHONPATH=src python3 -m pytest -q tests/test_gemm_step.py
```

The archived `before.json` was produced by the same script with `--phase before` before the source change. All conclusions remain **待独立复核**.
