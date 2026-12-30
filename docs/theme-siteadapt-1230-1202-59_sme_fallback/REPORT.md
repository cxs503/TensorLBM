# SME FP64 unavailable-fallback contract repair

DONE — implementation complete, pending independent verification — SME fallback is bitwise torch on 18/18 cases

## 1. Case introduction

The optional SME FP64 matrix-product backend shares `sme_f64_mm` with the common GEMM collision path. When SME is disabled or unavailable, the non-autograd branch previously called `portable_f64_mm`, which prefers the independently selectable small-K kernel. The autograd branch instead fell back directly to `torch.matmul`. Consequently, the same FP64 matrices could produce different forward values solely because `requires_grad` changed.

This is an infrastructure defect serving the SUBOFF resistance production chain: an SME on/off A/B run could silently change the numerical backend, confounding both timing and the `C_T` error budget. The repair makes the unavailable-SME fallback exactly `torch.matmul`; small-K remains available only through its explicit backend selection.

| Item | Value |
|---|---|
| Shapes `(M,K,N)` | `(19,19,257)`, `(19,29,1000)`, `(3,5,7)` |
| Seeds | `1, 2, 3, 4, 5, 31` |
| Cases | 18 |
| Dtype | FP64 |
| Reference | same-process `torch.matmul` on the same CPU runtime |
| Predeclared contract | bitwise equality; zero implicit small-K calls |
| Physical validation | not applicable; this is a backend-contract test |

## 2. Method

1. Disable SME through its public environment switch so the fallback is exercised on any CPU.
2. Generate deterministic FP64 matrices with `torch.Generator`.
3. Compute the reference with `torch.matmul`.
4. Call `sme_f64_mm` with and without `requires_grad`.
5. Count real calls to `small_k_gemm.small_k_mm` with `sys.setprofile`; the profiler observes calls but does not replace either kernel.
6. Compare bitwise equality, maximum absolute difference, and maximum relative difference.
7. Repeat at the common-dispatch and BGK-collision levels.
8. Run the new regression suite and the existing SME/BGK suites.

The native SME path was not exercised because SME is unavailable on the execution CPU. No result from the native path is claimed.

## 3. Results

| Metric | Before | After |
|---|---:|---:|
| Plain forward vs `torch.matmul` mismatches | 17/18 | 0/18 |
| Autograd forward vs `torch.matmul` mismatches | 0/18 | 0/18 |
| `requires_grad` on/off parity mismatches | 17/18 | 0/18 |
| Real small-K calls, plain forwards | 18 | 0 |
| Real small-K calls, autograd forwards | 0 | 0 |
| Max absolute difference vs reference | `7.105427357601002e-15` | `0.0` |
| Max relative difference vs reference | `1.5988021628699518e-13` | `0.0` |

The single pre-fix case that happened to match bitwise does not change the contract failure: 17/18 cases differed, every plain forward entered small-K, and the autograd/non-autograd branches were semantically inconsistent.

Test evidence:

| Suite | Passed | Failed | Errors | Skipped | Wall time |
|---|---:|---:|---:|---:|---:|
| New contract regressions | 62 | 0 | 0 | 0 | 3.874 s |
| Existing SME/BGK suites | 24 | 0 | 0 | 8 | 5.354 s |

The eight skips are existing native-SME tests; they are reported as skipped, not passed.

A queued CPU verification of the staged worktree independently repeated both suites with the same counts: 62 passed for the new suite and 24 passed/8 skipped for the existing suites; return code `0`. The job used 4 cores. The scheduler did not expose `waited_s`; observed submission-to-completion wall time was 285.0 s, including queue wait.

## 4. Figure

The report payload embeds a two-panel figure: per-case maximum absolute difference before/after, and real small-K call counts before/after. No PNG is committed because repository evidence is restricted to JSON/TXT/MD; the raw numbers are in `before.json`, `after.json`, and `summary.json`.

This is a backend task with no physical field, so a field cloud map is not applicable. The comparison curve against the same-process `torch.matmul` reference is the relevant result figure.

## 5. Notes and limitations

- The fix changes only the unavailable/disabled fallback. Native SME behavior and the explicit small-K backend are unchanged.
- `portable_f64_mm` remains public for callers that explicitly want small-K-first portable behavior.
- The reference is a library backend contract, not experimental physics. It does not establish SUBOFF `C_T` accuracy or engineering usability.
- The execution CPU has no SME, so native-SME correctness and performance remain `not_run`.
- Independent review is required before any engineering acceptance claim.

## 6. Error judgment and disposition

The predeclared criterion was exact bitwise equality, not a percentage tolerance. After the repair, all 18/18 cases have `0.0` absolute and relative difference versus the same-process `torch.matmul` reference, and implicit small-K dispatch is 0/18.

If the numerical difference is expressed as a percentage, the post-fix value is `0%`, hence `<3%`; however, the `<3%` physical-accuracy criterion is not the acceptance basis for this backend task. Reference qualification: same-process `torch.matmul`, same CPU runtime, deterministic inputs; no experimental uncertainty is involved.

Disposition: implementation complete, pending independent verification. No engineering validation pass is claimed.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme-siteadapt-1230-1202-59_sme_fallback_probe.py \
  --out docs/theme-siteadapt-1230-1202-59_sme_fallback/after.json --check
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q \
  tests/test_theme-siteadapt-1230-1202-59_sme_fallback_contract.py --disable-warnings
```

Observed exit codes: probe `0`; new pytest `0` (62 passed). Existing SME/BGK pytest exited `0` (24 passed, 8 skipped).
