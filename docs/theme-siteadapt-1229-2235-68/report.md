# Small-K GEMM lazy value view contract

**DONE — Small-K GEMM rejects 42/42 lazy value views; 250 tests pass**

## Selected task

```json
{"accept": "修复前 FP32/FP64 的负视图 A/X/out 共 6/6 组最大误差>1e-3；修复后 18/18 非法变体返回 False 且内核零调用、底层存储逐位不变；12/12 合法路径与 torch.mm 逐位一致；small_k_mm 与 autograd 对负视图正确回退；新增 pytest>=12 通过，证据 JSON 可 --check，全部新增/修改文件 site_gate=[]", "mission": "m36320", "repo": "TensorLBM", "task_key": "theme-siteadapt-1229-2235-68", "theme": "SITE_ADAPT", "title": "修复 small-K GEMM 对惰性负视图的静默错算：拒绝 is_neg/is_conj 输入输出并验证回退与合法路径", "topic": "SMALLK-LAZY-VIEW-CONTRACT", "ts": "2026-12-29T22:43:54.806092+00:00"}
```

## Why this belongs in TensorLBM

The small-K native kernel reads and writes raw CPU buffers. PyTorch lazy value views can be contiguous while still carrying value-transform bits. Accepting those views at the native boundary is a solver-local correctness defect, so the fix belongs in the common GEMM dispatcher rather than in any application or orchestration layer.

## Method

1. Construct real FP32 and FP64 matrices with positive and negative lazy views on `A`, `X`, and `out`, including combined views whose signs cancel.
2. Instrument the real native library and count library-discovery and kernel launches without replacing the numerical kernel.
3. Snapshot the underlying storages, execute `small_k_mm_out`, and compare any launched result with `torch.mm` using the view semantics.
4. Add fail-closed guards for `is_neg()` and `is_conj()` in both the support probe and launch path.
5. Re-run the same harness, verify 12 legal controls remain bitwise equal to `torch.mm`, and verify `small_k_mm` plus autograd fall back to the canonical PyTorch path.

## Results

| Check | Before | After |
|---|---:|---:|
| Invalid lazy-view cases launched | 42/42 | 0/42 |
| Invalid cases failing closed | 0/42 | 42/42 |
| Single-view cases with max error > 1e-3 | 18/18 | not launched |
| Single-view max absolute error range | 4.39990667 to 31.6733398 | not applicable |
| Legal controls bitwise equal | 12/12 | 12/12 |
| Fallback cases passed | 0/4 | 4/4 |

The largest fixed-path gradient discrepancy was 4.76837158e-07; each fallback row is checked against its dtype tolerance (2e-6 for FP32, 1e-12 for FP64).

## Test evidence

```text
PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-siteadapt-1229-2235-68_smallk_lazy_view.py tests/test_small_k_gemm.py tests/test_theme_siteadapt_1229_1959_55_out_contract.py tests/test_theme_siteadapt_1229_1732_29_smallk_dispatch.py tests/test_suboff_fast_cpu.py
exit code: 0
tests: 250
passed: 250
failures: 0
errors: 0
skipped: 0
verdict: PASS
```

The dedicated regression file contributes 37 tests. The combined run also covers the existing small-K equivalence, output-contract, mixed-dispatch, and SUBOFF fast-path suites.

## Reproduction commands

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme-siteadapt-1229-2235-68-smallk-lazy-view.py run --output docs/theme-siteadapt-1229-2235-68/after.json --expect fixed
PYTHONPATH=$PWD/src python3 benchmarks/theme-siteadapt-1229-2235-68-smallk-lazy-view.py check docs/theme-siteadapt-1229-2235-68/after.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-siteadapt-1229-2235-68_smallk_lazy_view.py tests/test_small_k_gemm.py tests/test_theme_siteadapt_1229_1959_55_out_contract.py tests/test_theme_siteadapt_1229_1732_29_smallk_dispatch.py tests/test_suboff_fast_cpu.py
```

## Error judgment

There is no physical reference for this kernel-contract task, so a physical “<3%” comparison is not applicable. The software correctness gates are explicit: 12/12 legal controls are bitwise equal to `torch.mm`; all fallback gradients are within 2e-6 (FP32) or 1e-12 (FP64); 42/42 invalid lazy-view cases are rejected before library access with unchanged storage.

## Limitations and notes

- No performance claim is made; the change only rejects unsupported views before launch.
- The real native library was available for this run. Legal-path tests are skipped when it is unavailable, while fail-closed guard tests still run.
- `is_conj()` is guarded for forward compatibility, but the kernel currently supports real FP32/FP64 only; complex conjugation is outside this contract.
- No field plot is included because this is a low-level backend correctness task with no physical field output. The evidence is raw numerical JSON and pytest results.
- Independent review is pending; the executor does not self-approve.
