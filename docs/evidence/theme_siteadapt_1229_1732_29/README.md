# Small-K mixed dispatch A/B evidence

## Defect and method

The supported `small_k_mm_mixed` path previously executed one full GEMM as a support probe and then executed the same GEMM again in the autograd arm. The control arm in `benchmarks/theme_siteadapt_1229_1732_29_smallk_dispatch.py` reproduces that behavior literally. Both arms call the real small-K kernel; a wrapper around the real launch helper counts launches without replacing numerical results.

Timing used 9 alternating-order repetitions of 20 calls per arm, 1 thread, torch 2.7.1, Python 3.11.6, instruction-set family `loongarch64`. The kernel build reported SVE=False and SME=False; these results therefore cover the portable kernel path.

## Launch and equivalence gates

| mode | baseline launches current/legacy | fixed launches current/legacy | forward | gradient |
|---|---:|---:|---|---|
| float64 | 2/2 | 1/2 | bitwise | bitwise legacy |
| float32 | 2/2 | 1/2 | bitwise | bitwise legacy |
| bfloat16 | 2/2 | 1/2 | bitwise | bitwise FP32 reference |

The baseline BF16 backward raised `TypeError` because this torch build does not expose `torch.mm(..., out_dtype=torch.float32)`. The fixed path returns FP32 and is bitwise equal to an independent FP32 accumulation of the already-BF16-quantized operands. The legacy BF16 error remains recorded as `TypeError`.

## Same-process performance

| shape R×K×N | baseline current/legacy ms | fixed current/legacy ms | fixed speedup | latency reduction |
|---|---:|---:|---:|---:|
| 19×19×4096 | 1.094176/1.092227 | 0.565214/1.083171 | 1.916390× | 47.819% |
| 19×19×1024 | 0.360194/0.356467 | 0.202292/0.358875 | 1.774040× | 43.631% |
| 4×19×65536 | 2.646137/2.623765 | 1.357795/2.712045 | 1.997390× | 49.935% |

Primary 19×19×4096 speedup: **1.916390×**; predeclared minimum: 1.25×. Overall benchmark passed: **True**.

## Regression tests

Command recorded in `tests.json`: PYTHONPATH=$PWD/src:$PWD pytest -q tests/test_theme_siteadapt_1229_1732_29_smallk_dispatch.py tests/test_small_k_gemm.py tests/test_mixed_ad.py tests/test_common_mixed_gemm.py tests/test_conservative_mixed_gemm.py tests/test_gemm_step.py tests/test_common_bgk_gemm.py tests/test_common_fused_bgk_gemm.py tests/test_theme_adapp_1229_1651_08_mixed_vjp_overhead.py tests/test_theme_siteadapt_1229_1538_44_mixed_fp64acc.py --disable-warnings --junitxml=theme_siteadapt_1229_1732_29_tests.xml

Result: **266 passed, 0 failed, 0 errors, 0 skipped** in 14.737 s; exit code 0.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1229_1732_29_smallk_dispatch.py --out docs/evidence/theme_siteadapt_1229_1732_29/dispatch_ab.json --repeats 9 --iterations 20 --threads 1
PYTHONPATH=$PWD/src:$PWD pytest -q tests/test_theme_siteadapt_1229_1732_29_smallk_dispatch.py tests/test_small_k_gemm.py tests/test_mixed_ad.py tests/test_common_mixed_gemm.py tests/test_conservative_mixed_gemm.py tests/test_gemm_step.py tests/test_common_bgk_gemm.py tests/test_common_fused_bgk_gemm.py tests/test_theme_adapp_1229_1651_08_mixed_vjp_overhead.py tests/test_theme_siteadapt_1229_1538_44_mixed_fp64acc.py --disable-warnings
```

## Limitations

- Measurements are from one runtime and the portable small-K path; no SVE/SME or remote timing claim is made.
- The BF16 legacy backward was not executable on this runtime, so its fixed gradient is checked against the independent FP32 reference rather than claimed as bitwise equality to a successful legacy run.
- The A/B control intentionally retains the duplicate probe; it is evidence code, not a production path.
