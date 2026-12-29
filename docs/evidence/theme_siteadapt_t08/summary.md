# CI FP64 and BF16/FP32 GEMM microbenchmark

## 1. Case and scope

The measured operators are the small-K matrix products used by LBM collision paths and the BF16/FP32 products used by mixed-precision surrogate steps. This is a kernel-throughput and numerical-parity study; it has no flow geometry, Reynolds number, or physical force/drag observable. The purpose is to provide a fast, schema-checked regression signal without claiming application-level speedup.

| parameter | value |
|---|---:|
| threads | 1 |
| repeats | 7 |
| warmup | 2 |
| seed | 20261229 |
| max_duration_s | 10.0 |
| machine class | other |
| runtime | Python 3.11.6; torch 2.7.1 |
| commit | `149efd2c55714a48e4c89f4fbc41cc17200e3740` |

## 2. Method

Each shape uses deterministic inputs. FP64 routes are compared with torch FP64 matmul at relative max error `<=1e-12`. BF16 routes use the same BF16-quantized inputs and are compared with an FP32-accumulate reference at relative max error `<=1e-2`. Outputs are preallocated, two warmups precede seven timed calls, and route order is rotated between shapes. The control is `torch_mm` for FP64 and `torch_fp32_accum` for BF16. Speedup is control median divided by route median; values above one mean lower latency.

## 3. Results

The default workload produced 18 route rows: 12 available and 6 explicitly unavailable. Benchmark-loop wall time was 0.066802 s against a 10.0 s budget. All available numerical gates passed: `true`.

| precision | shape | route | output | median (ns) | GFLOP/s | rel. max error | speedup vs control |
|---|---|---|---|---:|---:|---:|---:|
| fp64 | (19, 19, 257) | torch_mm | float64 | 40940 | 4.532 | 0.000e+00 | 1.000x |
| fp64 | (19, 19, 257) | small_k | float64 | 75240 | 2.466 | 5.449e-17 | 0.544x |
| fp64 | (27, 19, 257) | small_k | float64 | 80950 | 3.257 | 4.541e-17 | 0.598x |
| fp64 | (27, 19, 257) | torch_mm | float64 | 48380 | 5.450 | 0.000e+00 | 1.000x |
| fp64 | (19, 19, 1024) | torch_mm | float64 | 137230 | 5.388 | 0.000e+00 | 1.000x |
| fp64 | (19, 19, 1024) | small_k | float64 | 146640 | 5.042 | 0.000e+00 | 0.936x |
| bf16_fp32_accum | (19, 518, 257) | torch_bf16 | bfloat16 | 2560980 | 1.975 | 2.367e-03 | 0.334x |
| bf16_fp32_accum | (19, 518, 257) | torch_fp32_accum | float32 | 856630 | 5.905 | 0.000e+00 | 1.000x |
| bf16_fp32_accum | (27, 29, 257) | torch_fp32_accum | float32 | 66500 | 6.052 | 0.000e+00 | 1.000x |
| bf16_fp32_accum | (27, 29, 257) | torch_bf16 | bfloat16 | 230260 | 1.748 | 2.769e-03 | 0.289x |
| bf16_fp32_accum | (64, 64, 64) | torch_fp32_accum | float32 | 74820 | 7.007 | 0.000e+00 | 1.000x |
| bf16_fp32_accum | (64, 64, 64) | torch_bf16 | bfloat16 | 287450 | 1.824 | 1.980e-03 | 0.260x |

Unavailable native routes are retained as explicit rows rather than silently omitted:

| precision | shape | route | reason |
|---|---|---|---|
| fp64 | (19, 19, 257) | sme_f64 | SME FP64 kernel unavailable or shape unsupported |
| fp64 | (27, 19, 257) | sme_f64 | SME FP64 kernel unavailable or shape unsupported |
| fp64 | (19, 19, 1024) | sme_f64 | SME FP64 kernel unavailable or shape unsupported |
| bf16_fp32_accum | (19, 518, 257) | sme_bf16_fp32_accum | SME BF16 kernel unavailable or shape unsupported |
| bf16_fp32_accum | (27, 29, 257) | sme_bf16_fp32_accum | SME BF16 kernel unavailable or shape unsupported |
| bf16_fp32_accum | (64, 64, 64) | sme_bf16_fp32_accum | SME BF16 kernel unavailable or shape unsupported |

## 4. Figure

The API progress report embeds a bar chart generated directly from `micro.json`: one panel for FP64 and one for BF16, with route latency normalized to the same-job control. The raw JSON remains the authoritative numeric source.

## 5. Notes and limitations

- Absolute nanoseconds and GFLOP/s are runner-specific. The portable regression signal is the same-job control ratio and the numerical gate, not a cross-machine absolute threshold.
- Native SME routes were unavailable in this run, so their throughput is not evaluated and no SME speedup is claimed.
- The BF16 torch route returns BF16 output; the FP32-accumulate route uses preconverted FP32 inputs. Conversion cost is therefore excluded from both timed regions.
- Synthetic matrices establish operator parity and timing only; they do not establish solver accuracy or application speedup.
- Independent review is pending; the executor does not self-approve.

## 6. Error judgment

| quantity | reference | measured | criterion | `<3%`? |
|---|---|---:|---|---|
| FP64 relative max error | torch FP64 matmul | 5.449e-17 | `<=1e-12` | yes |
| BF16 relative max error | FP32 accumulate on quantized inputs | 2.769e-03 | `<=1e-2` | yes |
| micro wall time | predeclared budget | 0.066802 s | `<=10 s` | not an error metric |

## 7. Reproduction

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python benchmarks/theme_siteadapt_t08_micro.py \
  --out docs/evidence/theme_siteadapt_t08/micro.json
```

The committed JSON Schema is `benchmarks/theme_siteadapt_t08_micro.schema.json`; the script also validates the report before writing it.
