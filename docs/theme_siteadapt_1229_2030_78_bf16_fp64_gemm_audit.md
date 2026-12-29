# Independent adversarial audit of the portable BF16/FP64 GEMM equivalence gate

Audit verdict: **PASS**; disposition: **approve_with_notes**.

## 1. Case and parameters

The audited artefact is a portable CPU reference operator that quantizes FP32/FP64 source matrices to BF16 and multiplies them with FP64 accumulation, together with the equivalence benchmark and evidence validator that gate it. The declared claim is: on a grid of 12 deterministic shapes the FP64 accumulation error stays at or below 1.000e-12 and the BF16 forward error at or below 0.01, both measured as `max|got-ref| / max|ref|`.

| item | value |
|---|---|
| declared shape grid (M x K x N) | 1x1x1, 3x7x5, 7x19x11, 19x31x13, 31x128x17, 33x19x7, 5x129x3, 8x257x4, 19x19x19, 2x31x1, 4x128x9, 6x63x8 |
| accumulation tolerance | 1.000e-12 |
| forward tolerance | 0.01 |
| published evidence files audited | 2 |
| local evidence threads / repeats / k_chunk | 1 / 7 / 17 |
| remote evidence threads / repeats / k_chunk | 8 / 10 / 17 |
| material mutants | 14 |
| evidence mutations | 31 |
| negative edge probes | 21 |

## 2. Method

1. **Exact integer reference.** BF16 and FP64 operands are decoded from their bit patterns into integer mantissa and power-of-two pairs, the products are summed exactly with Python integers, and every entry is rounded once to FP64. The reference therefore uses neither `math.fsum` nor any torch floating-point conversion.
2. **Independent recomputation.** For every declared shape the published numeric fields are recomputed from the declared input contract (per-shape seed, FP64 normal sources, quantization, operator call with the published `k_chunk`) and compared with tolerances of 1.000e-14 for accumulation fields and 1.000e-12 for the forward field.
3. **Discriminating power.** A wide-dynamic-range grid forces FP64 rounding to occur, and a cancellation sweep plus a randomized placement family locate where chunked accumulation stops satisfying the declared gate.
4. **Batteries.** Predeclared material mutants of the operator, predeclared mutations of the published evidence, and negative/positive edge probes are run against both the production gate and this auditor. A mutation counts as rejected only when the auditor raises its own error type; any other exception is an audit failure.
5. **Advisory metric.** Because the declared metric normalises by the largest output, the auditor also records an element-wise relative error (advisory, not a gate) and a floored element-wise error with a floor at 1.000e-06 times the largest reference magnitude.

## 3. Results

### 3.1 Evidence recomputation

| shape | published acc. error | recomputed acc. error | published forward error | recomputed forward error | forward abs diff | reference max (published / recomputed) |
|---|---:|---:|---:|---:|---:|---:|
| local 1x1x1 | 0 | 0 | 6.770e-04 | 6.770e-04 | 0 | 0.432587 / 0.432587 |
| local 3x7x5 | 0 | 0 | 6.204e-04 | 6.204e-04 | 0 | 7.80329 / 7.80329 |
| local 7x19x11 | 0 | 0 | 0.00285931 | 0.00285931 | 0 | 11.1505 / 11.1505 |
| local 19x31x13 | 0 | 0 | 0.0022303 | 0.0022303 | 0 | 17.6989 / 17.6989 |
| local 31x128x17 | 0 | 0 | 0.0022273 | 0.0022273 | 0 | 37.7368 / 37.7368 |
| local 33x19x7 | 0 | 0 | 0.00297186 | 0.00297186 | 0 | 13.5908 / 13.5908 |
| local 5x129x3 | 0 | 0 | 0.00217972 | 0.00217972 | 0 | 19.6829 / 19.6829 |
| local 8x257x4 | 0 | 0 | 0.00180277 | 0.00180277 | 0 | 44.0773 / 44.0773 |
| local 19x19x19 | 0 | 0 | 0.00356696 | 0.00356696 | 0 | 14.0874 / 14.0874 |
| local 2x31x1 | 0 | 0 | 0.00608952 | 0.00608952 | 0 | 2.68803 / 2.68803 |
| local 4x128x9 | 0 | 0 | 0.00216061 | 0.00216061 | 0 | 29.4762 / 29.4762 |
| local 6x63x8 | 0 | 0 | 0.00266019 | 0.00266019 | 0 | 16.7155 / 16.7155 |
| remote 1x1x1 | 0 | 0 | 6.770e-04 | 6.770e-04 | 0 | 0.432587 / 0.432587 |
| remote 3x7x5 | 0 | 0 | 6.204e-04 | 6.204e-04 | 0 | 7.80329 / 7.80329 |
| remote 7x19x11 | 0 | 0 | 0.00285931 | 0.00285931 | 0 | 11.1505 / 11.1505 |
| remote 19x31x13 | 0 | 0 | 0.0022303 | 0.0022303 | 0 | 17.6989 / 17.6989 |
| remote 31x128x17 | 0 | 0 | 0.0022273 | 0.0022273 | 0 | 37.7368 / 37.7368 |
| remote 33x19x7 | 0 | 0 | 0.00297186 | 0.00297186 | 0 | 13.5908 / 13.5908 |
| remote 5x129x3 | 0 | 0 | 0.00217972 | 0.00217972 | 4.510e-17 | 19.6829 / 19.6829 |
| remote 8x257x4 | 0 | 0 | 0.00180277 | 0.00180277 | 2.017e-17 | 44.0773 / 44.0773 |
| remote 19x19x19 | 0 | 0 | 0.00356696 | 0.00356696 | 0 | 14.0874 / 14.0874 |
| remote 2x31x1 | 0 | 0 | 0.00608952 | 0.00608952 | 0 | 2.68803 / 2.68803 |
| remote 4x128x9 | 0 | 0 | 0.00216061 | 0.00216061 | 0 | 29.4762 / 29.4762 |
| remote 6x63x8 | 0 | 0 | 0.00266019 | 0.00266019 | 0 | 16.7155 / 16.7155 |

Both published evidence files pass the independent recomputation. The largest forward-field difference is 0 for the local file and 4.510e-17 for the remote file; the accumulation field is bitwise identical between the two files (yes).

### 3.2 Mutant battery

| mutant | material | worst scale metric | verdict | rejected by |
|---|:---:|---:|:---:|---|
| fp32_accumulation | yes | 7.809e-08 | rejected | - |
| bf16_accumulation | yes | 0.0130978 | rejected | - |
| fp16_accumulation | yes | 0.00104513 | rejected | - |
| drop_last_chunk | yes | 1.08438 | rejected | - |
| duplicate_first_chunk | yes | 1.01683 | rejected | - |
| skip_quantization | yes | 0.00610358 | rejected | - |
| truncate_quantization | yes | 0.00911967 | rejected | - |
| fp32_output_cast | yes | 4.423e-08 | rejected | - |
| scaled_output_1e9 | yes | 1.000e-09 | rejected | - |
| last_chunk_subtract | yes | 2.16876 | rejected | - |
| drop_last_inner_index | yes | 1 | rejected | - |
| shifted_inner_tile | yes | 1.65173 | rejected | - |
| quantize_left_only | yes | 0.00200568 | rejected | - |
| tile_reuse | yes | 2.77862 | rejected | - |
| reverse_tile_order | no | 0 | accepted | - |
| scaled_output_1e13 | no | 1.000e-13 | accepted | - |

All 14 material mutants are rejected by the declared gate. The 2 informational probes stay inside it by construction: reversing the tile order is mathematically equivalent, and the sub-tolerance scaling documents the gate floor.

### 3.3 Evidence-mutation battery

| mutation | production validator | auditor | auditor code |
|---|:---:|:---:|---|
| neg_error_consistent | reject | reject | negative_error |
| neg_forward_error | reject | reject | negative_error |
| neg_reference_max_abs | reject | reject | reference_max_abs |
| neg_timings | reject | reject | nonpositive_timing |
| zero_timings | reject | reject | nonpositive_timing |
| consistent_fabrication | accept | reject | reference_max_abs_recompute |
| seed_tampered | reject | reject | seed |
| seed_dropped | reject | reject | seed |
| relaxed_tolerance | reject | reject | tolerance |
| relaxed_forward_tolerance | reject | reject | forward_tolerance |
| missing_row | reject | reject | rows |
| reordered_rows | reject | reject | shape |
| median_mismatch | reject | reject | median |
| row_passed_false | reject | reject | row_passed |
| overall_passed_false | reject | reject | overall_passed |
| schema_changed | reject | reject | schema |
| summary_mismatch | reject | reject | summary |
| forward_summary_mismatch | reject | reject | forward_summary |
| nan_error | reject | reject | error_type |
| huge_error_consistent | reject | reject | max_abs_error_recompute |
| threads_zero | reject | reject | threads |
| k_chunk_zero | reject | reject | k_chunk |
| shape_changed | reject | reject | shape |
| timed_operator_changed | reject | reject | timed_operator |
| operator_changed | reject | reject | operator |
| string_error | reject | reject | error_type |
| bool_passed_row | reject | reject | row_passed |
| rows_not_list | reject | reject | rows |
| shape_count_mismatch | reject | reject | shape_count |
| reference_max_abs_fabricated | accept | reject | reference_max_abs_recompute |
| forward_error_fabricated | accept | reject | forward_error_recompute |

The auditor rejects all 31 mutations with zero crashes. The production validator accepts 3 of them: consistent_fabrication, reference_max_abs_fabricated, forward_error_fabricated.

### 3.4 Edge probes

Negative probes rejected: 21 of 21.

| probe | outcome | exception |
|---|:---:|---|
| nan_in_left | rejected | ValueError |
| inf_in_right | rejected | ValueError |
| fp64_source_overflow | rejected | ValueError |
| fp64_source_nan | rejected | ValueError |
| float16_source | rejected | TypeError |
| int64_source | rejected | TypeError |
| bf16_source_into_forward_wrapper | rejected | TypeError |
| one_dimensional | rejected | ValueError |
| three_dimensional | rejected | ValueError |
| inner_dimension_mismatch | rejected | ValueError |
| empty_inner_dimension | rejected | ValueError |
| k_chunk_zero | rejected | ValueError |
| k_chunk_negative | rejected | ValueError |
| k_chunk_bool | rejected | ValueError |
| k_chunk_float | rejected | ValueError |
| non_tensor_input | rejected | TypeError |
| meta_device | rejected | ValueError |
| out_non_contiguous | rejected | ValueError |
| out_wrong_dtype | rejected | TypeError |
| out_wrong_shape | rejected | ValueError |
| out_non_tensor | rejected | TypeError |

Positive probe `noncontiguous_inputs_match`: worst scale metric 0, bitwise identical yes.
Positive probe `k_chunk_sweep`: worst scale metric 0, bitwise identical yes.

### 3.5 Wide-dynamic-range grid

On the declared grid 12 of 12 shapes have an exactly zero accumulation error. On the wide grid 68 of 384 output cells are not correctly rounded (worst 896 ulp), while the worst scale metric is 1.895e-16, still inside the declared gate.

### 3.6 Conditioning sweep

| cancellation bits | k_chunk | scale metric | exact | operator |
|---:|---:|---:|---:|---:|
| 4 | 2 | 0 | 0.125 | 0.125 |
| 4 | 4 | 0 | 0.125 | 0.125 |
| 8 | 2 | 0 | 0.0078125 | 0.0078125 |
| 8 | 4 | 0 | 0.0078125 | 0.0078125 |
| 12 | 2 | 0 | 4.883e-04 | 4.883e-04 |
| 12 | 4 | 0 | 4.883e-04 | 4.883e-04 |
| 16 | 2 | 0 | 3.052e-05 | 3.052e-05 |
| 16 | 4 | 0 | 3.052e-05 | 3.052e-05 |
| 20 | 2 | 0 | 1.907e-06 | 1.907e-06 |
| 20 | 4 | 0 | 1.907e-06 | 1.907e-06 |
| 24 | 2 | 0 | 1.192e-07 | 1.192e-07 |
| 24 | 4 | 0 | 1.192e-07 | 1.192e-07 |
| 26 | 2 | 0 | 2.980e-08 | 2.980e-08 |
| 26 | 4 | 0 | 2.980e-08 | 2.980e-08 |
| 27 | 2 | 1 | 1.490e-08 | 0 |
| 27 | 4 | 0 | 1.490e-08 | 1.490e-08 |
| 28 | 2 | 1 | 7.451e-09 | 0 |
| 28 | 4 | 0 | 7.451e-09 | 7.451e-09 |
| 30 | 2 | 1 | 1.863e-09 | 0 |
| 30 | 4 | 0 | 1.863e-09 | 1.863e-09 |
| 40 | 2 | 1 | 1.819e-12 | 0 |
| 40 | 4 | 0 | 1.819e-12 | 1.819e-12 |

| cancellation bits | trials | gate failures | failure fraction |
|---:|---:|---:|---:|
| 20 | 200 | 0 | 0 |
| 26 | 200 | 189 | 0.945 |
| 27 | 200 | 200 | 1 |
| 30 | 200 | 200 | 1 |
| 40 | 200 | 200 | 1 |

With the cancelling pair split across chunk boundaries the declared gate first fails at 27 cancellation bits; with randomized placement and a chunk size of 17 the failure fraction is given in the second table.

### 3.7 Quantization

Inside the half-FP32-ulp band below a BF16 tie point with an odd lower neighbour, 50000 of 50000 FP64 sources are converted to a value one BF16 ulp above the correctly rounded one. Over the BF16 normal range the measured mismatch rate is 7.391e-06 (62 of 8388608) against an analytic rate of 7.629e-06. FP32 sources show 0 mismatches in 1048576 samples.

| probe | operator bits | correctly rounded bits | double rounded |
|---|---:|---:|:---:|
| below_tie_normal | 16258 | 16257 | yes |
| below_tie_subnormal | 2 | 1 | yes |
| exact_tie_odd_lower | 16258 | 16258 | no |
| exact_tie_even_lower | 16256 | 16256 | no |
| above_tie_normal | 16258 | 16258 | no |

### 3.8 Metric blind spot

A mutant that zeroes every output below 1.000e+24 (three of four outputs) still passes the declared gate with a scale metric of 1.001e-20; the floored element metric is 1.001e-14 and the element-wise advisory metric is 1.

### 3.9 Thread determinism

- 2 threads vs 1: max abs diff 0, bitwise identical yes
- 4 threads vs 1: max abs diff 0, bitwise identical yes
- 8 threads vs 1: max abs diff 0, bitwise identical yes

## 4. Findings

### F1 - production evidence validator accepted tampered reports

Severity: medium; status: fixed_in_this_change.

The production validator is a self-consistency check: it accepted 3 of 31 predeclared evidence mutations that this auditor rejects by independent recomputation. Sign, positivity and seed binding close the locally fixable classes.

Evidence: `{"fixable_fail_open": [], "production_fail_open": ["consistent_fabrication", "reference_max_abs_fabricated", "forward_error_fabricated"], "recomputation_only_fail_open": ["consistent_fabrication", "reference_max_abs_fabricated", "forward_error_fabricated"]}`

### F2 - declared grid never exercises FP64 rounding

Severity: medium; status: documented_limitation.

12 of 12 declared shapes have an exactly zero accumulation error, because BF16 products and all partial sums are exactly representable in FP64. On a wide-dynamic-range grid the operator is not correctly rounded, but stays far inside the declared gate.

Evidence: `{"declared_rows_with_zero_error": 12, "wide_grid_cells": 384, "wide_grid_cells_not_correctly_rounded": 68, "wide_grid_max_scale_metric": 1.8948343387493133e-16, "wide_grid_max_ulp_error": 896.0}`

### F3 - accumulation gate is conditioning dependent

Severity: medium; status: documented_limitation.

Chunked FP64 accumulation loses the residual when cancelling terms of very different magnitude straddle a chunk boundary; the declared gate then fails on a correct-by-design operator. The declared grid is well conditioned and unaffected.

Evidence: `{"first_failing_cancellation_bits": 27, "randomized": [{"cancellation_bits": 20, "failure_fraction": 0.0, "gate_failures": 0, "trials": 200}, {"cancellation_bits": 26, "failure_fraction": 0.945, "gate_failures": 189, "trials": 200}, {"cancellation_bits": 27, "failure_fraction": 1.0, "gate_failures": 200, "trials": 200}, {"cancellation_bits": 30, "failure_fraction": 1.0, "gate_failures": 200, "trials": 200}, {"cancellation_bits": 40, "failure_fraction": 1.0, "gate_failures": 200, "trials": 200}]}`

### F4 - declared metric is blind to errors in small outputs

Severity: medium; status: documented_limitation.

The gate normalises by the largest output magnitude, so an O(1) relative error in an output that is many orders of magnitude smaller stays inside the gate. The auditor records an element-wise advisory metric that exposes the same mutation; it is advisory because an element-wise metric also flags legitimate FP64 rounding under cancellation.

Evidence: `{"advisory_metric_catches_zeroed": true, "auditor_gate_catches_zeroed": false, "declared_gate_passes_zeroed": true, "elementwise_metric_zeroed": 1.0, "floored_element_metric_zeroed": 1.0005576689441423e-14, "scale_metric_zeroed": 1.0005576689441423e-20}`

### F5 - FP64 source quantization double-rounds through FP32

Severity: low; status: documented_limitation.

BF16 quantization of an FP64 source is not the correctly rounded BF16 value for sources just below a BF16 tie point; the conversion passes through FP32. FP32 sources are correctly rounded.

Evidence: `{"analytic_global_rate": 7.62939453125e-06, "band_mismatch_fraction": 1.0, "fp32_source_mismatches": 0, "global_mismatch_rate": 7.3909759521484375e-06}`

### F6 - forward error field is not bit-reproducible across builds

Severity: informational; status: verified.

The published local and remote evidence agree bitwise on the accumulation field but differ in the forward field, because the FP64 reference product carries BLAS rounding noise.

Evidence: `{"accumulation_identical": true, "max_forward_abs_diff": 4.5102810375396984e-17, "reference_max_abs_identical": true, "rows_with_forward_diff": 2}`

### F7 - thread-count determinism

Severity: informational; status: verified.

Operator outputs are compared across 1, 2, 4 and 8 threads on the declared grid and one larger case.

Evidence: `[{"bitwise_identical": true, "max_abs_diff_vs_1": 0.0, "threads": 2}, {"bitwise_identical": true, "max_abs_diff_vs_1": 0.0, "threads": 4}, {"bitwise_identical": true, "max_abs_diff_vs_1": 0.0, "threads": 8}]`

### F8 - self-consistent fabrication needs independent recomputation

Severity: informational; status: closed_by_auditor.

Some mutations keep every internal consistency relation of the production validator intact, so only an independent recomputation from the declared input contract can reject them. This auditor rejects all of them.

Evidence: `{"recomputation_only_fail_open": ["consistent_fabrication", "reference_max_abs_fabricated", "forward_error_fabricated"]}`

## 5. Scope and limitations

- The audited claim is verified exactly: on the declared grid the operator reproduces the correctly rounded exact product, and every published numeric field matches the independent recomputation.
- The declared grid never exercises FP64 rounding, so the published evidence cannot measure the accumulation error of a rounding regime; the wide grid in section 3.5 supplies that measurement.
- The declared gate is conditioning dependent (section 3.6) and scale normalised (section 3.8). Both properties are outside the declared claim, and neither is changed by this audit.
- The element-wise advisory metric is not proposed as a gate: under cancellation it also flags legitimate FP64 rounding.
- Timings are not audited. They are machine dependent, so the auditor only requires them to be finite, positive and consistent with the reported median.
- The remote evidence file records queue accounting that this audit cannot verify; it is treated as unknown, and only its numeric fields are recomputed.

## 6. Reproducing this audit

```
python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --out audit.json --md audit_tables.md
python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --check audit.json
python -m pytest tests/test_theme_siteadapt_1229_2030_78_bf16_fp64_gemm_audit.py -q
```

`audit_pre_fix.json` next to the audit evidence records the same audit run against the validator before the local sign, positivity and seed fix, so the before/after verdicts are both on file.
